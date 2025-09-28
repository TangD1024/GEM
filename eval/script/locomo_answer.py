import sys
import os

# 获取当前文件的绝对路径
current_file = os.path.abspath(__file__)
# 获取当前文件所在目录
current_dir = os.path.dirname(current_file)
# 获取eval/script目录
eval_script_dir = current_dir
# 获取eval目录
eval_dir = os.path.dirname(eval_script_dir)
# 获取script目录（如果有的话）
script_dir = os.path.dirname(eval_dir)
# 获取项目根目录（MemPro所在的目录）
project_root = os.path.dirname(script_dir)

# 将项目根目录添加到Python路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import argparse
import asyncio
from difflib import SequenceMatcher
import networkx as nx
import numpy as np
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
import pandas as pd
from openai import OpenAI as OpenAIClient

from MemPro.agent.eval_agent.deduplicate_agent import DeduplicateAgent
from MemPro.agent.eval_agent.eval_answer_agent import EvalAnswerAgent
from MemPro.agent.eval_agent.extract_entities_agent import ExtractEntitiesAgent
from agents import set_tracing_disabled

from MemPro.agent.eval_agent.extract_entities_iterate_agent import ExtractEntitiesIterateAgent
from MemPro.agent.eval_agent.score_agent import ScoreAgent
from MemPro.graph.neo4j_graph_client import Neo4jClient
from MemPro.milvusclient.milvues_manage_client import MilvusManageClient
import os, json, pickle, re

set_tracing_disabled(True)
embedding_llm = OpenAIClient(api_key="sk-defd1f240fbe4041ae821eaea946e0be", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
extract_entities_agent=ExtractEntitiesAgent()
milvus_client=MilvusManageClient()
milvus_client.initialize()
neo4j_client=Neo4jClient()
neo4j_client.initialize()
answer_agent=EvalAnswerAgent()
score_agent=ScoreAgent()
source_node_num=0
walked_node_num=0
deduplicate_agent = DeduplicateAgent()
extract_iterate_entities_agent=ExtractEntitiesIterateAgent()


EXTRACT_METHOD="naive"
USE_RULE_METHOD_FIND_NODE=False
USE_EMBEDDING_FIND_NODE=False
GRAPH_EXPLORE_DEPTH=0
SELECT_METHOD="None"
ROUND_NUM=3
conversations=[0,1,2,3,4,5,6,7,8,9]
FILE_PATH="/env/Projects/tqd/GEM/eval/result/naive_baseline"

#
def query_networkx_multi(names: List[str]) -> Dict[str, List[str]]:
    """
    根据节点 name 列表批量精确匹配，返回 dict: {name: [memory_id, ...]}
    基于 NetworkX 图操作的版本
    """
    if not names:
        return {}
    result: Dict[str, List[str]] = {n: [] for n in names}  # 先占位，防止缺失 key

    # 遍历所有请求的节点名称
    for name in names:
        # 查找所有包含该名称的节点（不区分大小写）
        matched_nodes = [node for node in G.nodes() if name.lower() in node.lower()]
        # 合并所有匹配节点的 memory 数据
        for node in matched_nodes:
            node_data = G.nodes[node]
            memory = node_data.get("memory", [])
            if memory:
                # 确保 memory 是列表格式
                if isinstance(memory, str):
                    # 如果是字符串形式的列表，需要解析
                    try:
                        import json_repair
                        memory = json_repair.loads(memory)
                    except:
                        memory = [memory]
                elif not isinstance(memory, list):
                    memory = [memory]
                # 合并到结果中
                result[name].extend(memory)
        # 去重
        # print(result)
        result[name] = list(set(result[name]))

    return result

def find_best_matching_nodes(question: str, extracted_entities: List[str], top_k: int = 10) -> List[str]:
    """
    结合问题文本和提取的实体，在图中找到最相关的节点

    Args:
        question: 原始问题文本
        extracted_entities: 大模型提取的实体列表
        top_k: 返回最相关的节点数量

    Returns:
        最相关的节点名称列表
    """
    # 获取所有图节点
    all_nodes = list(G.nodes())

    # 计分字典
    node_scores = {}

    # 1. 实体精确匹配得分
    for entity in extracted_entities:
        for node in all_nodes:
            if entity.lower() in node.lower() or node.lower() in entity.lower():
                node_scores[node] = node_scores.get(node, 0) + 2.0

    # 2. 问题文本中词汇匹配得分
    question_words = re.findall(r'\w+', question.lower())
    for word in question_words:
        if len(word) < 3:  # 忽略太短的词
            continue
        for node in all_nodes:
            if word in node.lower():
                node_scores[node] = node_scores.get(node, 0) + 0.5

    # 3. 相似度匹配得分
    for entity in extracted_entities:
        for node in all_nodes:
            similarity = SequenceMatcher(None, entity.lower(), node.lower()).ratio()
            if similarity > 0.6:  # 设置相似度阈值
                node_scores[node] = node_scores.get(node, 0) + similarity

    # 4. 基于图结构的中心性得分（可选）
    # 使用度中心性给重要节点加分
    degree_centrality = nx.degree_centrality(G)
    for node in all_nodes:
        if node in degree_centrality:
            node_scores[node] = node_scores.get(node, 0) + degree_centrality[node] * 0.5

    # 排序并返回top_k个节点
    sorted_nodes = sorted(node_scores.items(), key=lambda x: x[1], reverse=True)
    return [node for node, score in sorted_nodes[:top_k]]


def find_related_nodes_via_graph_algorithms(seed_nodes: List[str], max_hops: int = 2) -> List[str]:
    """
    使用图算法找到与种子节点相关的节点

    Args:
        seed_nodes: 种子节点列表
        max_hops: 最大跳数
        top_k: 返回节点数量

    Returns:
        相关节点列表
    """
    related_nodes = set(seed_nodes)

    # 1. 获取邻居节点（多跳）
    for node in seed_nodes:
        if node in G:
            # 获取n跳内的邻居
            for hop in range(1, max_hops + 1):
                neighbors = nx.single_source_shortest_path_length(G, node, cutoff=hop)
                related_nodes.update(neighbors.keys())

    return list(related_nodes)

    # 2. 使用PageRank算法找出重要节点



def page_rank(explore_nodes:list, top_k: int = 15):
    # 2. 使用PageRank算法找出重要节点
    try:
        pagerank_scores = nx.pagerank(G)
        # 只考虑与种子节点相关的节点的PageRank
        filtered_pagerank = {node: score for node, score in pagerank_scores.items()
                             if node in explore_nodes}

        # 按PageRank排序
        sorted_by_pagerank = sorted(filtered_pagerank.items(), key=lambda x: x[1], reverse=True)
        pagerank_nodes = [node for node, score in sorted_by_pagerank[:top_k]]

        return list(set(pagerank_nodes + list(explore_nodes)[:top_k]))
    except:
        return list(explore_nodes)[:top_k]

#-----批量相似度计算------
def batch_cosine_similarity(
    query_vec: list[float], candidate_vecs: list[list[float]]
) -> list[float]:
    """
    Compute cosine similarity between a single query milvusclient and multiple candidate vectors using NumPy.

    Args:
        query_vec (list[float]): The query embedding.
        candidate_vecs (list[list[float]]): A list of memory embeddings.

    Returns:
        list[float]: Cosine similarity scores for each candidate.
    """
    query = np.array(query_vec)
    candidates = np.array(candidate_vecs)


    # Normalize query and candidates
    query_norm = np.linalg.norm(query)
    candidates_norm = np.linalg.norm(candidates, axis=1)

    # Compute dot products
    dot_products = np.dot(candidates, query)

    # Avoid division by zero
    eps = 1e-10
    similarities = dot_products / (candidates_norm * query_norm + eps)

    return similarities.tolist()

#------------------------------------------------------------




#--------提取实体---------------------------------------------
def are_lists_equal_ignore_order(list1, list2):
    return sorted(list1) == sorted(list2)
def extract_entities(query: str):
    entities = []
    if EXTRACT_METHOD =="parallel":
        for i in range(5):
            extract_entities = asyncio.run(extract_entities_agent.run(query))
            entities+=extract_entities
        if entities is None:
            return None
        res = asyncio.run(deduplicate_agent.run(entities))
        return res
    elif EXTRACT_METHOD =="iterate":
        for i in range(10):
            extract_entities = asyncio.run(extract_iterate_entities_agent.run(query,entities))
            if are_lists_equal_ignore_order(extract_entities, entities):
                break
            entities = extract_entities
        if entities is None:
            return None
        res = asyncio.run(deduplicate_agent.run(entities))
        return res
    else:
        for i in range(1):
            extract_entities = asyncio.run(extract_entities_agent.run(query))
            entities += extract_entities
        if entities is None:
            return None
        res = asyncio.run(deduplicate_agent.run(entities))
        return res

#------------------------------------------------------------




#-----------亲和度计算---------------------------------------
def calculate_affinity(A, B)->dict:
    # 将A和B中的所有值转换为集合，方便计算交集
    A_sets = {k: set(v) for k, v in A.items()}
    B_sets = {k: set(v) for k, v in B.items()}

    affinity = {}

    # 计算每个B元素与A元素的交集数量
    for b_key, b_set in B_sets.items():
        count = 0
        for a_set in A_sets.values():
            # 检查是否有交集
            if b_set & a_set:  # 等价于 bool(b_set.intersection(a_set))
                count += 1
        affinity[b_key] = count

    return affinity

def calculate_affinity_mem(A, B)->dict:
    # 将A和B中的所有值转换为集合，方便计算交集
    A_sets = {k: set(v) for k, v in A.items()}
    B_sets = {k: set(v) for k, v in B.items()}

    affinity = {}

    # 计算每个B元素与A元素的交集数量
    for b_key, b_set in B_sets.items():
        count = 0.0000
        for a_set in A_sets.values():
            # 检查是否有交集
            if b_set & a_set:  # 等价于 bool(b_set.intersection(a_set))
                count += float(len(b_set & a_set)/len(b_set | a_set))
        affinity[b_key] = float(count/len(A_sets))

    return affinity

def count_occurrences(data):
    # 创建一个空字典用于记录每个数字的出现次数
    count_dict = {}

    # 遍历字典中的每个列表
    for key in data:
        numbers = data[key]
        # 遍历列表中的每个数字
        for num in numbers:
            # 如果数字已在字典中，计数加1；否则初始化为1
            if num in count_dict:
                count_dict[num] += 1
            else:
                count_dict[num] = 1

    # 按数字升序排序并返回字典
    return dict(sorted(count_dict.items()))
#------------------------------------------------------------
def affinity_count(seeds:list[str],explore_nodes:list[str],filter_value:int)->list:

    explore_memories = query_networkx_multi(explore_nodes)
    seeds_memories=query_networkx_multi(seeds)
    affinity_dict=calculate_affinity(seeds_memories,explore_memories)
    res=[]
    for key,item in affinity_dict.items():
        if item>filter_value:
            res.append(key)
    return res

def affinity_count_mem(seeds:list[str],explore_nodes:list[str],filter_value:float)->list:

    explore_memories = query_networkx_multi(explore_nodes)
    seeds_memories=query_networkx_multi(seeds)
    affinity_dict=calculate_affinity_mem(seeds_memories,explore_memories)
    res=[]
    for key,item in affinity_dict.items():
        if item>filter_value:
            res.append(key)
    return res
def get_answer(question:str, ents: list, query_embedding,conversation_num):
    global source_node_num
    global walked_node_num
    #---------seeds select-------------
    ents = [item.lower() for item in ents]
    ents=list(set(ents))
    seeds=[]
    sim_nodes=[]
    best_matching_nodes=[]
    explore_nodes = []
    affinity_nodes=[]
    page_rank_nodes=[]
    affinity_mem_nodes=[]
    emb_sim_nodes=[]

    if USE_RULE_METHOD_FIND_NODE:
        best_matching_nodes = find_best_matching_nodes(question, ents, top_k=13)
    if USE_EMBEDDING_FIND_NODE:
        collection_name=f"locomo_conversation_nodes_{conversation_num}"
        need_node_names=[]
        node_results = milvus_client.fetch_node_from_milvus(query_embedding, collection_name)
        for node in node_results:
            need_node_names.append([node.entity.get("content"), node.score])
        unique_sorted = list(dict(sorted(need_node_names, key=lambda x: x[1], reverse=True)).items())
        sim_nodes=[item[0] for item in unique_sorted[:6]]
    seeds+=ents
    seeds+=best_matching_nodes
    seeds+=sim_nodes
    seeds=list(set(seeds))
    source_node_num += len(ents)


    #--------拓展节点--------
    if GRAPH_EXPLORE_DEPTH>0:
        explore_nodes=find_related_nodes_via_graph_algorithms(seeds,max_hops=GRAPH_EXPLORE_DEPTH)

    #--------亲和度计算------
    if SELECT_METHOD =="AffinityCount":
        affinity_nodes=affinity_count(seeds,explore_nodes,filter_value=0)
    if SELECT_METHOD =="PageRank":
        page_rank_nodes=page_rank(explore_nodes)
    if SELECT_METHOD == "AffinityMemRate":
        affinity_mem_nodes = affinity_count_mem(seeds, explore_nodes, filter_value=0.03)
    if SELECT_METHOD == "EmbSim":
        emb_sim_nodes=explore_nodes
    if SELECT_METHOD == "None":
        emb_sim_nodes=explore_nodes
    all_nodes=seeds+affinity_nodes+page_rank_nodes+affinity_mem_nodes+emb_sim_nodes
    all_nodes=list(set(all_nodes))
    walked_node_num += len(all_nodes)
    #-------获取最终的记忆-------
    all_ids = list({i for ids in query_networkx_multi(all_nodes).values() for i in ids})  # 全局去重
    all_ids =list(set(all_ids))
    if not all_ids :
        print("未找到任何 memory id")
        return {"Answer":"null"}
    collection_name=f"""locomo_exp_conversation_{conversation_num}"""
    # print(collection_name)
    
    if SELECT_METHOD=="AffinityCount":
        hits = milvus_client.fetch_from_milvus(collection_name=collection_name, limit=-1, ids=all_ids,
                                               vector=query_embedding)
    elif SELECT_METHOD=="AffinityMemRate":
        hits = milvus_client.fetch_from_milvus(collection_name=collection_name, limit=-1, ids=all_ids,
                                               vector=query_embedding)
    elif SELECT_METHOD=="PageRank":
        hits = milvus_client.fetch_from_milvus(collection_name=collection_name, limit=20, ids=all_ids,
                                               vector=query_embedding)                                    
    elif SELECT_METHOD=="EmbSim":
        hits=milvus_client.fetch_from_milvus(collection_name=collection_name,limit=20,ids=all_ids,vector=query_embedding)
    
    else:
        hits=milvus_client.fetch_from_milvus(collection_name=collection_name,limit=-1,ids=all_ids,vector=query_embedding)
    if len(hits)==0:
        return {"Answer": ""}
    texts = []
    embeddings=[]
    for hit in hits:
        pk     = hit.id
        score  = hit.score
        text   = hit.entity.get("content")   # output_fields 里声明的字段
        if text in texts: continue
        embedding = hit.entity.get("embedding")
        embeddings.append(embedding)
        texts.append(text)

    similarity_scores = batch_cosine_similarity(query_embedding, embeddings)
    sorted_items = sorted(
            zip(texts, similarity_scores, strict=False),
            key=lambda pair: pair[1],
            reverse=True,
        )
    top_items = sorted_items[:20] # 20条记忆给LLM
    memories=""
    for item in top_items:
        memories+=item[0]+"\n"
    res=asyncio.run(answer_agent.run(query=question,memory=memories))
    if res is None:
        return {"Answer":""}
    return {"Answer":res}
def process_item(qa_item:Dict,conversation_num:int)->Dict:
    question = qa_item["question"]
    category = qa_item["category"]
    golden   = qa_item["answer"]
    try:
        vector = embedding_llm.embeddings.create(
            model="text-embedding-v4",
            dimensions=1024,
            input=question,
        )
        vector = [r.embedding for r in vector.data][0]
        entities = extract_entities(query=question)
        answer=""
        if entities is not None:
            answer =get_answer(question, entities, vector,conversation_num).get("Answer")
        if answer is None:
            answer=""

    except Exception as e:
        traceback.print_exc()
        answer = f"[ERROR] {e}"

    return {
        "question": question,
        "answer": answer,
        "category": category,
        "golden_answer": golden
    }


def main(save_path,node_num_path):
    global source_node_num
    global walked_node_num
    #-----加载数据------
    locomo_df = pd.read_json("/env/Projects/gumanchang/MemOS/evaluation/data/locomo/locomo10.json")
    all_responses = {}
    with open(node_num_path, 'w', encoding='utf-8') as node_file:
        for group_idx in conversations:
            results: List[Dict] = []
            node_file.write(f"------round({round_num})---------\n")
            source_node_num = 0
            walked_node_num = 0
            qa_set = locomo_df["qa"].iloc[group_idx]
            group_id = f"locomo_exp_user_{group_idx}"
            qa_set_filtered = [qa for qa in qa_set if qa.get("category") != 5]


            #------加载图-------
            global G
            with open(f"""/env/Projects/gumanchang/GEM/graph_{group_idx}.pkl""", 'rb') as f:
                G = pickle.load(f)
            with ThreadPoolExecutor(max_workers=16) as pool:
                future_to_qa = {pool.submit(process_item, qa,group_idx): qa for qa in qa_set_filtered}

                for future in as_completed(future_to_qa):
                    res = future.result()
                    results.append(res)
                    # 实时打印进度，方便观察
                    print(f"[{len(results)}/{len(qa_set_filtered)}] {res['question'][:50]}...")
            node_file.write(f"""conversation_{group_idx}:{source_node_num}/{walked_node_num}""")
            all_responses[group_id] = results
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_responses, f, ensure_ascii=False, indent=2)

    print("全部完成，已写入 qa_results.json")

def create_dir(file_path:str):
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"目录 '{directory}' 已创建")

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument(
        "--ExtractMethod",
        type=str,
        default="naive",
        choices=["naive","parallel","iterate"],
        help="节点提取方法"
    )
    parser.add_argument(
        "--UseRuleMethodFindNode",
        type=bool,
        default=True,
        help="是否使用规则提取节点"
    )
    parser.add_argument(
        "--UseEmbeddingFindNode",
        type=bool,
        default=False,
        help="是否使用embedding提取节点"
    )
    parser.add_argument(
        "--GraphExploreDepth",
        type=int,
        default=4,
        help="是否使用embedding提取节点"
    )
    parser.add_argument(
        "--SelectMethod",
        type=str,
        default="EmbSim",
        choices=["PageRank", "AffinityMemRate", "AffinityCount","EmbSim","None"],
        help="节点提取方法"
    )
    parser.add_argument(
        "--RoundNum",
        type=int,
        default=2,
        help="节点提取方法"
    )
    parser.add_argument(
        "--FilePath",
        type=str,
        default="/env/Projects/tqd/GEM/eval/result/best_result_8B_new"
    )
    args=parser.parse_args()
    EXTRACT_METHOD=args.ExtractMethod
    USE_EMBEDDING_FIND_NODE=args.UseEmbeddingFindNode
    USE_RULE_METHOD_FIND_NODE=args.UseRuleMethodFindNode
    GRAPH_EXPLORE_DEPTH=args.GraphExploreDepth
    SELECT_METHOD=args.SelectMethod
    ROUND_NUM=args.RoundNum
    FILE_PATH=args.FilePath
    for round_num in range(3):
        json_path=f"""{FILE_PATH}/round{round_num}/result.json"""
        create_dir(json_path)
        node_num_path = f"""{FILE_PATH}/round{round_num}/node_nums.txt"""
        create_dir(node_num_path)
        main(save_path=json_path,node_num_path=node_num_path)
