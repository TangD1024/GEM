import json

from langchain_openai import OpenAIEmbeddings
from pymilvus import MilvusClient,connections, utility, FieldSchema, CollectionSchema, DataType, Collection,MilvusClient
from openai import OpenAI as OpenAiClient


class MilvusDBClient:
    _instance = None
    model_name:str
    api_key:str
    base_url:str
    uri:str
    collection_name:str
    milvus_client=None
    embedding_llm=None
    collection_names=[]


    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(MilvusDBClient, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化客户端，仅在首次创建实例时执行"""
        # 防止重复初始化
        if hasattr(self, '_initialized') and self._initialized:
            return

        self.read_config()
        self._initialized = False

    def read_config(self):
        with open("/env/Projects/tqd/GEM/config/config.json", "r") as f:
            config_json = json.load(f)
        self.model_name = config_json.get("embedding").get("model_name")
        self.api_key = config_json.get("embedding").get("api_key")
        self.base_url = config_json.get("embedding").get("base_url")
        self.uri=config_json.get("milvus").get("uri")
        self.collection_name = config_json.get("milvus").get("collection_name")

    def initialize(self) -> bool:
        """初始化连接，返回是否成功"""
        if self._initialized:
            return True

        try:
            self.milvus_client=MilvusClient(uri=self.uri,user="root",password="Milvus")
            self.embedding_llm=OpenAiClient( api_key=self.api_key, base_url=self.base_url)

            # 测试连接
            return True
        except Exception as e:
            print(f"初始化失败：{str(e)}")
        return False
    def close(self) -> None:
        """关闭客户端连接"""
        if self.milvus_client:
            for i in self.collection_names:
                self.milvus_client.release_collection(i)
            self.milvus_client.close()
            self.embedding_llm=None
            self.milvus_client = None
            self._initialized = False
            print("Milvus客户端已关闭")

    def __del__(self):
        """对象销毁时自动关闭连接"""
        self.close()
    def drop_collection(self,collection_name:str):
        self.milvus_client.drop_collection(collection_name=collection_name)

    def create_collection(self,collection_name:str):
        if self.milvus_client.has_collection(collection_name=collection_name):
            print("collection has created")
            return
        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024),
        ]

        # 创建集合模式
        schema = CollectionSchema(fields, description="locomo conversation embedding storage")

        # 创建集合
        self.milvus_client.create_collection(
            collection_name=collection_name,
            schema=schema
        )

        # 准备索引参数
        index_params = self.milvus_client.prepare_index_params()

        # 添加索引 - 修正了"ndex_type"拼写错误
        index_params.add_index(
            field_name="embedding",
            index_type="IVF_FLAT",  # 修正拼写错误
            metric_type="COSINE",
            params={"nlist": 128}
        )

        # 创建索引
        self.milvus_client.create_index(
            collection_name=collection_name,
            index_params=index_params
        )

    def insert_milvus_db(self,collection_name:str,content:str):
        data = [{"content": content, "embedding": self.embedding_llm.embeddings.create(model='text-embedding-v4',dimensions=1024,input=content).data[0].embedding}]
        return self.milvus_client.insert(collection_name=collection_name, data=data)

    def search(self, collection_name: str, query: str,limit_num=10, ids: list = None):
        vector = self.embedding_llm.embeddings.create(model='text-embedding-v4',dimensions=1024,input=query).data[0].embedding
        if collection_name not in self.collection_names:
            self.milvus_client.load_collection(collection_name)
            self.collection_names.append(collection_name)
        # 构造搜索参数（兼容不同 pymilvus 版本）
        search_params = {
            "collection_name": collection_name,
            "data": [vector],
            "anns_field": "embedding",  # 确保字段名正确
            "limit": limit_num,
            "output_fields": ["*"],
        }

        # 仅在 ids 非空时添加 expr 条件
        if ids:
            ids_str = ", ".join([str(i) for i in ids])
            search_params["filter"] = f"id in [{ids_str}]"

        res = self.milvus_client.search(**search_params)  # 使用 ** 解包参数

        nodes = []
        for hits in res:
            for hit in hits:
                nodes.append(hit)
        return nodes
    def fetch_from_milvus(self,collection_name:str,limit:int,ids: list[str], vector: list):
        ids_str=""
        if ids:
            ids_str = ", ".join([str(i) for i in ids])
        if collection_name not in self.collection_names:
            self.milvus_client.load_collection(collection_name)
            self.collection_names.append(collection_name)
        res = self.milvus_client.search(
            data=[vector],
            limit=limit * 2,
            collection_name=collection_name,
            filter=f"id in [{ids_str}]",  # 例如 "id in ['a','b','c']"
            output_fields=["*"]
        )  # 使用 ** 解包参数
        hits = res[0]
        return hits

    def query_entities(self,target_content_list:list,collection_name:str):
        if collection_name not in self.collection_names:
                self.milvus_client.load_collection(collection_name)
                self.collection_names.append(collection_name)
        filter_expression = f"content in {target_content_list}"
        query_result = self.milvus_client.query(
            collection_name=collection_name,
            filter=filter_expression,  # 过滤表达式
            output_fields=["id", "content", "embedding"],  # 指定要返回的字段，包括向量字段（如果需
        )
        if len(query_result)>0:
            return query_result[0]['embedding']
        else:
            return None

    def fetch_node_from_milvus(self,vector: list, collection_name: str):
        """
        根据 id 列表批量查询 Milvus Collection，返回 dict{id -> row}
        """
        # 获取该用户的节点Milvus客户端
        if collection_name not in self.collection_names:
            self.milvus_client.load_collection(collection_name)
            self.collection_names.append(collection_name)

        res = self.milvus_client.search(
            data=[vector],
            limit=20,
            collection_name=collection_name,
            output_fields=["*"]
        )
        hits = res[0]
        return hits
