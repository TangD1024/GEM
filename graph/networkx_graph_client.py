import json
from datetime import datetime

import networkx as nx
import os, pickle
from pyvis.network import Network
import matplotlib.pyplot as plt
class NetworkxClient:
    _instance = None
    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(NetworkxClient, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化客户端，仅在首次创建实例时执行"""
        # 防止重复初始化
        self.graph = None
        self.driver = None
        if hasattr(self, '_initialized') and self._initialized:
            return

        self.read_config()
        self._initialized = False

    def read_config(self):
        with open("/env/Projects/tqd/GEM/config/config.json", "r") as f:
            config_json = json.load(f)

    def graph_initialize(self):
        self.graph=nx.Graph()

    def insert_or_update_nodes(self,user_id:str,conversation_id:str,node_id:str,tags:list,memory_id:int):
        current_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if node_id in self.graph:
            # 更新节点属性，处理 tags 和 memory 的去重合并
            existing_node = self.graph.nodes[node_id]
            new_tags = list(set(existing_node.get("tags", []) + tags)) if tags else existing_node.get("tags", [])
            new_memory = list(set(existing_node.get("memory", []) + [memory_id])) if memory_id else existing_node.get(
                "memory", [])
            self.graph.nodes[node_id].update({
                "memory": new_memory,
                "tags": new_tags,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "datetime": current_datetime
            })
        else:
            # 添加新节点
            self.graph.add_node(node_id,
                           name=node_id,
                           memory=[memory_id],
                           tags=tags,
                           user_id=user_id,
                           conversation_id=conversation_id,
                           datetime=current_datetime)

    def insert_or_update_relationship(self,source_id:str,target_id:str,types:list):
        if source_id in self.graph and target_id in self.graph:
            if self.graph.has_edge(source_id, target_id):
                # 边已存在，合并types
                existing_types = self.graph[source_id][target_id].get('types', [])
                if not isinstance(existing_types, list):
                    existing_types = existing_types
                new_types = existing_types + types
                self.graph[source_id][target_id]['types'] = new_types
            else:
                # 边不存在，直接添加
                self.graph.add_edge(source_id, target_id, types=types)

    def graph_drop(self):
        self.graph.clear()

    def save_graph(self, file_path="graph_30B.pkl"):
        """
         保存图对象到文件
         :param graph_obj: NetworkX 图对象
         :param file_path: 保存路径，默认为 graph_30B.pkl
         """
        # nx.write_adjlist(graph_obj, file_path)
        with open(file_path, 'wb') as f:  # 注意二进制模式 wb
            pickle.dump(self.graph, f, pickle.HIGHEST_PROTOCOL)
        print(f"图已保存到 {file_path}")

    def save_graph_as_html(self, file_path="graph_30B.html"):
        """
        将 NetworkX 图对象保存为交互式 HTML 文件
        :param graph_obj: NetworkX 图对象
        :param file_path: 保存路径，默认为 graph_30B.html
        """
        # 创建 Pyvis 网络对象
        net = Network(height="800px", width="100%", bgcolor="#ffffff", font_color="#000000")

        # 从 NetworkX 图中添加节点和边
        net.from_nx(self.graph)

        # 保存为 HTML 文件
        net.save_graph(file_path)
        print(f"图已保存为 HTML 文件: {file_path}")

    def draw_and_save_graph(self, file_path="graph_30B.png"):
        """
        绘制图并保存为图像文件
        :param graph_obj: NetworkX 图对象
        :param file_path: 保存路径，默认为 graph_30B.png
        """
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(self.graph)  # 布局算法
        nx.draw(self.graph, pos, with_labels=True, node_color='skyblue', node_size=500, edge_color='gray', font_size=10)
        plt.savefig(file_path)
        plt.close()
        print(f"图已绘制并保存到 {file_path}")