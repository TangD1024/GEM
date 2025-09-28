import json
import threading

from langchain_openai import OpenAIEmbeddings
from pymilvus import MilvusClient,connections, utility, FieldSchema, CollectionSchema, DataType, Collection,MilvusClient
from openai import OpenAI as OpenAiClient


class MilvusManageClient:
    _instance = None
    model_name:str
    api_key:str
    base_url:str
    uri:str
    collection_name:str
    milvus_clients={}
    embedding_llm=None


    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(MilvusManageClient, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        """初始化客户端，仅在首次创建实例时执行"""
        # 防止重复初始化
        if hasattr(self, '_initialized') and self._initialized:
            return
        self._lock = threading.Lock()
        self.read_config()
        self._initialized = False

    def read_config(self):
        with open("/env/Projects/tqd/GEM/config/config.json", "r") as f:
            config_json = json.load(f)
        self.model_name = config_json.get("embedding").get("model_name")
        self.api_key = config_json.get("embedding").get("api_key")
        self.base_url = config_json.get("embedding").get("base_url")
        self.uri=config_json.get("milvus").get("uri")

    def initialize(self) -> bool:
        """初始化连接，返回是否成功"""
        if self._initialized:
            return True

        try:
            # self.milvus_client=MilvusClient(uri=self.uri,user="root",password="Milvus")
            self.embedding_llm=OpenAiClient( api_key=self.api_key, base_url=self.base_url)

            # 测试连接
            return True
        except Exception as e:
            print(f"初始化失败：{str(e)}")
        return False
    def close(self) -> None:
        """关闭客户端连接"""
        self.close_collection()
        self.embedding_llm=None
        self.milvus_client = {}
        self._initialized = False
        print("Milvus客户端已关闭")

    def __del__(self):
        """对象销毁时自动关闭连接"""
        self.close()
    def drop_collection(self):
        for key in self.milvus_clients.keys():
            self.milvus_clients.get(key).drop_collection(collection_name=key)
            self.milvus_clients.get(key).close()

    def close_collection(self):
        for key in self.milvus_clients.keys():
            self.milvus_clients.get(key).close()

    def fetch_from_milvus(self,collection_name:str,limit:int,ids: list[str], vector: list):
        ids_str=""
        if ids:
            ids_str = ", ".join([str(i) for i in ids])
        if collection_name not in self.milvus_clients:
            with self._lock:
                if collection_name not in self.milvus_clients:
                    self.milvus_clients[collection_name] = MilvusClient(uri=self.uri, user="root", password="Milvus")
                    if self.milvus_clients[collection_name].has_collection(collection_name=collection_name):
                        self.milvus_clients[collection_name].load_collection(collection_name)
        if limit>0:
            res = self.milvus_clients[collection_name].search(
                data=[vector],
                limit=limit * 2,
                collection_name=collection_name,
                filter=f"id in [{ids_str}]",  # 例如 "id in ['a','b','c']"
                output_fields=["*"]
            )  # 使用 ** 解包参数
        else:
            res = self.milvus_clients[collection_name].search(
                data=[vector],
                collection_name=collection_name,
                filter=f"id in [{ids_str}]",  # 例如 "id in ['a','b','c']"
                output_fields=["*"]
            )  # 使用 ** 解包参数
        hits = res[0]
        return hits





    def fetch_node_from_milvus(self,vector: list, collection_name: str):
        """
        根据 id 列表批量查询 Milvus Collection，返回 dict{id -> row}
        """
        # 获取该用户的节点Milvus客户端
        if collection_name not in self.milvus_clients:
            with self._lock:
                if collection_name not in self.milvus_clients:
                    self.milvus_clients[collection_name] = MilvusClient(uri=self.uri, user="root", password="Milvus")
                    if self.milvus_clients[collection_name].has_collection(collection_name=collection_name):
                        self.milvus_clients[collection_name].load_collection(collection_name)

        res = self.milvus_clients[collection_name].search(
            data=[vector],
            limit=20,
            collection_name=collection_name,
            output_fields=["id","content"]
        )
        hits = res[0]
        return hits
