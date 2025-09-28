import json

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, ModelSettings, Runner, trace
from openai import OpenAI

from MemPro.agent.eval_agent.structure.output.extract_entities_structure import ExtractEntitiesStructure

class ScoreAgent:
    _instance = None
    prompt: str
    api_key:str
    base_url:str
    model_name:str
    prompt:str

    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(ScoreAgent, cls).__new__(cls)
        return cls._instance

    def read_config(self):
        with open("/env/Projects/tqd/GEM/config/config.json","r") as f:
          config_json = json.load(f)
        self.api_key=config_json.get("llm").get("api_key")
        self.base_url=config_json.get("llm").get("base_url")
        self.model_name=config_json.get("llm").get("model_name")


    def __init__(self) -> None:
        self.read_config()
        self.read_prompt()
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def read_prompt(self):
        with open("/env/Projects/tqd/GEM/agent/eval_agent/prompt/extract_entities_prompt.txt") as f:
            self.prompt= f.read().strip()

    def run(self,query:str,nodes_name:list,nums:int):
        self.read_prompt()
        prompt = self.prompt.format(
            nums=nums,
            query=query,
            nodes_name=nodes_name
        )
        resp=self.client.chat.completions.create(
            model="30b",  # 根据你实际部署的模型名修改
            messages=[
                {"role": "system", "content": prompt}
            ],
            temperature=0.6,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False}
            },
            # extra_body={"enable_thinking": False},
            max_tokens=1024
        )
        content = resp.choices[0].message.content.strip()
        result_dict = json.loads(content)
        return result_dict