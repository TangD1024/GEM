import asyncio
import json
from json import JSONDecodeError

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, ModelSettings, Runner, trace
from openai import OpenAI, RateLimitError

from MemPro.agent.eval_agent.structure.output.extract_entities_structure import ExtractEntitiesStructure

class ExtractEntitiesIterateAgent:
    _instance = None
    prompt: str
    api_key:str
    base_url:str
    model_name:str
    prompt:str

    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(ExtractEntitiesIterateAgent, cls).__new__(cls)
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
        with open("/env/Projects/tqd/GEM/agent/eval_agent/prompt/extract_entities_iterate_prompt.txt") as f:
            self.prompt= f.read().strip()

    async def run(self,query:str,entities:list):
        self.read_prompt()
        prompt = self.prompt.format(
            query=query,
            entities=entities
        )
        MAX_RETRIES = 3
        raw = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # 每次重试都把温度稍微调高一点，避免重复输出错误格式
                temperature = 0.6 + (attempt - 1) * 0.1

                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": prompt}
                    ],
                    temperature=temperature,  # 使用调整后的温度
                    # extra_body={"enable_thinking": False},
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False}
                    },
                    max_tokens=1024
                )

                raw = resp.choices[0].message.content.strip()

                import json_repair
                entities = json_repair.loads(raw)
                #print('entities: ', entities)
                if isinstance(entities, list):
                    return [e.strip() for e in entities if e.strip()]
                else:
                    return [raw] # 兜底：如果模型没返回列表，就把整段当单个实体
                # print(f'原始响应 (尝试 {attempt}): {raw}')

                # 尝试多种方式解析JSON
                result_dict = json.loads(raw)

                return result_dict

            except (JSONDecodeError, KeyError, ValueError, RateLimitError, Exception) as e:
                print(f"[AI响应] JSON解析失败（第{attempt}/{MAX_RETRIES}次）: {e}")

                if attempt == MAX_RETRIES:
                    # 最后一次仍失败：抛出带详细信息的异常
                    error_msg = f"解析AI返回值失败，已重试{MAX_RETRIES}次。"
                    if raw:
                        error_msg += f"原始内容：{raw}"
                    raise RuntimeError(error_msg) from e
                else:
                    # 短暂延迟后再试（指数退避）
                    delay = 2 * attempt
                    print(f"等待{delay}秒后重试...")
                    await asyncio.sleep(delay)

        return None