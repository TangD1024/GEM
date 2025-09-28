import json

from agents import Agent, AsyncOpenAI, OpenAIChatCompletionsModel, ModelSettings, Runner, trace
from MemPro.agent.query_node_extract_agent.structure.output.node_structure import NodeStructure


class NodeExtractAgent:
    _instance = None
    agent: Agent
    prompt: str
    api_key: str
    base_url: str
    model_name: str

    def __new__(cls, *args, **kwargs):
        """确保只创建一个实例"""
        if not cls._instance:
            cls._instance = super(NodeExtractAgent, cls).__new__(cls)
        return cls._instance

    def read_config(self):
        with open("/env/Projects/tqd/GEM/config/config.json", "r") as f:
            config_json = json.load(f)
        self.api_key = config_json.get("llm").get("api_key")
        self.base_url = config_json.get("llm").get("base_url")
        self.model_name = config_json.get("llm").get("model_name")

    def __init__(self) -> None:
        self.read_config()
        self.read_prompt()
        external_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.agent = Agent(
            name="web search",
            model=OpenAIChatCompletionsModel(
                model=self.model_name,
                openai_client=external_client,
            ),
            model_settings=ModelSettings(tool_choice="none", extra_body={"enable_thinking": False}),
            output_type=NodeStructure,
            instructions=self.prompt,
        )

    def read_prompt(self):
        with open("/env/Projects/tqd/GEM/agent/query_node_extract_agent/prompt/node_extract_prompt.txt") as f:
            self.prompt = f.read().strip()

    async def run(self, query: str) -> NodeStructure:
        res = None
        with trace(workflow_name="Conversation"):
            res = await Runner.run(self.agent, input=query,
                                   previous_response_id=res.last_response_id if res else None)
        return res.final_output_as(NodeStructure)
