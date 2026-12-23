import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from volagent.agent import VolAgent
from volagent.llm import OfflinePlanner


class ScriptedModel(BaseChatModel):
    """按顺序吐出预先写好的回复，用来精确制造各种情况。"""

    replies: list[AIMessage]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.replies[min(self.cursor, len(self.replies) - 1)]
        self.cursor += 1
        return ChatResult(
            generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))]
        )


def tool_call(name, args, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def make_agent(tmp_path):
    agents = []

    def build(model=None):
        agent = VolAgent(model or OfflinePlanner(), tmp_path / "state.db", tmp_path / "reports")
        agents.append(agent)
        return agent

    yield build
    for agent in agents:
        agent.close()
