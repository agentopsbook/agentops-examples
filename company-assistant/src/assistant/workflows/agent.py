"""기본 에이전트 그래프 (4장).

LLM이 도구를 고르고, 도구가 실행되고, 결과를 보고 다시 판단하는 순환을
StateGraph로 직접 구성한다. create_agent()가 내부에서 하는 일과 같지만
노드와 에지를 드러내 두면 흐름을 제어할 자리가 생긴다.
"""

from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from ..persistence import get_checkpointer
from ..models import get_llm
from ..prompts.system import AGENT_SYSTEM_PROMPT
from ..tools import ALL_TOOLS, Role, get_permitted_tools


class AgentState(TypedDict):
    """에이전트가 공유하는 상태.

    add_messages는 리듀서다. 노드가 새 메시지를 반환하면 기존 목록을
    덮어쓰지 않고 뒤에 누적한다.
    """

    messages: Annotated[list, add_messages]


def build_agent_graph(role: Role = Role.EMPLOYEE, checkpointer=None):
    """역할에 허용된 도구만 묶어 에이전트 그래프를 만든다.

    권한 필터링을 그래프 생성 시점에 적용하므로, 권한 밖 도구는 모델의
    컨텍스트에 아예 올라가지 않는다.
    """
    tools = get_permitted_tools(role, ALL_TOOLS)
    # 도구 호출은 결정론적이어야 하므로 설정값 대신 0을 쓴다
    llm_with_tools = get_llm(temperature=0).bind_tools(tools)

    def assistant(state: AgentState) -> dict:
        """LLM을 호출해 다음 행동을 결정하는 노드."""
        system = {"role": "system", "content": AGENT_SYSTEM_PROMPT}
        return {"messages": [llm_with_tools.invoke([system] + state["messages"])]}

    builder = StateGraph(AgentState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "assistant")
    # tools_condition: 응답에 tool_calls가 있으면 tools로, 없으면 END로
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")

    # 설정에 따라 PostgreSQL 또는 인메모리가 선택된다. 그래프 코드는 그대로다
    return builder.compile(checkpointer=checkpointer or get_checkpointer())
