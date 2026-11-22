"""메모리 계층 (6장).

단기 메모리는 체크포인터가 thread_id로 관리하고, 장기 메모리는 Store가
user_id로 관리한다. 두 식별자는 책임이 다르다. 스레드가 바뀌어도 같은
사용자라면 선호와 과거 업무 맥락은 이어져야 한다.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Annotated, Optional

from langchain_core.messages import trim_messages
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from typing_extensions import TypedDict

from ..models import get_llm
from ..persistence import get_checkpointer, get_store
from ..prompts.system import AGENT_SYSTEM_PROMPT
from ..tools import ALL_TOOLS

MAX_CONTEXT_TOKENS = 2000


@dataclass(frozen=True)
class MemoryRecord:
    """장기 기억 하나.

    내용만 저장하지 않고 출처·신뢰도·만료 시점을 함께 둔다. 그래야 오래되거나
    근거가 약한 기억을 나중에 갱신하거나 버릴 수 있다.
    """

    memory_type: str          # semantic(일반 사실) | episodic(특정 사건)
    scope: str                # user | task | team | org
    content: str
    evidence_count: int
    confidence: float
    created_at: str
    expires_at: Optional[str] = None


def build_memory_record(
    content: str,
    memory_type: str = "semantic",
    scope: str = "user",
    evidence_count: int = 1,
    confidence: float = 0.8,
    ttl_days: Optional[int] = None,
) -> MemoryRecord:
    """만료 시점을 계산해 기억 레코드를 만든다."""
    now = datetime.now()
    expires_at = (now + timedelta(days=ttl_days)).isoformat() if ttl_days else None
    return MemoryRecord(
        memory_type=memory_type,
        scope=scope,
        content=content,
        evidence_count=evidence_count,
        confidence=confidence,
        created_at=now.isoformat(),
        expires_at=expires_at,
    )


@dataclass
class Context:
    """실행마다 전달하는 런타임 컨텍스트.

    user_id를 상태가 아닌 컨텍스트로 넘기는 이유는, 대화 상태(thread)와
    사용자 식별(user)의 책임이 다르기 때문이다.
    """

    user_id: str


class MemoryState(TypedDict):
    messages: Annotated[list, add_messages]
    long_term_context: str


def seed_long_term_memory(store: BaseStore, user_id: str) -> None:
    """예시용 장기 기억을 적재한다. 실제로는 대화에서 추출해 쌓는다."""
    store.put(
        ("users", user_id, "preferences"),
        "response_format",
        asdict(
            build_memory_record(
                "표 형태의 요약을 선호한다",
                memory_type="semantic",
                scope="user",
                evidence_count=3,
                confidence=0.9,
                ttl_days=180,
            )
        ),
    )
    store.put(
        ("users", user_id, "work_history"),
        "busan-trip-policy",
        asdict(
            build_memory_record(
                "부산 출장 규정(숙박비 기준)을 검토한 이력이 있다",
                memory_type="episodic",
                scope="task",
                evidence_count=2,
                confidence=0.8,
                ttl_days=30,
            )
        ),
    )


def build_memory_graph(checkpointer=None, store=None):
    """단기·장기 메모리를 모두 갖춘 에이전트 그래프를 만든다."""
    llm_with_tools = get_llm(temperature=0).bind_tools(ALL_TOOLS)

    def load_memory(state: MemoryState, runtime: Runtime[Context]) -> dict:
        """Store에서 사용자 선호와 과거 업무 맥락을 불러온다."""
        user_id = runtime.context.user_id
        store_ = runtime.store
        parts: list[str] = []

        pref = store_.get(("users", user_id, "preferences"), "response_format")
        if pref:
            parts.append(f"- [선호] {pref.value['content']}")

        last = state["messages"][-1].content if state["messages"] else ""
        for item in store_.search(("users", user_id, "work_history"), query=last):
            parts.append(f"- [이력] {item.value['content']}")

        return {"long_term_context": "\n".join(parts)}

    def assistant(state: MemoryState) -> dict:
        """장기 기억을 프롬프트에 주입하고, 오래된 메시지는 잘라낸다."""
        content = AGENT_SYSTEM_PROMPT
        if state.get("long_term_context"):
            content += f"\n\n[사용자 장기 기억]\n{state['long_term_context']}"

        # 트리밍은 모델에 넘길 프롬프트만 줄인다.
        # 체크포인터에 저장된 원본 대화는 그대로 남는다
        trimmed = trim_messages(
            state["messages"],
            max_tokens=MAX_CONTEXT_TOKENS,
            strategy="last",
            token_counter=get_llm(),
            start_on="human",
        )
        response = llm_with_tools.invoke(
            [{"role": "system", "content": content}] + trimmed
        )
        return {"messages": [response]}

    builder = StateGraph(MemoryState, context_schema=Context)
    builder.add_node("load_memory", load_memory)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(ALL_TOOLS))
    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")

    return builder.compile(
        checkpointer=checkpointer or get_checkpointer(),  # 단기: thread_id별 상태
        store=store or get_store(),                      # 장기: user_id별 선호·이력
    )