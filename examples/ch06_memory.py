"""
제6장. Memory, 멀티에이전트, 사내 비서 배포
============================================================
ch05까지의 코드를 기반으로 6장 기능(장기 기억, 멀티에이전트, 워크플로 handoff, 서빙)을 누적 추가한 예제.

실행 전 필수:
  uv sync
  examples/.env 파일에 API 키 설정

사용법:
  python ch06_memory.py <섹션명>
  python ch06_memory.py all
"""

import json
import os
import sys
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Annotated, Optional

warnings.filterwarnings("ignore", message="Core Pydantic V1")

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

load_dotenv()

model = os.getenv("MODEL_NAME", "gpt-4o-mini")


# ============================================================
# 공통 Mock 데이터 (ch03에서 이어받음)
# ============================================================

COMPANY_POLICIES = {
    "연차": (
        "연차 규정: 입사 1년 미만은 매월 1일씩 발생(최대 11일), "
        "1년 이상은 15일 부여. 3년 이상 근속 시 2년마다 1일 추가(최대 25일). "
        "연차는 당해 연도 내 사용해야 하며, 미사용 연차는 이월되지 않습니다. "
        "연차 신청은 최소 3일 전에 팀장 승인을 받아야 합니다."
    ),
    "출장": (
        "출장 규정: 국내 출장은 팀장 승인, 해외 출장은 본부장 승인이 필요합니다. "
        "출장비는 실비 정산 원칙이며, 숙박비 상한은 국내 15만원/박, "
        "해외는 지역별 상이합니다. 출장 보고서는 복귀 후 3일 이내 제출해야 합니다."
    ),
    "재택근무": (
        "재택근무 규정: 주 2회까지 재택근무가 가능합니다. "
        "재택근무 시 오전 9시까지 메신저로 업무 시작을 알리고, "
        "오후 6시에 업무 종료 보고를 해야 합니다. "
        "재택근무 신청은 전일 오후 6시까지 시스템에서 완료해야 합니다."
    ),
    "경조사": (
        "경조사 규정: 본인 결혼 5일, 자녀 결혼 1일, "
        "부모/배우자 사망 5일, 형제자매 사망 3일의 경조휴가가 부여됩니다. "
        "경조금은 본인 결혼 10만원, 부모 회갑 5만원, 사망 시 10만원입니다."
    ),
}

LEAVE_BALANCE = {
    "김철수": {"총_연차": 15, "사용": 7, "잔여": 8},
    "이영희": {"총_연차": 17, "사용": 12, "잔여": 5},
    "박민수": {"총_연차": 15, "사용": 3, "잔여": 12},
    "정수진": {"총_연차": 20, "사용": 15, "잔여": 5},
}

MEETING_SCHEDULE = {
    "김철수": [
        {"시간": "10:00-11:00", "제목": "주간 스프린트 회의", "장소": "회의실 A"},
        {"시간": "14:00-15:00", "제목": "신규 프로젝트 킥오프", "장소": "대회의실"},
    ],
    "이영희": [
        {"시간": "09:30-10:00", "제목": "1:1 미팅 (팀장)", "장소": "회의실 B"},
        {"시간": "11:00-12:00", "제목": "디자인 리뷰", "장소": "회의실 C"},
        {"시간": "16:00-17:00", "제목": "고객사 미팅", "장소": "외부 (강남)"},
    ],
    "박민수": [
        {"시간": "13:00-14:00", "제목": "기술 세미나", "장소": "대회의실"},
    ],
    "정수진": [],
}


# ch04에서 이어받은 회의실 데이터 — 6.3 워크플로 handoff에서 쓰기 작업 대상이 된다
MEETING_ROOMS = {
    "회의실 A": {"수용인원": 6, "장비": ["화이트보드", "모니터"]},
    "회의실 B": {"수용인원": 4, "장비": ["화이트보드"]},
    "회의실 C": {"수용인원": 8, "장비": ["화이트보드", "모니터", "화상카메라"]},
    "대회의실": {"수용인원": 20, "장비": ["빔프로젝터", "마이크", "화상카메라"]},
}

ROOM_RESERVATIONS: dict[str, list[dict]] = {
    "회의실 A": [{"시간": "10:00-11:00", "예약자": "김철수", "제목": "주간 스프린트 회의"}],
    "대회의실": [{"시간": "13:00-14:00", "예약자": "박민수", "제목": "기술 세미나"}],
}


# ============================================================
# ch05 5.3 사이드 이펙트 어휘 (복붙 재활용)
# ============================================================
# 6.3 워크플로 handoff에서 쓰기 작업(회의실 예약, 승인 발송)을 다루므로
# ch05의 ToolEffect/FailureType 어휘를 가져와 분류 근거를 남긴다.

from enum import Enum


class ToolEffect(str, Enum):
    READ         = "read"
    WRITE        = "write"
    IRREVERSIBLE = "irreversible"


class FailureType(str, Enum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    PARTIAL   = "partial"


TOOL_EFFECTS: dict[str, ToolEffect] = {
    "search_company_policy": ToolEffect.READ,
    "check_leave_balance":   ToolEffect.READ,
    "get_meeting_schedule":  ToolEffect.READ,
    "book_meeting_room":     ToolEffect.WRITE,
    "handoff_to_workflow":   ToolEffect.IRREVERSIBLE,
    "handoff_approval":      ToolEffect.IRREVERSIBLE,
}


# ============================================================
# 공통 도구 (ch03 도구 3개 + ch04 쓰기 도구 1개)
# ============================================================

@tool
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]

    results = []
    for key, value in COMPANY_POLICIES.items():
        if keyword in key or keyword in value:
            results.append(value)

    if results:
        return "\n\n".join(results)

    available = ", ".join(COMPANY_POLICIES.keys())
    return f"'{keyword}'에 해당하는 규정을 찾지 못했습니다. 검색 가능한 키워드: {available}"


@tool
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name in LEAVE_BALANCE:
        info = LEAVE_BALANCE[employee_name]
        return (
            f"{employee_name}님의 연차 현황: "
            f"총 {info['총_연차']}일 중 {info['사용']}일 사용, "
            f"잔여 {info['잔여']}일"
        )
    return f"'{employee_name}'님의 연차 정보를 찾을 수 없습니다."


@tool
def get_meeting_schedule(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in MEETING_SCHEDULE:
        return f"'{employee_name}'님의 일정 정보를 찾을 수 없습니다."

    meetings = MEETING_SCHEDULE[employee_name]
    if not meetings:
        return f"{employee_name}님은 오늘 예정된 회의가 없습니다."

    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for meeting in meetings:
        lines.append(f"  - {meeting['시간']} | {meeting['제목']} | {meeting['장소']}")
    return "\n".join(lines)


# ch04에서 이어받은 쓰기 도구 (ToolEffect.WRITE)
@tool
def book_meeting_room(room_name: str, time_slot: str, organizer: str, title: str) -> str:
    """회의실을 예약합니다. (쓰기 — 사이드 이펙트 발생)

    참석자 일정과 회의실 빈자리를 확인한 뒤에만 호출해야 합니다.
    time_slot은 "14:00-15:00" 형식으로 입력합니다.
    예: book_meeting_room("회의실 A", "14:00-15:00", "박민수", "주간 회의")
    """
    if room_name not in MEETING_ROOMS:
        return f"'{room_name}'은 존재하지 않는 회의실입니다."
    existing = ROOM_RESERVATIONS.get(room_name, [])
    for r in existing:
        if r["시간"] == time_slot:
            return f"'{room_name}'의 {time_slot}은 이미 '{r['예약자']}'님이 예약했습니다."
    ROOM_RESERVATIONS.setdefault(room_name, []).append(
        {"시간": time_slot, "예약자": organizer, "제목": title}
    )
    return f"'{room_name}' {time_slot} ({title}) — {organizer} 예약 완료."


# ============================================================
# 6.1 — Memory
# ============================================================

@dataclass
class Context:
    """런타임 컨텍스트. thread_id(체크포인터가 스레드 상태를 식별)와 달리,
    user_id로 Store의 사용자별 장기 메모리를 식별한다. — ch06 6.1"""

    user_id: str


@dataclass(frozen=True)
class MemoryRecord:
    """장기 기억 레코드. Store의 value(dict)로 저장되며 신뢰도·근거·만료 메타데이터를 함께 보관한다."""

    memory_type: str
    scope: str
    content: str
    evidence_count: int
    confidence: float
    created_at: str
    expires_at: Optional[str] = None


# 장기 기억 = LangGraph Store. 커스텀 dict 대신 공식 Store API(put/get/search)를 쓴다.
# 네임스페이스가 user_id 기준이므로 thread_id가 바뀌어도 같은 사용자의 정보를 조회한다.
def seed_long_term_memory(store: BaseStore, user_id: str):
    """사용자 선호(preferences)와 과거 업무 이력(work_history)을 Store에 적재한다."""
    store.put(
        ("users", user_id, "preferences"),
        "response_format",
        asdict(build_memory_record(
            content="박 과장은 표 형태의 요약을 선호한다",
            memory_type="semantic", scope="user",
            evidence_count=3, confidence=0.9, ttl_days=180,
        )),
    )
    store.put(
        ("users", user_id, "work_history"),
        "busan-trip-policy",
        asdict(build_memory_record(
            content="박 과장은 부산 출장 규정(숙박비 기준)을 검토한 이력이 있다",
            memory_type="episodic", scope="task",
            evidence_count=2, confidence=0.8, ttl_days=30,
        )),
    )


def build_memory_record(
    content: str,
    memory_type: str = "semantic",
    scope: str = "user",
    evidence_count: int = 1,
    confidence: float = 0.8,
    ttl_days: Optional[int] = None,
) -> MemoryRecord:
    now = datetime.now()
    expires_at = None
    if ttl_days is not None:
        expires_at = (now + timedelta(days=ttl_days)).isoformat()

    return MemoryRecord(
        memory_type=memory_type,
        scope=scope,
        content=content,
        evidence_count=evidence_count,
        confidence=confidence,
        created_at=now.isoformat(),
        expires_at=expires_at,
    )


MAX_RECENT_MESSAGES = 6


def compact_memory(messages: list[dict[str, str]]) -> dict[str, object]:
    """코드 6-4 흐름에 맞춘 요약 기반 메모리."""
    if len(messages) <= MAX_RECENT_MESSAGES:
        return {"summary": None, "recent_messages": messages}

    old_messages = messages[:-MAX_RECENT_MESSAGES]
    recent_messages = messages[-MAX_RECENT_MESSAGES:]

    summary = {
        "task_summary": "출장 규정 질의가 진행 중이며 숙박비/교통비는 정리되었고 승인 항목 확인이 남아 있음",
        "resolved": ["숙박비 기준 정리 완료", "교통비 기준 확인 완료"],
        "pending": ["팀장 승인 필요 항목 확인 필요"],
        "user_preference": ["표 형태 요약 선호"],
        "derived_from_count": len(old_messages),
    }
    return {"summary": summary, "recent_messages": recent_messages}


def format_summary(summary: Optional[dict[str, object]]) -> str:
    if summary is None:
        return "요약 없음"
    return (
        f"이전 대화 요약 ({summary['derived_from_count']}건): "
        f"{summary['task_summary']}"
    )


class MemoryState(TypedDict):
    messages: Annotated[list, add_messages]
    long_term_context: str


def section_6_1_memory():
    tools = [search_company_policy, check_leave_balance, get_meeting_schedule]
    llm_with_tools = ChatOpenAI(model=model, temperature=0).bind_tools(tools)

    print("=" * 60)
    print("[6.1] Memory — 단기(Checkpointer) → 장기(Store) + Runtime 컨텍스트")
    print("=" * 60)

    # --- 1단계: 단기 메모리 (Checkpointer만) ---
    def assistant(state: MessagesState) -> dict:
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    short_builder = StateGraph(MessagesState)
    short_builder.add_node("assistant", assistant)
    short_builder.add_node("tools", ToolNode(tools))
    short_builder.add_edge(START, "assistant")
    short_builder.add_conditional_edges("assistant", tools_condition)
    short_builder.add_edge("tools", "assistant")
    short_graph = short_builder.compile(checkpointer=InMemorySaver())  # 단기: thread_id별 상태

    def chat(message, thread_id):  # 단기 버전 (user_id 없음)
        result = short_graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return result["messages"][-1].content

    print("\n[단기 A] 다른 thread_id -> 문맥 분리")
    chat("부산 출장 규정 중 숙박비 기준을 정리해 줘", "business-trip-001")
    resp = chat("그중 팀장 승인이 필요한 항목만 알려줘", "business-trip-002")
    print(f"비서: {resp}\n")

    print("[단기 B] 같은 thread_id -> 이어받기")
    chat("부산 출장 규정 중 숙박비 기준을 정리해 줘", "business-trip-001")
    resp = chat("그중 팀장 승인이 필요한 항목만 알려줘", "business-trip-001")
    print(f"비서: {resp}\n")

    # --- 2단계: 장기 메모리 (Store + Runtime 확장) ---
    def load_memory_node(state: MemoryState, runtime: Runtime[Context]) -> dict:
        # 장기 기억은 Runtime으로 주입된 Store에서 user_id 기준으로 조회한다.
        user_id = runtime.context.user_id
        store = runtime.store
        parts = []
        pref = store.get(("users", user_id, "preferences"), "response_format")  # 키로 직접 조회
        if pref:
            parts.append(f"- [선호] {pref.value['content']}")
        last_message = state["messages"][-1].content if state["messages"] else ""
        for item in store.search(("users", user_id, "work_history"), query=last_message):  # 검색
            parts.append(f"- [이력] {item.value['content']}")
        return {"long_term_context": "\n".join(parts)}

    def assistant_with_memory(state: MemoryState) -> dict:
        system_content = (
            "당신은 친절하고 정확한 사내 비서 AI입니다. "
            "반드시 제공된 도구를 사용하여 사실을 확인한 뒤 답변하세요. "
            "도구 결과에 없는 세부 규정, 예시, 마감 기한을 임의로 추가하지 마세요. "
            "장기 기억은 사용자 선호와 맥락 보조용이며, 정책/연차/일정 사실은 항상 도구로 재확인하세요."
        )
        if state.get("long_term_context"):
            system_content += f"\n\n[사용자 장기 기억]\n{state['long_term_context']}"

        trimmed = trim_messages(
            state["messages"],
            max_tokens=2000,
            strategy="last",
            token_counter=ChatOpenAI(model="gpt-4o-mini"),
            start_on="human",
        )

        response = llm_with_tools.invoke(
            [{"role": "system", "content": system_content}] + trimmed
        )
        return {"messages": [response]}

    graph_builder = StateGraph(MemoryState, context_schema=Context)  # 런타임 컨텍스트 스키마
    graph_builder.add_node("load_memory", load_memory_node)
    graph_builder.add_node("assistant", assistant_with_memory)
    graph_builder.add_node("tools", ToolNode(tools))

    graph_builder.add_edge(START, "load_memory")
    graph_builder.add_edge("load_memory", "assistant")
    graph_builder.add_conditional_edges("assistant", tools_condition)
    graph_builder.add_edge("tools", "assistant")

    checkpointer = InMemorySaver()   # 단기: 스레드별 상태
    store = InMemoryStore()          # 장기: user_id별 선호/이력
    graph = graph_builder.compile(checkpointer=checkpointer, store=store)

    seed_long_term_memory(store, "park-manager")  # 장기 기억 적재 (1회)

    def chat(message: str, user_id: str = "park-manager", thread_id: str = "default") -> str:
        # 단기 버전 chat()에 user_id(장기 메모리 식별) 전달을 더해 확장한 형태다.
        result = graph.invoke(
            {"messages": [HumanMessage(content=message)], "long_term_context": ""},
            config={"configurable": {"thread_id": thread_id}},  # 단기: thread_id
            context=Context(user_id=user_id),                    # 장기: user_id
        )
        return result["messages"][-1].content

    print("[테스트 1] 이전 장 규정 질의 재사용")
    response = chat(
        "박민수가 연차 3일 쓰고 싶대. 남은 연차 확인하고 연차 신청 규정도 알려줘.",
        thread_id="mem-bridge",
    )
    print(f"비서: {response}\n")

    print("[테스트 2] 새 스레드 + 같은 user_id → 장기 기억(Store) 복원")
    # 이전 대화 기록이 없는 새 thread_id지만, 같은 user_id라 Store에서 선호/이력을 불러온다.
    response = chat("어제 그 출장 규정 건, 승인이 필요한 항목만 정리해 줘", thread_id="mem-new-thread")
    print(f"비서: {response}\n")

    print("[테스트 3] 멀티턴 대화 (thread checkpoint)")
    response = chat("박민수 연차 며칠 남았어?", thread_id="mem-leave")
    print(f"비서: {response}")
    response = chat("그럼 3일 쓸 수 있어?", thread_id="mem-leave")
    print(f"비서: {response}\n")

    print("[테스트 4] 대화 요약 압축")
    long_conversation = [
        {"role": "user", "content": "출장 규정 알려줘"},
        {"role": "assistant", "content": "출장 규정은..."},
        {"role": "user", "content": "숙박비 상한은?"},
        {"role": "assistant", "content": "국내 15만원/박입니다"},
        {"role": "user", "content": "해외 출장은?"},
        {"role": "assistant", "content": "본부장 승인 필요합니다"},
        {"role": "user", "content": "교통비는 실비야?"},
        {"role": "assistant", "content": "네, 실비 정산 원칙입니다"},
        {"role": "user", "content": "보고서는 언제까지?"},
        {"role": "assistant", "content": "복귀 후 3일 이내입니다"},
    ]
    result = compact_memory(long_conversation)
    print(f"  원본: {len(long_conversation)}건")
    print(f"  요약: {format_summary(result['summary'])}")
    print(f"  최근 메시지: {len(result['recent_messages'])}건 유지")
    if result["summary"] is not None:
        print(f"  pending: {result['summary']['pending']}\n")
    else:
        print()

    print("[테스트 5] 기억 레코드 생성 → Store 적재 → 조회 (round-trip)")
    record = build_memory_record(
        content="박 과장은 부산 출장 시 KTX를 선호한다",
        memory_type="semantic",
        scope="user",
        evidence_count=3,
        confidence=0.9,
        ttl_days=90,
    )
    store.put(("users", "park-manager", "preferences"), "transport", asdict(record))
    got = store.get(("users", "park-manager", "preferences"), "transport")
    print(f"  내용: {got.value['content']}")
    print(f"  신뢰도: {got.value['confidence']}")
    print(f"  만료: {got.value['expires_at']}")


# ============================================================
# 6.2 — 멀티에이전트
# ============================================================

class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_request: str
    tasks: dict
    results: dict
    final_answer: str


def split_tasks(user_request: str) -> dict:
    tasks = {}
    if any(keyword in user_request for keyword in ["일정", "회의실", "참석자", "캘린더", "회의"]):
        tasks["calendar"] = {"goal": "일정 후보 및 회의실 추천"}
    if any(keyword in user_request for keyword in ["출장", "규정", "예산", "승인", "연차", "정책"]):
        tasks["policy"] = {"goal": "규정/예산 적합성 검토"}
    if any(keyword in user_request for keyword in ["메일", "초안", "공지", "알림"]):
        tasks["communication"] = {"goal": "안내 메시지 작성"}
    if not tasks:
        tasks["general"] = {"goal": "일반 질의 응답"}
    return tasks


def calendar_specialist(task: dict) -> dict:
    return {
        "candidate_slots": ["화 14:00", "수 10:00"],
        "recommended_rooms": ["회의실 A", "대회의실"],
        "notes": "10인 이상 회의실 기준 충족",
    }


def policy_specialist(task: dict) -> dict:
    return {
        "policy_risk": False,
        "notes": "현재 예산 기준과 출장 규정 충돌 없음",
        "relevant_policy": COMPANY_POLICIES["출장"],
    }


def communication_specialist(task: dict, prior_results: dict | None = None) -> dict:
    prior_results = prior_results or {}
    slot = "화 14:00"
    room = "회의실 A"
    if "calendar" in prior_results:
        slot = prior_results["calendar"]["candidate_slots"][0]
        room = prior_results["calendar"]["recommended_rooms"][0]

    return {
        "draft": (
            "안녕하세요, 다음 주 워크숍 관련 안내드립니다.\n"
            f"- 일정: {slot}\n"
            f"- 장소: {room}\n"
            "- 세부 의제는 추후 공유드리겠습니다."
        ),
        "channel": "#team-general",
    }


def general_specialist(task: dict) -> dict:
    return {"answer": "일반 질의에 대한 응답입니다."}


SPECIALISTS = {
    "calendar": calendar_specialist,
    "policy": policy_specialist,
    "communication": communication_specialist,
    "general": general_specialist,
}


def section_6_2_multi_agent():
    def supervisor_node(state: MultiAgentState) -> dict:
        user_request = state["messages"][-1].content
        tasks = split_tasks(user_request)
        return {
            "user_request": user_request,
            "tasks": tasks,
            "messages": [AIMessage(content=f"[Supervisor] 작업 분할 완료: {list(tasks.keys())}")],
        }

    def execute_specialists_node(state: MultiAgentState) -> dict:
        tasks = state.get("tasks", {})
        results = {}
        for task_name, task_info in tasks.items():
            specialist_fn = SPECIALISTS.get(task_name)
            if specialist_fn is None:
                continue
            if task_name == "communication":
                results[task_name] = specialist_fn(task_info, prior_results=results)
            else:
                results[task_name] = specialist_fn(task_info)
        return {
            "results": results,
            "messages": [AIMessage(content=f"[Specialists] 실행 완료: {list(results.keys())}")],
        }

    def synthesize_node(state: MultiAgentState) -> dict:
        user_request = state.get("user_request", "")
        results = state.get("results", {})

        lines = [f"요청: {user_request}", "", "종합 결과:"]

        if "calendar" in results:
            lines.append(f"- 일정 후보: {', '.join(results['calendar']['candidate_slots'])}")
            lines.append(f"- 추천 회의실: {', '.join(results['calendar']['recommended_rooms'])}")
            lines.append(f"- 캘린더 메모: {results['calendar']['notes']}")

        if "policy" in results:
            lines.append(f"- 정책 리스크: {'있음' if results['policy']['policy_risk'] else '없음'}")
            lines.append(f"- 정책 메모: {results['policy']['notes']}")

        if "communication" in results:
            lines.append(f"- 발송 채널: {results['communication']['channel']}")
            lines.append("- 안내 초안:")
            lines.extend([f"  {line}" for line in results["communication"]["draft"].splitlines()])

        if "general" in results:
            lines.append(f"- 일반 응답: {results['general']['answer']}")

        final_answer = "\n".join(lines)
        return {
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
        }

    graph_builder = StateGraph(MultiAgentState)
    graph_builder.add_node("supervisor", supervisor_node)
    graph_builder.add_node("specialists", execute_specialists_node)
    graph_builder.add_node("synthesize", synthesize_node)

    graph_builder.add_edge(START, "supervisor")
    graph_builder.add_edge("supervisor", "specialists")
    graph_builder.add_edge("specialists", "synthesize")
    graph_builder.add_edge("synthesize", END)

    graph = graph_builder.compile()

    print("=" * 60)
    print("[6.2] 멀티에이전트 — Supervisor + Specialists")
    print("=" * 60)

    print("\n[테스트 1] 복합 요청")
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="다음 주 워크숍 일정 잡아줘. 출장 규정도 확인하고, 팀원들에게 안내 메일 초안도 만들어줘.")],
            "user_request": "",
            "tasks": {},
            "results": {},
            "final_answer": "",
        }
    )
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print(f"  {msg.content}")
    print()

    print("[테스트 2] 단일 요청")
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="출장 규정 위반 여부 확인해줘")],
            "user_request": "",
            "tasks": {},
            "results": {},
            "final_answer": "",
        }
    )
    print(f"  분할된 작업: {list(result['tasks'].keys())}")
    print(f"  최종 응답:\n{result['final_answer']}")
    print()

    print("[테스트 3] 서브그래프 — 캘린더 전문가")

    class CalendarState(TypedDict, total=False):
        request: str
        attendees: list
        slots: list
        rooms: list
        result: dict

    def fetch_attendees(state: CalendarState):
        state["attendees"] = ["김철수", "이영희", "박민수"]
        return state

    def find_slots(state: CalendarState):
        state["slots"] = ["화 14:00", "수 10:00"]
        return state

    def recommend_rooms(state: CalendarState):
        state["rooms"] = ["회의실 A", "대회의실"]
        return state

    def finalize(state: CalendarState):
        state["result"] = {
            "attendees": state["attendees"],
            "slots": state["slots"],
            "rooms": state["rooms"],
        }
        return state

    cal_builder = StateGraph(CalendarState)
    cal_builder.add_node("fetch_attendees", fetch_attendees)
    cal_builder.add_node("find_slots", find_slots)
    cal_builder.add_node("recommend_rooms", recommend_rooms)
    cal_builder.add_node("finalize", finalize)
    cal_builder.add_edge(START, "fetch_attendees")
    cal_builder.add_edge("fetch_attendees", "find_slots")
    cal_builder.add_edge("find_slots", "recommend_rooms")
    cal_builder.add_edge("recommend_rooms", "finalize")
    cal_builder.add_edge("finalize", END)

    cal_graph = cal_builder.compile()
    cal_result = cal_graph.invoke({"request": "다음 주 회의 잡아줘"})
    print(f"  참석자: {cal_result['attendees']}")
    print(f"  후보 시간: {cal_result['slots']}")
    print(f"  추천 회의실: {cal_result['rooms']}")


# ============================================================
# 6.3 — 워크플로 자동화
# ============================================================

def section_6_3_workflow():
    print("=" * 60)
    print("[6.3] 워크플로 자동화 — handoff 패턴")
    print("=" * 60)

    print("\n[시나리오 1] 회의 요약 → 워크플로 handoff")

    def handoff_to_workflow(
        workflow_type: str,
        channel: str,
        title: str,
        summary: list[str],
        requester: str,
    ) -> dict:
        # correlation_id: 매 요청 고유 (추적용, 난수)
        correlation_id = f"{workflow_type}-{uuid.uuid4().hex[:10]}"
        # idempotency_key: 같은 업무면 동일 (중복 실행 방지, 결정론적)
        idempotency_key = f"{workflow_type}:{channel}:{title}"
        payload = {
            "workflow_type": workflow_type,
            "correlation_id": correlation_id,
            "idempotency_key": idempotency_key,
            "channel": channel,
            "title": title,
            "summary": summary,
            "requested_by": requester,
        }
        print(f"    → 워크플로 전송: {payload['workflow_type']}")
        print(f"    → correlation_id: {payload['correlation_id']} (추적용, 매번 고유)")
        print(f"    → idempotency_key: {payload['idempotency_key']} (중복 방지, 같은 업무면 동일)")
        print(f"    → channel: {payload['channel']}")
        return {"status": "accepted", "correlation_id": correlation_id,
                "idempotency_key": idempotency_key}

    result = handoff_to_workflow(
        workflow_type="meeting_summary_notify",
        channel="#dev-team",
        title="주간 스프린트 회의 요약",
        summary=["백엔드 API 마이그레이션 완료", "프론트 배포 금요일 예정", "QA 리소스 추가 논의 필요"],
        requester="kim-lead",
    )
    print(f"    → 결과: {result}\n")

    print("[시나리오 2] 민감 작업 승인 워크플로")

    def handoff_approval(
        action_type: str,
        requester: str,
        approver: str,
        details: dict,
    ) -> dict:
        correlation_id = f"approval-{uuid.uuid4().hex[:10]}"
        # 같은 승인 건이면 동일 키 → 재시도해도 승인 메일 두 번 발송 안 됨
        idempotency_key = f"approval:{action_type}:{requester}:{details.get('description', '')}"
        payload = {
            "workflow_type": "approval_required",
            "correlation_id": correlation_id,
            "idempotency_key": idempotency_key,
            "action_type": action_type,
            "requester": requester,
            "approver": approver,
            "details": details,
            "timeout_hours": 24,
        }
        print(f"    → 승인 요청: {payload['action_type']}")
        print(f"    → 요청자: {payload['requester']} → 승인자: {payload['approver']}")
        print(f"    → idempotency_key: {payload['idempotency_key']}")
        print(f"    → 타임아웃: {payload['timeout_hours']}시간")
        return {"status": "pending_approval", "correlation_id": correlation_id,
                "idempotency_key": idempotency_key}

    result = handoff_approval(
        action_type="expense_report",
        requester="park-manager",
        approver="kim-director",
        details={"amount": 500000, "category": "출장비", "description": "부산 출장 경비"},
    )
    print(f"    → 결과: {result}\n")

    print("[시나리오 3] 스케줄 기반 리마인더")

    def schedule_reminder(
        target_user: str,
        message: str,
        schedule_at: str,
        channel: str = "dm",
    ) -> dict:
        correlation_id = f"reminder-{uuid.uuid4().hex[:10]}"
        print(f"    → 리마인더 등록: '{message}'")
        print(f"    → 대상: {target_user}, 예정: {schedule_at}, 채널: {channel}")
        return {"status": "scheduled", "correlation_id": correlation_id}

    result = schedule_reminder(
        target_user="park-manager",
        message="내일 부산 출장 출발입니다. 준비물을 확인하세요.",
        schedule_at="2026-03-17T08:00:00",
    )
    print(f"    → 결과: {result}")


# ============================================================
# 6.4 — 상용 서빙
# ============================================================

@dataclass
class ChatRequest:
    user_id: str
    tenant_id: str
    message: str
    thread_id: str | None = None
    stream: bool = True


@dataclass
class ChatResponse:
    thread_id: str
    run_id: str
    status: str
    answer: str | None = None


@dataclass
class PersistenceConfig:
    """영속 계층 설계 (PostgreSQL + Redis 조합)"""

    postgres_dsn: str = "postgresql://user:pass@localhost:5432/assistant"
    redis_url: str = "redis://localhost:6379/0"
    postgres_roles: list = field(default_factory=lambda: [
        "durable checkpoint (thread state)",
        "run status / audit log",
        "장기 기억 (vector store 또는 별도 테이블)",
    ])
    redis_roles: list = field(default_factory=lambda: [
        "최근 요약 캐시 (hot context)",
        "idempotency key (중복 요청 방지)",
        "rate limit counter",
        "task queue (run 실행 큐)",
    ])


@dataclass
class AuthContext:
    user_id: str
    tenant_id: str
    role: str
    scopes: set[str]


def handle_chat_request(req: ChatRequest) -> ChatResponse:
    thread_id = req.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    return ChatResponse(
        thread_id=thread_id,
        run_id=run_id,
        status="accepted",
        answer="출장 규정 요약입니다." if not req.stream else None,
    )


def can_use_tool(auth: AuthContext, tool_name: str) -> bool:
    policy = {
        "employee": {"policy_search", "leave_balance_read"},
        "manager": {"policy_search", "leave_balance_read", "meeting_room_booking"},
        "hr_admin": {"policy_search", "leave_balance_read", "leave_balance_admin"},
    }
    return tool_name in policy.get(auth.role, set())


def assert_thread_access(auth: AuthContext, thread_owner_user_id: str, thread_tenant_id: str):
    if auth.user_id != thread_owner_user_id or auth.tenant_id != thread_tenant_id:
        raise PermissionError("thread access denied")


def section_6_4_serving():
    print("=" * 60)
    print("[6.4] 상용 서빙 — API 설계 + 체크포인터")
    print("=" * 60)

    print("\n[데모 1] API 요청 구조")
    req = ChatRequest(user_id="park-manager", tenant_id="techstart", message="출장 규정 알려줘")
    resp = handle_chat_request(req)
    print(f"  thread_id: {resp.thread_id}")
    print(f"  run_id: {resp.run_id}")
    print(f"  status: {resp.status}")

    print("\n[데모 2] 체크포인터 영속화 구조")
    config = PersistenceConfig()
    print(f"  PostgreSQL: {config.postgres_dsn}")
    for role in config.postgres_roles:
        print(f"    - {role}")
    print(f"  Redis: {config.redis_url}")
    for role in config.redis_roles:
        print(f"    - {role}")

    print("\n[데모 3] LangGraph Platform 배포 구조")
    langgraph_json = {
        "dependencies": ["."],
        "graphs": {"assistant": "./src/assistant/agent.py:graph"},
        "env": ".env",
    }
    print("  langgraph.json:")
    print(f"  {json.dumps(langgraph_json, indent=4)}")
    print()
    print("  로컬 테스트:  langgraph dev")
    print("  Docker 빌드: langgraph build -t company-assistant-dev .")
    print("  배포:        docker run -p 8123:8000 company-assistant-dev")

    print("\n[데모 4] 운영 관측 포인트")
    observation_matrix = [
        ("비용", "run당 토큰, 모델별 비용"),
        ("지연", "첫 토큰 시간, 전체 완료 시간, tool latency"),
        ("정확도", "tool success, user correction, fallback 비율"),
        ("안정성", "timeout, retry, interrupted run, duplicate run"),
        ("품질", "feedback score, 재질문 비율, human override"),
    ]
    for axis, what in observation_matrix:
        print(f"  [{axis}] {what}")

    print("\n[데모 5] 보안 / 멀티테넌시")
    employee = AuthContext("EMP001", "techstart", "employee", {"policy_search", "leave_balance_read"})
    manager = AuthContext("MGR001", "techstart", "manager", {"policy_search", "leave_balance_read", "meeting_room_booking"})
    print(f"  employee → meeting_room_booking: {can_use_tool(employee, 'meeting_room_booking')}")
    print(f"  manager  → meeting_room_booking: {can_use_tool(manager, 'meeting_room_booking')}")
    try:
        assert_thread_access(employee, thread_owner_user_id="MGR001", thread_tenant_id="techstart")
    except PermissionError as e:
        print(f"  thread access check: {e}")

    print("\n[데모 6] trace metadata 예시")
    trace_metadata = {
        "thread_id": resp.thread_id,
        "run_id": resp.run_id,
        "user_id": req.user_id,
        "tenant_id": req.tenant_id,
        "assistant_version": "assistant-v1.0.0",
        "prompt_version": "prompt-1",
        "model_version": model,
    }
    print(json.dumps(trace_metadata, ensure_ascii=False, indent=2))


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "6.1-memory": section_6_1_memory,
        "6.2-multi": section_6_2_multi_agent,
        "6.3-workflow": section_6_3_workflow,
        "6.4-serving": section_6_4_serving,
    }

    if len(sys.argv) > 1:
        section = sys.argv[1]
        if section in sections:
            sections[section]()
        elif section == "all":
            for name, func in sections.items():
                print(f"\n{'#' * 60}")
                print(f"# {name}")
                print(f"{'#' * 60}\n")
                try:
                    func()
                except Exception as e:
                    print(f"  [에러] {e}")
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
    else:
        print("사용법: python ch06_memory.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch06_memory.py all")
