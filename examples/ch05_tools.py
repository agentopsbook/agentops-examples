"""
제5장. Tool Calling과 사내 비서 실행
============================================================
이 파일은 책 5장의 모든 샘플 코드를 실행 가능한 형태로 통합한 것입니다.

실행 전 필수:
  uv sync
  examples/.env 파일에 OPENAI_API_KEY 설정

사용법:
  python ch05_tools.py <섹션명>
  python ch05_tools.py all
"""

import sys
import logging
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1")
from enum import Enum
from typing import Annotated, Callable, Optional
from dataclasses import dataclass, field

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool, InjectedToolArg
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent

load_dotenv()

import os
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception
model = os.getenv("MODEL_NAME", "gpt-4o-mini")

logger = logging.getLogger("agent.tools")


# ============================================================
# 공통 Mock 데이터 (ch03에서 이어받음)
# ============================================================
# 본문 5.1은 ch03~4의 도구를 그대로 이어받아 ReAct 루프 심화를 다룬다.
# 따라서 데이터도 ch03 원본을 복붙해 누적 구조를 유지한다.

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


# ============================================================
# 5.1 — ReAct 패턴 심화
# ============================================================

class BasicState(TypedDict):
    messages: Annotated[list, add_messages]


# ch03 도구를 그대로 이어받되, 데이터 소스만 위의 상수로 연결
@tool
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]
    return f"'{keyword}'에 해당하는 규정을 찾을 수 없습니다."


@tool
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name in LEAVE_BALANCE:
        info = LEAVE_BALANCE[employee_name]
        return f"{employee_name}님의 연차 현황: 총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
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
    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for m in meetings:
        lines.append(f"  - {m['시간']} | {m['제목']} | {m['장소']}")
    return "\n".join(lines)


def section_5_1_react_trace():
    """ReAct 루프 추적 실습"""
    tools = [check_leave_balance, search_company_policy, get_meeting_schedule]
    llm = ChatOpenAI(model=model, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: BasicState) -> dict:
        system_message = {"role": "system", "content": "당신은 사내 비서 AI입니다. 도구를 사용하여 답변하세요."}
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    graph_builder = StateGraph(BasicState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")
    graph = graph_builder.compile()

    def trace_react_loop(query: str):
        print("=" * 70)
        print(f"[사용자] {query}")
        print("=" * 70)
        loop_count = 0
        for event in graph.stream({"messages": [HumanMessage(content=query)]}, stream_mode="updates"):
            for node_name, node_output in event.items():
                for msg in node_output.get("messages", []):
                    if isinstance(msg, AIMessage):
                        if msg.tool_calls:
                            loop_count += 1
                            print(f"\n  [추론→행동 #{loop_count}]")
                            for tc in msg.tool_calls:
                                print(f"    → {tc['name']}({tc['args']})")
                        else:
                            print(f"\n  [최종 답변] {msg.content}")
                    elif isinstance(msg, ToolMessage):
                        print(f"  [관찰] {msg.name} → {msg.content[:80]}")
        print(f"\nReAct 루프 총 {loop_count}회")

    # 테스트 1: 단일 도구
    trace_react_loop("박민수 연차 며칠 남았어?")
    print("\n")

    # 테스트 2: 병렬 도구 (3개 동시)
    trace_react_loop("박민수 연차 잔여일, 오늘 회의, 연차 규정 다 알려줘.")
    print("\n")

    # 테스트 3: 복합 질의
    trace_react_loop("김철수가 연차 3일 쓰고 싶대. 남은 연차 확인하고 규정도 알려줘.")


# ============================================================
# 5.1.4 — 회의실 예약: 병렬 조회 + 게이트 뒤 순차 쓰기
# ============================================================
# 본문 5.1.4의 "다음 주 화요일 디자인팀 회의 잡아줘" 시나리오 구현.
# 한 문장이 여러 도구로 분해되는 작업 그래프:
#   1. 참석자 일정 확인 (여러 명) ┐ 병렬 (참석자끼리 의존성 없음, 읽기)
#   2. 회의실 빈자리 확인          ┘
#         ↓ 모두 비어 있음을 확인한 뒤에만
#   3. 회의실 예약 (book_meeting_room)  순차 (읽기 결과에 의존하는 쓰기)
# 핵심: 읽기는 병렬로 빠르게, 쓰기(예약) 앞에는 게이트를 둔다.
#
# 도구는 ch03/ch04 정본을 그대로 재사용한다 (cross-import 금지, 복붙):
#   - get_meeting_schedule  : 5.1에서 이미 정의 (참석자 일정 조회, 읽기)
#   - book_meeting_room      : ch04 4.2와 동일 (회의실 예약, 쓰기)

# ch04 4.2와 동일 — 회의실 자원/예약 현황
MEETING_ROOMS = {
    "회의실 A": {"수용인원": 6, "장비": ["화이트보드", "모니터"]},
    "회의실 B": {"수용인원": 4, "장비": ["화이트보드"]},
    "회의실 C": {"수용인원": 8, "장비": ["화이트보드", "모니터", "화상카메라"]},
    "대회의실": {"수용인원": 20, "장비": ["빔프로젝터", "마이크", "화상카메라"]},
}

ROOM_RESERVATIONS: dict[str, list[dict]] = {
    "회의실 A": [{"시간": "10:00-11:00", "예약자": "김철수", "제목": "주간 스프린트 회의"}],
}


@tool
def book_meeting_room(room_name: str, time_slot: str, organizer: str, title: str) -> str:
    """회의실을 예약합니다. (쓰기 — 사이드 이펙트 발생)

    참석자 일정과 회의실 빈자리를 확인한 뒤에만 호출해야 합니다.
    time_slot은 "14:00-15:00" 형식으로 입력합니다.
    예: book_meeting_room("회의실 A", "14:00-15:00", "박민수", "주간 회의")
    """
    if room_name not in MEETING_ROOMS:
        return f"'{room_name}'은 존재하지 않는 회의실입니다."
    for r in ROOM_RESERVATIONS.get(room_name, []):
        if r["시간"] == time_slot:
            return f"'{room_name}'의 {time_slot}은 이미 '{r['예약자']}'님이 예약했습니다."
    ROOM_RESERVATIONS.setdefault(room_name, []).append({
        "시간": time_slot, "예약자": organizer, "제목": title
    })
    info = MEETING_ROOMS[room_name]
    return (f"예약 완료! {room_name} ({time_slot}) / 예약자: {organizer} / 회의: {title}\n"
            f"  수용 인원: {info['수용인원']}명 / 장비: {', '.join(info['장비'])}")


def _is_free_at(employee_name: str, time_slot: str) -> bool:
    """참석자가 해당 시간대에 회의가 없는지(=참석 가능한지) 판정."""
    schedule = get_meeting_schedule.invoke({"employee_name": employee_name})
    return time_slot not in schedule


def _room_is_free(room_name: str, time_slot: str) -> bool:
    """회의실이 해당 시간대에 비어 있는지 판정."""
    for r in ROOM_RESERVATIONS.get(room_name, []):
        if r["시간"] == time_slot:
            return False
    return True


# 멱등성: 처리된 요청 키와 그 결과를 기억한다 (실무에선 Redis/DB).
_PROCESSED_BOOKINGS: dict[str, str] = {}


@tool
def book_meeting_room_idempotent(
    room_name: str, time_slot: str, organizer: str, title: str,
    idempotency_key: str,
) -> str:
    """회의실을 예약합니다. (쓰기 — 멱등성 보장)

    참석자 일정과 회의실 빈자리를 확인한 뒤에만 호출해야 합니다.
    idempotency_key가 같은 요청은 재시도해도 한 번만 적용됩니다.
    예: book_meeting_room_idempotent("회의실 A", "14:00-15:00", "박민수", "주간 회의", "book-회의실A-1400")
    게이트가 막는 것은 '이미 찬 방', 멱등성 키가 막는 것은 '같은 예약의 중복 실행' — 서로 다른 사고.
    """
    # 이미 처리한 키면 1차 결과를 그대로 반환 (중복 실행 안 함)
    if idempotency_key in _PROCESSED_BOOKINGS:
        return f"[멱등 반환] 이미 처리된 요청({idempotency_key}). " + _PROCESSED_BOOKINGS[idempotency_key]
    result = book_meeting_room.invoke({
        "room_name": room_name, "time_slot": time_slot,
        "organizer": organizer, "title": title,
    })
    _PROCESSED_BOOKINGS[idempotency_key] = result
    return result


def section_5_1_meeting():
    """회의실 예약 다중 호출: 읽기 병렬 → 게이트 → 쓰기 순차."""
    print("=" * 70)
    print("[5.1.4] 회의실 예약 — 병렬 조회 + 게이트 뒤 순차 쓰기")
    print("=" * 70)

    attendees = ["이영희", "박민수"]
    room = "회의실 B"
    time_slot = "15:00-16:00"
    title = "디자인팀 회의"

    # 1단계: 참석자 일정을 각각 조회 (참석자끼리 의존성 없으니 병렬 가능)
    #   2단계: 회의실 빈자리 확인 — 1과도 의존성 없어 함께 병렬로 묶을 수 있다
    print(f"\n[1·2] 읽기 병렬 조회 ({time_slot})")
    busy = [name for name in attendees if not _is_free_at(name, time_slot)]
    room_free = _room_is_free(room, time_slot)
    for name in attendees:
        free = name not in busy
        print(f"  참석자 {name}: {'가능' if free else '회의 있음'}")
    print(f"  회의실 {room}: {'비어 있음' if room_free else '이미 예약됨'}")

    # 게이트: 전원 가능 + 회의실 빈자리일 때만 쓰기 도구 실행
    ok_attendees = len(busy) == 0
    print(f"\n[게이트] 전원가능={ok_attendees}, 회의실빈자리={room_free}")

    if ok_attendees and room_free:
        # 3단계: 쓰기 도구는 게이트 통과 후에만 순차 실행
        result = book_meeting_room.invoke({
            "room_name": room, "time_slot": time_slot,
            "organizer": "이영희", "title": title,
        })
        print(f"\n[3] 쓰기 실행\n  {result}")
    else:
        print("\n[3] 쓰기 차단 — 조회 결과가 '가능'이 아니므로 예약하지 않음")

    # 반례: 이미 예약된 시간대 → 게이트에서 쓰기 차단
    print("\n" + "-" * 70)
    print("[반례] 회의실 A 10:00-11:00 (이미 예약됨) → 게이트에서 쓰기 차단")
    busy_room = "회의실 A"
    busy_slot = "10:00-11:00"
    if not _room_is_free(busy_room, busy_slot):
        print(f"  회의실 {busy_room} {busy_slot}: 이미 예약됨")
        print("  → 예약 미실행. 읽기 단계에서 걸렀으므로 이중 예약이 발생하지 않는다.")

    # 멱등성: 게이트를 통과한 뒤에도 중복 요청/재시도가 들어올 수 있다.
    # 같은 idempotency_key면 두 번째 호출은 1차 결과만 반환하고 다시 예약하지 않는다.
    print("\n" + "-" * 70)
    print("[멱등성] 게이트 통과 후 같은 요청이 두 번 들어오는 경우")
    dup_room, dup_slot = "회의실 C", "16:00-17:00"
    # 요청 단위로 고유 키 생성 (조직+회의실+시간대 → 같은 의도면 같은 키)
    key = f"book-{dup_room}-{dup_slot}-{title}"
    print(f"  idempotency_key: {key}")

    before = len(ROOM_RESERVATIONS.get(dup_room, []))
    r1 = book_meeting_room_idempotent.invoke({
        "room_name": dup_room, "time_slot": dup_slot,
        "organizer": "이영희", "title": title, "idempotency_key": key,
    })
    print(f"\n  1차 호출: {r1.splitlines()[0]}")
    # 사용자가 답답해서 같은 요청을 한 번 더 보냄 (또는 타임아웃 재시도)
    r2 = book_meeting_room_idempotent.invoke({
        "room_name": dup_room, "time_slot": dup_slot,
        "organizer": "이영희", "title": title, "idempotency_key": key,
    })
    print(f"  2차 호출: {r2.splitlines()[0]}")
    after = len(ROOM_RESERVATIONS.get(dup_room, []))
    print(f"\n  {dup_room} 예약 건수: {before} → {after} (2회 호출했지만 +1만)")
    print("  → 게이트는 '이미 찬 방'을, 멱등성 키는 '같은 예약의 중복 실행'을 막는다.")


# ============================================================
# 5.2 — Tool Calling + API 연동 (Mock)
# ============================================================

HR_API_BASE = "http://localhost:8000"


@tool
def check_leave_balance_http(employee_id: str) -> str:
    """직원의 연차 잔여일을 조회합니다 (HTTP API 호출).

    사내 HR 시스템 REST API로 잔여 연차를 조회할 때 사용합니다.
    employee_id에는 사번을 입력합니다.
    예: 'EMP001'
    """
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(f"{HR_API_BASE}/employees/{employee_id}/leave-balance")
            response.raise_for_status()
            data = response.json()
            return f"{data['employee_name']}님의 연차 현황: 총 {data['total']}일 중 {data['used']}일 사용, 잔여 {data['remaining']}일"
    except httpx.HTTPStatusError as e:
        return f"조회 실패: {e.response.json().get('detail', '알 수 없는 오류')}"
    except httpx.ConnectError:
        return "HR 시스템에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."


def section_5_2_http_tools():
    """HTTP API 호출 도구 데모 (HR 서버가 localhost:8000에 실행 중이어야 함)"""
    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(model=llm, tools=[check_leave_balance_http], system_prompt="당신은 사내 비서입니다.")
    result = agent.invoke({"messages": [{"role": "user", "content": "EMP001 연차 잔여일 확인해줘"}]})
    print(result["messages"][-1].content)


# ============================================================
# 5.3 — 사이드이펙트 관리
# ============================================================

class ToolEffect(str, Enum):
    READ = "read"
    WRITE = "write"
    IRREVERSIBLE = "irreversible"


class FailureType(str, Enum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    PARTIAL = "partial"


@dataclass
class ToolMetadata:
    effect: ToolEffect
    retryable: bool = True
    max_retries: int = 3
    compensate_fn: Optional[Callable] = None


@dataclass
class ToolExecutionError(Exception):
    failure_type: FailureType
    tool_name: str
    message: str
    status_code: int | None = None

    def __str__(self):
        return f"[{self.failure_type.value}] {self.tool_name}: {self.message}"


_tool_registry: dict[str, ToolMetadata] = {}


def register_tool(effect: ToolEffect, retryable: bool = True, max_retries: int = 3, compensate_fn=None):
    def decorator(func):
        _tool_registry[func.__name__] = ToolMetadata(
            effect=effect, retryable=retryable, max_retries=max_retries, compensate_fn=compensate_fn
        )
        return func
    return decorator


TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
PERMANENT_STATUS_CODES = {400, 401, 403, 404, 405, 422}


def classify_http_error(response, tool_name):
    """HTTP 상태 코드로 실패 유형(일시적/영구적)을 분류한다."""
    code = response.status_code
    if code in TRANSIENT_STATUS_CODES:
        return ToolExecutionError(
            failure_type=FailureType.TRANSIENT, tool_name=tool_name,
            message=f"HTTP {code}", status_code=code)
    if code in PERMANENT_STATUS_CODES:
        return ToolExecutionError(
            failure_type=FailureType.PERMANENT, tool_name=tool_name,
            message=f"HTTP {code}", status_code=code)
    return ToolExecutionError(  # 기본값: 일시적
        failure_type=FailureType.TRANSIENT, tool_name=tool_name,
        message=f"HTTP {code}", status_code=code)


def is_retryable(exception):
    if isinstance(exception, ToolExecutionError):
        return exception.failure_type == FailureType.TRANSIENT
    if isinstance(exception, httpx.TimeoutException):
        return True
    return False


def with_retry(max_attempts=3, max_wait=30):
    return retry(
        retry=retry_if_exception(is_retryable),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=1, max=max_wait),
        reraise=True,
    )


# ── 사가 패턴 구현 ──

@dataclass
class SagaStep:
    name: str
    action: Callable
    compensate: Callable
    action_kwargs: dict = field(default_factory=dict)
    compensate_kwargs: dict = field(default_factory=dict)


@dataclass
class SagaResult:
    success: bool
    completed_steps: list[str] = field(default_factory=list)
    failed_step: str | None = None
    error: Exception | None = None
    results: dict = field(default_factory=dict)
    compensated_steps: list[str] = field(default_factory=list)


class SagaExecutor:
    def __init__(self, saga_name: str):
        self.saga_name = saga_name
        self.steps: list[SagaStep] = []

    def add_step(self, step: SagaStep) -> "SagaExecutor":
        self.steps.append(step)
        return self

    def execute(self) -> SagaResult:
        completed = []
        results = {}
        for step in self.steps:
            try:
                print(f"  [{self.saga_name}] 실행: {step.name}")
                result = step.action(**step.action_kwargs)
                results[step.name] = result
                completed.append(step.name)
                step.compensate_kwargs["result"] = result
            except Exception as e:
                print(f"  [{self.saga_name}] 실패: {step.name} - {e}")
                compensated = self._compensate(completed)
                return SagaResult(
                    success=False, completed_steps=completed, failed_step=step.name,
                    error=e, results=results, compensated_steps=compensated,
                )
        return SagaResult(success=True, completed_steps=completed, results=results)

    def _compensate(self, completed_steps):
        compensated = []
        for step_name in reversed(completed_steps):
            step = next(s for s in self.steps if s.name == step_name)
            try:
                print(f"  [{self.saga_name}] 보상: {step.name}")
                step.compensate(**step.compensate_kwargs)
                compensated.append(step.name)
            except Exception:
                print(f"  [{self.saga_name}] 보상 실패: {step.name} — 수동 복구 필요!")
        return compensated


def section_5_3_saga():
    """사가 패턴 데모 — 연차 신청 3단계 (2단계에서 실패)"""

    def request_leave(**kwargs):
        print(f"    → 연차 신청 API 호출: {kwargs}")
        return {"leave_id": "LV-2026-001"}

    def create_calendar(**kwargs):
        print(f"    → 캘린더 등록 시도...")
        raise ToolExecutionError(
            failure_type=FailureType.TRANSIENT,
            tool_name="create_calendar",
            message="503 Service Unavailable",
            status_code=503,
        )

    def notify_manager(**kwargs):
        return {"notification_id": "NTF-001"}

    def cancel_leave(result=None, **kwargs):
        print(f"    → 연차 취소: {result}")

    def noop(**kwargs):
        pass

    print("=" * 60)
    print("사가 패턴 데모: 연차 신청 (2단계에서 실패)")
    print("=" * 60)

    saga = SagaExecutor("연차신청")
    saga.add_step(SagaStep(name="연차_신청", action=request_leave, compensate=cancel_leave, action_kwargs={"employee_id": "EMP001", "date": "2026-03-20"}))
    saga.add_step(SagaStep(name="캘린더_등록", action=create_calendar, compensate=noop, action_kwargs={"employee_id": "EMP001", "date": "2026-03-20"}))
    saga.add_step(SagaStep(name="팀장_알림", action=notify_manager, compensate=noop, action_kwargs={"employee_id": "EMP001"}))

    result = saga.execute()
    print(f"\n결과: success={result.success}")
    print(f"  완료: {result.completed_steps}")
    print(f"  실패: {result.failed_step}")
    print(f"  보상: {result.compensated_steps}")


# ============================================================
# 5.4 — 동적 도구 선택, 인자 검증, 권한 관리
# ============================================================

# ── 도구 정의 ──

@tool
def search_company_policy_54(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무'
    """
    return f"'{keyword}' 규정 검색 결과"

@tool
def check_leave_balance_54(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    balances = {"김철수": 8, "이영희": 5, "박민수": 12}
    return f"{employee_name}: 잔여 {balances.get(employee_name, '?')}일"

@tool
def approve_leave_request_54(employee_name: str, date: str) -> str:
    """연차 신청을 승인합니다. (쓰기 — 팀장 이상만 사용 가능)

    직원이 신청한 연차를 결재할 때 사용합니다.
    employee_name에는 직원 이름, date에는 연차 날짜(YYYY-MM-DD)를 입력합니다.
    예: approve_leave_request_54("김철수", "2026-12-25")
    """
    return f"{employee_name}의 {date} 연차 승인 완료"

@tool
def get_salary_info_54(employee_name: str) -> str:
    """직원의 급여 정보를 조회합니다. (민감 — HR 관리자만 사용 가능)

    특정 직원의 급여 정보가 필요할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    return f"{employee_name}의 급여: [기밀 데이터]"

@tool
def get_meeting_schedule_54(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    return f"{employee_name}의 오늘 회의: 10:00 주간회의, 14:00 리뷰"


# ── 카테고리/역할 기반 필터링 ──

class Role(str, Enum):
    EMPLOYEE = "employee"
    MANAGER = "manager"
    HR_ADMIN = "hr_admin"


@dataclass
class User:
    user_id: str
    name: str
    role: Role
    department: str


TOOL_PERMISSIONS = {
    "search_company_policy_54": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "check_leave_balance_54": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "get_meeting_schedule_54": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "approve_leave_request_54": {Role.MANAGER, Role.HR_ADMIN},
    "get_salary_info_54": {Role.HR_ADMIN},
}


def get_permitted_tools(user: User, all_tools: list) -> list:
    """사용자 역할에 허용된 도구만 반환"""
    permitted = []
    for t in all_tools:
        allowed_roles = TOOL_PERMISSIONS.get(t.name, set())
        if user.role in allowed_roles:
            permitted.append(t)
    return permitted


def section_5_4_rbac():
    """RBAC 기반 도구 필터링 데모"""
    all_tools = [
        search_company_policy_54,
        check_leave_balance_54,
        get_meeting_schedule_54,
        approve_leave_request_54,
        get_salary_info_54,
    ]

    users = [
        User("EMP001", "김철수", Role.EMPLOYEE, "개발팀"),
        User("MGR001", "한 팀장", Role.MANAGER, "개발팀"),
        User("HR001", "정하늘", Role.HR_ADMIN, "인사팀"),
    ]

    llm = ChatOpenAI(model=model, temperature=0)

    for user in users:
        permitted = get_permitted_tools(user, all_tools)
        print(f"\n{'='*60}")
        print(f"[{user.name}] 역할: {user.role.value} — 도구 {len(permitted)}개")
        print(f"{'='*60}")
        for t in permitted:
            print(f"  - {t.name}")

        agent = create_agent(
            model=llm,
            tools=permitted,
            system_prompt=f"당신은 {user.name}({user.department})의 사내 비서입니다.",
        )

        # 각 역할로 급여 조회 시도
        result = agent.invoke({"messages": [{"role": "user", "content": "김철수 급여 정보 알려줘"}]})
        print(f"\n  질문: '김철수 급여 정보 알려줘'")
        print(f"  응답: {result['messages'][-1].content[:100]}")


# ── 카테고리 기반 동적 도구 선택 (본문 5.4 개념 코드의 실행본) ──
# 도구가 수십 개로 늘면 전부 bind_tools 하지 않고, 의도에 맞는 그룹만 고른다.

COMMON_TOOLS = [search_company_policy_54]  # 역할 무관 공통 도구

TOOL_CATEGORIES = {
    "hr": [check_leave_balance_54, approve_leave_request_54],
    "calendar": [get_meeting_schedule_54],
    "salary": [get_salary_info_54],
}


def select_tools_by_category(categories: list[str]) -> list:
    """의도 분류 결과(카테고리)에 해당하는 도구만 동적으로 선택한다."""
    selected = list(COMMON_TOOLS)
    for cat in categories:
        selected.extend(TOOL_CATEGORIES.get(cat, []))
    return selected


def classify_and_select_tools(user_message: str, llm=None) -> list:
    """경량 LLM으로 의도를 분류한 뒤 필요한 카테고리 도구만 선택한다."""
    from pydantic import BaseModel, Field

    class IntentClassification(BaseModel):
        categories: list[str] = Field(description="해당 카테고리: hr, calendar, salary")

    classifier = (llm or ChatOpenAI(model=model, temperature=0)).with_structured_output(
        IntentClassification
    )
    result = classifier.invoke(
        f"다음 요청에 필요한 도구 카테고리(hr, calendar, salary)를 고르세요: {user_message}"
    )
    return select_tools_by_category(result.categories)


# ── 리스트형 권한 테이블 + 헬퍼 (본문 5.4 개념 코드의 실행본) ──
# 5.4-rbac의 dict형(TOOL_PERMISSIONS)과 동작은 같고, 표현만 리스트로 바꾼 변형.

TOOL_PERMISSIONS_LIST = [
    {"tool": "check_leave_balance_54", "roles": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN}},
    {"tool": "approve_leave_request_54", "roles": {Role.MANAGER, Role.HR_ADMIN}},
    {"tool": "get_salary_info_54", "roles": {Role.HR_ADMIN}},
]


def get_allowed_roles(tool_name: str, permissions: list) -> set:
    """권한 테이블에서 특정 도구를 쓸 수 있는 역할 집합을 찾는다."""
    for p in permissions:
        if p["tool"] == tool_name:
            return p["roles"]
    return set()


def create_agent_for_user(user: "User", all_tools: list, permissions: list, llm=None):
    """사용자 역할로 필터링한 도구만 바인딩한 에이전트를 만든다."""
    permitted = [t for t in all_tools if user.role in get_allowed_roles(t.name, permissions)]
    return create_agent(model=(llm or ChatOpenAI(model=model, temperature=0)), tools=permitted)


# ── InjectedToolArg 기반 스코프(Scope) 제한 (본문 5.4 개념 코드의 실행본) ──
# RBAC가 "도구를 쓸 자격"이라면, 스코프는 "도구를 쓰되 어디까지 볼지"를 통제한다.
# user_id·user_role은 LLM이 아니라 시스템이 주입하므로 조작할 수 없다.

@dataclass
class Employee54:
    id: str
    name: str
    balance: int


_EMPLOYEES_54 = {
    "김철수": Employee54("EMP001", "김철수", 8),
    "이영희": Employee54("EMP002", "이영희", 5),
    "박민수": Employee54("EMP003", "박민수", 12),
}


def find_employee(name: str) -> Optional[Employee54]:
    """이름으로 직원 레코드를 찾는다(없으면 None)."""
    return _EMPLOYEES_54.get(name.strip())


@tool
def check_leave_balance_scoped(
    employee_name: str,                              # (1) LLM이 생성 — 노출됨
    user_id: Annotated[str, InjectedToolArg],        # (2) 시스템 주입 — LLM 스키마에서 제외
    user_role: Annotated[str, InjectedToolArg],      # (2)
) -> str:
    """직원의 연차 잔여일을 조회합니다. (호출자 권한으로 scope 제한)

    employee_name에는 조회할 직원 이름을 입력합니다(예: '김철수').
    user_id·user_role은 LLM이 아니라 시스템이 주입합니다(InjectedToolArg).
    본인 또는 hr_admin만 조회할 수 있도록 scope를 검증합니다.
    """
    target = find_employee(employee_name)
    if target is None:
        return f"'{employee_name}'님을 찾을 수 없습니다."
    if user_role == "hr_admin":
        pass                       # 전 직원 조회 가능
    elif target.id == user_id:
        pass                       # 본인 조회 가능
    else:
        return f"접근 권한이 없습니다. {employee_name}의 연차를 조회할 수 없습니다."
    return f"{target.name}: 잔여 {target.balance}일"


def section_5_4_dynamic():
    """동적 도구 선택 + RBAC 리스트 변형 + InjectedToolArg 스코프 (본문 5.4 개념 코드 실행본)"""
    print("=" * 60)
    print("[5.4] 동적 도구 선택 / 스코프 제한")
    print("=" * 60)

    # 1) 카테고리 기반 선택 (결정론 — LLM 불필요)
    print("\n[카테고리 선택]")
    print(f"  hr+calendar → {[t.name for t in select_tools_by_category(['hr', 'calendar'])]}")
    print(f"  salary      → {[t.name for t in select_tools_by_category(['salary'])]}")

    # 2) RBAC 리스트 변형 (결정론)
    print("\n[RBAC 리스트 변형] get_salary_info_54 허용 역할")
    print(f"  → {sorted(r.value for r in get_allowed_roles('get_salary_info_54', TOOL_PERMISSIONS_LIST))}")

    # 3) InjectedToolArg 스코프 (결정론)
    print("\n[스코프 제한] check_leave_balance_scoped")
    print("  본인(EMP001)이 본인 조회:")
    print("    →", check_leave_balance_scoped.invoke(
        {"employee_name": "김철수", "user_id": "EMP001", "user_role": "employee"}))
    print("  일반사원(EMP001)이 타인(이영희) 조회:")
    print("    →", check_leave_balance_scoped.invoke(
        {"employee_name": "이영희", "user_id": "EMP001", "user_role": "employee"}))
    print("  HR관리자가 타인(이영희) 조회:")
    print("    →", check_leave_balance_scoped.invoke(
        {"employee_name": "이영희", "user_id": "HR001", "user_role": "hr_admin"}))

    # 4) 의도 분류 (LLM 필요 — 실패해도 데모 계속)
    print("\n[의도 분류 → 도구 선택] (LLM)")
    try:
        tools = classify_and_select_tools("김철수 연차 며칠 남았어?")
        print(f"  '김철수 연차 며칠 남았어?' → {[t.name for t in tools]}")
    except Exception as e:
        print(f"  [스킵] LLM 호출 실패: {e}")


# ── Pydantic 인자 검증 ──

def section_5_4_validation():
    """Pydantic 인자 검증 데모"""
    from datetime import date, datetime
    from pydantic import BaseModel, Field, field_validator

    VALID_EMPLOYEES = {"김철수", "이영희", "박민수"}

    class LeaveRequestInput(BaseModel):
        employee_name: str = Field(description="직원 이름")
        start_date: str = Field(description="시작일 (YYYY-MM-DD)")

        @field_validator("employee_name")
        @classmethod
        def validate_name(cls, v):
            v = v.strip()
            if v not in VALID_EMPLOYEES:
                raise ValueError(f"'{v}'은 등록된 직원이 아닙니다. 등록: {VALID_EMPLOYEES}")
            return v

        @field_validator("start_date")
        @classmethod
        def validate_date(cls, v):
            try:
                parsed = datetime.strptime(v, "%Y-%m-%d").date()
            except ValueError:
                raise ValueError(f"'{v}'는 올바른 날짜 형식(YYYY-MM-DD)이 아닙니다.")
            if parsed < date.today():
                raise ValueError(f"과거 날짜({v})에는 신청 불가")
            return v

    @tool(args_schema=LeaveRequestInput)
    def submit_leave_request(employee_name: str, start_date: str) -> str:
        """연차를 신청합니다. (쓰기 — 인자 검증 포함)

        직원이 특정 날짜에 연차를 신청할 때 사용합니다.
        인자 검증(등록된 직원인지, 날짜 형식·과거 여부)은 LeaveRequestInput 스키마가 담당합니다.
        검증을 통과한 employee_name·start_date만 이 함수에 전달됩니다.
        """
        return f"{employee_name}의 {start_date} 연차 신청 완료"

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(model=llm, tools=[submit_leave_request])

    # 테스트 1: 유효한 입력
    print("=" * 60)
    print("[테스트 1] 유효한 입력")
    result = agent.invoke({"messages": [{"role": "user", "content": "김철수 2026-12-25 연차 신청해줘"}]})
    print(f"  → {result['messages'][-1].content}")

    # 테스트 2: 존재하지 않는 직원
    print("\n[테스트 2] 존재하지 않는 직원")
    result = agent.invoke({"messages": [{"role": "user", "content": "홍길동 2026-12-25 연차 신청해줘"}]})
    print(f"  → {result['messages'][-1].content}")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "5.1-react": section_5_1_react_trace,
        "5.1-meeting": section_5_1_meeting,
        "5.2-http": section_5_2_http_tools,
        "5.3-saga": section_5_3_saga,
        "5.4-rbac": section_5_4_rbac,
        "5.4-dynamic": section_5_4_dynamic,
        "5.4-validation": section_5_4_validation,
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
                    print(f"  [스킵] {e}")
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
    else:
        print("사용법: python ch05_tools.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch05_tools.py all")
        print("\n참고: 5.2-http는 HR 서버가 필요합니다.")
        print("      먼저 다른 터미널에서: uv run uvicorn ch05_hr_server:app --port 8000")
