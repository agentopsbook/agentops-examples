"""
제4장. LangGraph를 이용한 정교한 흐름 설계
============================================================
이 파일은 책 4장의 모든 샘플 코드를 실행 가능한 형태로 통합한 것입니다.

실행 전 필수:
  uv sync
  examples/.env 파일에 OPENAI_API_KEY 설정

사용법:
  python ch04_graph.py <섹션명>
  python ch04_graph.py all
"""

import sys
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1")
from typing import Annotated, Literal

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

import os
model = os.getenv("MODEL_NAME", "gpt-4o-mini")


# ============================================================
# 공통 Mock 데이터 (ch03에서 이어받음)
# ============================================================
# ch03_basic.py와 동일한 COMPANY_POLICIES / LEAVE_BALANCE를 복붙해서 가져온다.
# MEETING_SCHEDULE은 4장에서 이름·날짜 두 가지 인덱스가 필요해 _BY_NAME / _BY_DATE로 분리.
# 4장 신규 자산: MEETING_ROOMS, ROOM_RESERVATIONS, LEAVE_REQUESTS_LOG.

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
    # 최유진: 4.3 "연차 부족" 분기 시나리오 전용(잔여 0). ch04 한정 — 후속 장은 4명 유지.
    "최유진": {"총_연차": 15, "사용": 15, "잔여": 0},
}

MEETING_SCHEDULE_BY_NAME = {
    "김철수": [
        {"시간": "10:00-11:00", "제목": "주간 스프린트 회의", "장소": "회의실 A"},
        {"시간": "14:00-15:00", "제목": "신규 프로젝트 킥오프", "장소": "대회의실"},
    ],
    "이영희": [
        {"시간": "09:30-10:00", "제목": "1:1 미팅 (팀장)", "장소": "회의실 B"},
        {"시간": "11:00-12:00", "제목": "디자인 리뷰", "장소": "회의실 C"},
        {"시간": "16:00-17:00", "제목": "고객사 미팅", "장소": "외부 (강남)"},
    ],
    "박민수": [{"시간": "13:00-14:00", "제목": "기술 세미나", "장소": "대회의실"}],
    "정수진": [],
}

MEETING_SCHEDULE_BY_DATE = {
    "2026-03-16": [
        {"시간": "10:00-11:00", "제목": "주간 스탠드업"},
        {"시간": "14:00-15:00", "제목": "디자인 리뷰"},
    ],
    "2026-03-17": [{"시간": "09:30-10:30", "제목": "스프린트 플래닝"}],
    "2026-03-18": [],
}

MEETING_ROOMS = {
    "회의실 A": {"수용인원": 6, "장비": ["화이트보드", "모니터"]},
    "회의실 B": {"수용인원": 4, "장비": ["화이트보드"]},
    "회의실 C": {"수용인원": 8, "장비": ["화이트보드", "모니터", "화상카메라"]},
    "대회의실": {"수용인원": 20, "장비": ["빔프로젝터", "마이크", "화상카메라"]},
}

ROOM_RESERVATIONS: dict[str, list[dict]] = {
    "회의실 A": [{"시간": "10:00-11:00", "예약자": "김철수", "제목": "주간 스프린트 회의"}],
    "회의실 B": [{"시간": "09:30-10:00", "예약자": "이영희", "제목": "1:1 미팅"}],
    "회의실 C": [{"시간": "11:00-12:00", "예약자": "이영희", "제목": "디자인 리뷰"}],
    "대회의실": [
        {"시간": "13:00-14:00", "예약자": "박민수", "제목": "기술 세미나"},
        {"시간": "14:00-15:00", "예약자": "김철수", "제목": "신규 프로젝트 킥오프"},
    ],
}

LEAVE_REQUESTS_LOG: list[dict] = []


# ============================================================
# 공통 도구 정의 (ch03 도구 3개 + ch04 신규 1개)
# ============================================================
# search_company_policy / check_leave_balance / get_meeting_schedule는 ch03에서 이어받음.
# book_meeting_room은 ch04에서 새로 도입한 쓰기 도구.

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
    return f"'{keyword}'에 해당하는 규정을 찾지 못했습니다."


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
            f"총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
        )
    return f"'{employee_name}'님의 연차 정보를 찾을 수 없습니다."


@tool
def get_meeting_schedule(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in MEETING_SCHEDULE_BY_NAME:
        return f"'{employee_name}'님의 일정 정보를 찾을 수 없습니다."
    meetings = MEETING_SCHEDULE_BY_NAME[employee_name]
    if not meetings:
        return f"{employee_name}님은 오늘 예정된 회의가 없습니다."
    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for m in meetings:
        lines.append(f"  - {m['시간']} | {m['제목']} | {m['장소']}")
    return "\n".join(lines)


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
    ROOM_RESERVATIONS.setdefault(room_name, []).append({
        "시간": time_slot, "예약자": organizer, "제목": title
    })
    info = MEETING_ROOMS[room_name]
    return (
        f"예약 완료! {room_name} ({time_slot})\n"
        f"  예약자: {organizer} / 회의: {title}\n"
        f"  수용 인원: {info['수용인원']}명 / 장비: {', '.join(info['장비'])}"
    )


# ============================================================
# 4.1 — create_agent 내부 구조 확인
# ============================================================

def section_4_1_inspect():
    """create_agent의 내부 그래프 구조를 확인"""
    llm = ChatOpenAI(model=model, temperature=0)

    @tool
    def dummy_tool(query: str) -> str:
        """더미 도구"""
        return "결과"

    agent = create_agent(model=llm, tools=[dummy_tool])
    print("create_agent 내부 그래프 구조:")
    print(agent.get_graph().draw_mermaid())


# ============================================================
# 4.2 — StateGraph 직접 구성
# ============================================================

class BasicState(TypedDict):
    messages: Annotated[list, add_messages]


def section_4_2_basic_graph():
    """StateGraph를 직접 구성하여 사내 비서 에이전트 재구현"""
    tools = [search_company_policy, check_leave_balance, get_meeting_schedule, book_meeting_room]

    llm = ChatOpenAI(model=model, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def chatbot(state: BasicState) -> dict:
        system_message = {
            "role": "system",
            "content": (
                "당신은 친절하고 정확한 사내 비서 AI입니다. "
                "직원들의 사내 규정, 연차, 회의 일정 관련 질문에 답변합니다. "
                "회의실 예약도 가능합니다. "
                "반드시 제공된 도구를 사용하여 정확한 정보를 확인한 후 답변하세요."
            ),
        }
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    graph_builder = StateGraph(BasicState)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")

    memory = MemorySaver()
    graph = graph_builder.compile(checkpointer=memory)

    def chat(message: str, thread_id: str = "default") -> str:
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )
        return result["messages"][-1].content

    # 테스트 1: 사내 규정 검색
    print("=" * 60)
    print("[테스트 1] 사내 규정 검색")
    print("=" * 60)
    print(chat("우리 회사 연차 정책이 어떻게 되나요?", thread_id="t1"))
    print()

    # 테스트 2: 복합 질의
    print("=" * 60)
    print("[테스트 2] 복합 질의 (멀티 Tool)")
    print("=" * 60)
    print(chat("박민수가 연차 3일 쓰고 싶대. 남은 연차 확인하고 규정도 알려줘.", thread_id="t2"))
    print()

    # 테스트 3: 회의실 예약
    print("=" * 60)
    print("[테스트 3] 회의실 예약")
    print("=" * 60)
    print(chat("오후 3시부터 4시까지 회의실 C를 예약해줘. 예약자는 김철수, 제목은 '분기 실적 검토'.", thread_id="t3"))
    print()

    # 테스트 4: 멀티 턴 대화
    print("=" * 60)
    print("[테스트 4] 멀티 턴 대화")
    print("=" * 60)
    print(chat("김철수 오늘 회의 일정 알려줘", thread_id="t4"))
    print()
    print(chat("두 번째 회의가 몇 시에 끝나?", thread_id="t4"))
    print()

    # 그래프 구조 출력
    print("=" * 60)
    print("[그래프 구조]")
    print("=" * 60)
    print(graph.get_graph().draw_mermaid())


# ============================================================
# 4.3 — 연차 신청 프로세스 (조건 분기, 반복, HITL)
# ============================================================

class LeaveRequestState(TypedDict):
    messages: Annotated[list, add_messages]
    employee_name: str
    request_date: str
    leave_balance: int
    has_meeting_conflict: bool
    conflicting_meetings: list
    approval_status: str
    retry_count: int


# ── 노드 함수들 ──

def parse_request(state: LeaveRequestState) -> dict:
    employee_name = state.get("employee_name", "")
    request_date = state.get("request_date", "")
    retry_count = state.get("retry_count", 0)
    if not employee_name or not request_date:
        return {
            "retry_count": retry_count + 1,
            "messages": [AIMessage(content="연차 신청을 위해 이름과 날짜를 알려주세요.")],
        }
    return {
        "retry_count": retry_count,
        "messages": [AIMessage(content=f"{employee_name}님의 {request_date} 연차 신청 요청을 확인합니다.")],
    }


def ask_more_info(state: LeaveRequestState) -> dict:
    missing = []
    if not state.get("employee_name"):
        missing.append("이름")
    if not state.get("request_date"):
        missing.append("희망 날짜")
    return {"messages": [AIMessage(content=f"다음 정보가 필요합니다: {', '.join(missing)}")]}


def give_up(state: LeaveRequestState) -> dict:
    return {"messages": [AIMessage(content="필요한 정보를 확인하지 못했습니다. 이름과 날짜를 포함하여 다시 요청해주세요.")]}


def check_balance(state: LeaveRequestState) -> dict:
    employee = state["employee_name"]
    balance_info = LEAVE_BALANCE.get(employee)
    if balance_info is None:
        return {
            "leave_balance": -1,
            "messages": [AIMessage(content=f"{employee}님의 연차 정보를 찾을 수 없습니다.")],
        }
    remaining = balance_info["잔여"]
    return {
        "leave_balance": remaining,
        "messages": [AIMessage(
            content=f"{employee}님의 잔여 연차: {remaining}일 (총 {balance_info['총_연차']}일 중 {balance_info['사용']}일 사용)"
        )],
    }


def notify_insufficient(state: LeaveRequestState) -> dict:
    return {"messages": [AIMessage(content=f"{state['employee_name']}님, 잔여 연차가 부족하여 신청할 수 없습니다.")]}


def check_meetings(state: LeaveRequestState) -> dict:
    date = state["request_date"]
    meetings = MEETING_SCHEDULE_BY_DATE.get(date, [])
    has_conflict = len(meetings) > 0
    if has_conflict:
        meeting_list = "\n".join([f"  - {m['시간']} {m['제목']}" for m in meetings])
        msg = f"{date}에 다음 회의가 예정되어 있습니다:\n{meeting_list}"
    else:
        msg = f"{date}에 예정된 회의가 없습니다."
    return {
        "has_meeting_conflict": has_conflict,
        "conflicting_meetings": meetings,
        "messages": [AIMessage(content=msg)],
    }


def confirm_request(state: LeaveRequestState) -> dict:
    employee = state["employee_name"]
    date = state["request_date"]
    conflicts = state.get("conflicting_meetings", [])

    if conflicts:
        conflict_info = "\n".join([f"  - {m['시간']} {m['제목']}" for m in conflicts])
        confirm_msg = f"{employee}님, {date}에 다음 회의가 있습니다:\n{conflict_info}\n\n그래도 연차를 신청하시겠습니까?"
    else:
        confirm_msg = f"{employee}님, {date}에 예정된 회의가 없습니다.\n연차를 신청하시겠습니까?"

    user_response = interrupt(confirm_msg)

    if any(kw in user_response for kw in ["네", "승인", "신청", "좋아", "응"]):
        return {
            "approval_status": "approved",
            "messages": [AIMessage(content="승인 확인. 연차 신청을 처리합니다.")],
        }
    else:
        return {
            "approval_status": "rejected",
            "messages": [AIMessage(content="연차 신청이 취소되었습니다.")],
        }


def process_leave(state: LeaveRequestState) -> dict:
    employee = state["employee_name"]
    date = state["request_date"]
    LEAVE_REQUESTS_LOG.append({"employee": employee, "date": date, "status": "approved"})
    return {"messages": [AIMessage(
        content=f"{employee}님의 {date} 연차가 정상적으로 신청되었습니다. 관리자에게 알림이 전송되었습니다."
    )]}


def notify_cancelled(state: LeaveRequestState) -> dict:
    return {"messages": [AIMessage(content="연차 신청이 취소되었습니다. 필요하시면 언제든 다시 말씀해주세요.")]}


# ── 라우팅 함수들 ──

def route_after_parse(state: LeaveRequestState) -> str:
    has_name = bool(state.get("employee_name"))
    has_date = bool(state.get("request_date"))
    retry_count = state.get("retry_count", 0)
    if has_name and has_date:
        return "check_balance"
    if retry_count >= 3:
        return "give_up"
    return "ask_more_info"


def route_after_balance(state: LeaveRequestState) -> str:
    if state.get("leave_balance", 0) <= 0:
        return "notify_insufficient"
    return "check_meetings"


def route_after_approval(state: LeaveRequestState) -> str:
    if state.get("approval_status") == "approved":
        return "process_leave"
    return "notify_cancelled"


def build_leave_request_graph():
    builder = StateGraph(LeaveRequestState)

    builder.add_node("parse_request", parse_request)
    builder.add_node("ask_more_info", ask_more_info)
    builder.add_node("give_up", give_up)
    builder.add_node("check_balance", check_balance)
    builder.add_node("notify_insufficient", notify_insufficient)
    builder.add_node("check_meetings", check_meetings)
    builder.add_node("confirm_request", confirm_request)
    builder.add_node("process_leave", process_leave)
    builder.add_node("notify_cancelled", notify_cancelled)

    builder.add_edge(START, "parse_request")
    builder.add_conditional_edges("parse_request", route_after_parse)
    builder.add_edge("ask_more_info", "parse_request")
    builder.add_edge("give_up", END)
    builder.add_conditional_edges("check_balance", route_after_balance)
    builder.add_edge("notify_insufficient", END)
    builder.add_edge("check_meetings", "confirm_request")
    builder.add_conditional_edges("confirm_request", route_after_approval)
    builder.add_edge("process_leave", END)
    builder.add_edge("notify_cancelled", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


def run_leave_scenario(graph, employee_name, request_date, thread_id, user_response=None):
    """연차 신청 시나리오를 실행한다."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=f"{request_date}에 연차 쓰고 싶습니다.")],
        "employee_name": employee_name,
        "request_date": request_date,
        "leave_balance": 0,
        "has_meeting_conflict": False,
        "conflicting_meetings": [],
        "approval_status": "pending",
        "retry_count": 0,
    }

    print(f"\n{'='*60}")
    print(f"연차 신청: {employee_name} / {request_date}")
    print(f"{'='*60}")

    result = graph.invoke(initial_state, config=config)
    for msg in result["messages"]:
        role = "사용자" if isinstance(msg, HumanMessage) else "비서"
        print(f"[{role}] {msg.content}")

    if user_response is not None:
        print(f"\n[사용자] {user_response}")
        resumed = graph.invoke(Command(resume=user_response), config=config)
        for msg in resumed["messages"][len(result["messages"]):]:
            role = "사용자" if isinstance(msg, HumanMessage) else "비서"
            print(f"[{role}] {msg.content}")


def section_4_3_leave_request():
    """연차 신청 프로세스 — 조건 분기, 반복, HITL"""
    graph = build_leave_request_graph()

    # 시나리오 1: 정상 신청 (김철수, 회의 없는 날, 승인)
    print("\n" + "▶" * 30)
    print("시나리오 1: 정상 신청")
    print("▶" * 30)
    run_leave_scenario(graph, "김철수", "2026-03-18", "s1", user_response="네, 신청해주세요.")

    # 시나리오 2: 연차 부족 (최유진)
    print("\n" + "▶" * 30)
    print("시나리오 2: 연차 부족")
    print("▶" * 30)
    run_leave_scenario(graph, "최유진", "2026-03-18", "s2")

    # 시나리오 3: 회의 충돌 + 거부 (이영희)
    print("\n" + "▶" * 30)
    print("시나리오 3: 회의 충돌 + 거부")
    print("▶" * 30)
    run_leave_scenario(graph, "이영희", "2026-03-16", "s3", user_response="아니요, 다른 날로 하겠습니다.")

    print(f"\n{'='*60}")
    print("신청 처리 로그:", LEAVE_REQUESTS_LOG)
    print(f"{'='*60}")


# ============================================================
# 4.4 — 하이브리드 패턴 (선언형 + 코드 기반)
# ============================================================

def section_4_4_hybrid():
    """하이브리드 패턴: StateGraph + create_agent"""
    llm = ChatOpenAI(model=model, temperature=0)

    # 일반 질의용 ReAct 에이전트
    general_tools = [search_company_policy, get_meeting_schedule]
    general_agent = create_agent(
        model=llm,
        tools=general_tools,
        system_prompt="당신은 사내 비서입니다. 사내 규정과 일정 관련 질문에 답변합니다.",
    )

    class HybridState(MessagesState):
        request_type: str

    def router(state: HybridState) -> Command[Literal["general_qa", "leave_info"]]:
        last_message = state["messages"][-1].content
        classification = llm.invoke([
            {"role": "system", "content": "사용자 요청을 분류하세요. 'leave' 또는 'general' 중 하나만 답하세요. 연차/휴가 관련이면 leave입니다."},
            {"role": "user", "content": last_message},
        ])
        if "leave" in classification.content.strip().lower():
            return Command(goto="leave_info", update={"request_type": "leave"})
        return Command(goto="general_qa", update={"request_type": "general"})

    def general_qa_node(state: HybridState) -> dict:
        result = general_agent.invoke({"messages": state["messages"]})
        return {"messages": result["messages"]}

    def leave_info_node(state: HybridState) -> dict:
        # 간단 버전: 연차 관련은 check_leave_balance 사용
        last_msg = state["messages"][-1].content
        response = llm.invoke([
            {"role": "system", "content": "사용자 메시지에서 직원 이름을 추출하세요. 이름만 답하세요. 없으면 '없음'이라고 답하세요."},
            {"role": "user", "content": last_msg},
        ])
        name = response.content.strip()
        if name in LEAVE_BALANCE:
            info = LEAVE_BALANCE[name]
            msg = f"{name}님의 연차 현황: 총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
        else:
            msg = f"연차 조회를 위해 직원 이름을 알려주세요. (등록된 직원: {', '.join(LEAVE_BALANCE.keys())})"
        return {"messages": [AIMessage(content=msg)]}

    graph_builder = StateGraph(HybridState)
    graph_builder.add_node("router", router)
    graph_builder.add_node("general_qa", general_qa_node)
    graph_builder.add_node("leave_info", leave_info_node)
    graph_builder.add_edge(START, "router")
    graph_builder.add_edge("general_qa", END)
    graph_builder.add_edge("leave_info", END)

    graph = graph_builder.compile()

    # 테스트 1: 일반 질의 → general_qa (create_agent)
    print("=" * 60)
    print("[테스트 1] 일반 질의 → ReAct 에이전트")
    print("=" * 60)
    result = graph.invoke({
        "messages": [HumanMessage(content="김철수 오늘 회의 일정 알려줘")],
        "request_type": "",
    })
    print(result["messages"][-1].content)
    print()

    # 테스트 2: 연차 질의 → leave_info (커스텀 노드)
    print("=" * 60)
    print("[테스트 2] 연차 질의 → 커스텀 노드")
    print("=" * 60)
    result = graph.invoke({
        "messages": [HumanMessage(content="이영희 연차 며칠 남았어?")],
        "request_type": "",
    })
    print(result["messages"][-1].content)
    print()

    # 그래프 구조 출력
    print("=" * 60)
    print("[하이브리드 그래프 구조]")
    print("=" * 60)
    print(graph.get_graph().draw_mermaid())


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "4.1-inspect": section_4_1_inspect,
        "4.2-graph": section_4_2_basic_graph,
        "4.3-leave": section_4_3_leave_request,
        "4.4-hybrid": section_4_4_hybrid,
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
                func()
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
            print("전체 실행: python ch04_graph.py all")
    else:
        print("사용법: python ch04_graph.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch04_graph.py all")
