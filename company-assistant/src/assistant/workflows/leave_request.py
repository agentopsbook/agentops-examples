"""연차 신청 워크플로 (4장).

조건 분기, 반복, 인간 개입(HITL) 세 가지 패턴을 한 그래프에 담는다.
잔여 연차 판정처럼 확실해야 하는 결정은 LLM이 아니라 코드가 내린다.
"""

from typing import Annotated

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from typing_extensions import TypedDict

from ..data import LEAVE_BALANCE, MEETING_SCHEDULE_BY_DATE
from ..persistence import get_checkpointer

MAX_RETRY = 3


class LeaveRequestState(TypedDict):
    """연차 신청 과정에서 오가는 상태.

    라우팅 함수가 읽을 플래그를 상태에 명시해 두면, 분기 판단이
    모델의 추론이 아니라 확정된 값에 따라 이루어진다.
    """

    messages: Annotated[list, add_messages]
    employee_name: str
    request_date: str
    leave_balance: int
    has_meeting_conflict: bool
    conflicting_meetings: list
    approval_status: str  # pending | approved | rejected
    retry_count: int


# ── 노드 ──────────────────────────────────────────────────────


def parse_request(state: LeaveRequestState) -> dict:
    """요청에서 이름과 날짜를 확보한다. 부족하면 재시도 카운터를 올린다."""
    name, date = state.get("employee_name", ""), state.get("request_date", "")
    retry = state.get("retry_count", 0)
    if not name or not date:
        return {
            "retry_count": retry + 1,
            "messages": [AIMessage(content="연차 신청을 위해 이름과 날짜를 알려주세요.")],
        }
    return {
        "retry_count": retry,
        "messages": [AIMessage(content=f"{name}님의 {date} 연차 신청 요청을 확인합니다.")],
    }


def ask_more_info(state: LeaveRequestState) -> dict:
    """빠진 정보를 되묻는다."""
    missing = []
    if not state.get("employee_name"):
        missing.append("이름")
    if not state.get("request_date"):
        missing.append("희망 날짜")
    return {"messages": [AIMessage(content=f"다음 정보가 필요합니다: {', '.join(missing)}")]}


def give_up(state: LeaveRequestState) -> dict:
    """재시도 한도를 넘기면 안전하게 종료한다."""
    return {
        "messages": [
            AIMessage(content="정보를 확인하지 못했습니다. 잠시 후 다시 시도해 주세요.")
        ]
    }


def check_balance(state: LeaveRequestState) -> dict:
    """잔여 연차를 조회해 상태에 기록한다. 이 값이 다음 분기를 결정한다."""
    name = state["employee_name"]
    info = LEAVE_BALANCE.get(name)
    if info is None:
        return {
            "leave_balance": -1,
            "messages": [AIMessage(content=f"{name}님의 연차 정보를 찾을 수 없습니다.")],
        }
    remaining = info["잔여"]
    return {
        "leave_balance": remaining,
        "messages": [
            AIMessage(
                content=f"{name}님의 잔여 연차: {remaining}일 "
                f"(총 {info['총_연차']}일 중 {info['사용']}일 사용)"
            )
        ],
    }


def notify_insufficient(state: LeaveRequestState) -> dict:
    """잔여 연차가 없으면 인간 개입 없이 종료한다."""
    name = state["employee_name"]
    return {
        "messages": [
            AIMessage(content=f"{name}님, 잔여 연차가 부족하여 신청할 수 없습니다.")
        ]
    }


def check_meetings(state: LeaveRequestState) -> dict:
    """신청일의 회의 일정을 확인해 충돌 여부를 기록한다."""
    date = state["request_date"]
    meetings = MEETING_SCHEDULE_BY_DATE.get(date, [])
    if meetings:
        listed = "\n".join(f"  - {m['시간']} {m['제목']}" for m in meetings)
        msg = f"{date}에 다음 회의가 예정되어 있습니다:\n{listed}"
    else:
        msg = f"{date}에 예정된 회의가 없습니다."
    return {
        "has_meeting_conflict": bool(meetings),
        "conflicting_meetings": meetings,
        "messages": [AIMessage(content=msg)],
    }


def confirm_request(state: LeaveRequestState) -> dict:
    """되돌릴 수 없는 신청 직전에 실행을 멈추고 사람의 확인을 받는다."""
    name, date = state["employee_name"], state["request_date"]
    conflicts = state.get("conflicting_meetings", [])
    if conflicts:
        listed = "\n".join(f"  - {m['시간']} {m['제목']}" for m in conflicts)
        prompt = f"{name}님, {date}에 다음 회의가 있습니다:\n{listed}\n\n그래도 신청하시겠습니까?"
    else:
        prompt = f"{name}님, {date}에 예정된 회의가 없습니다.\n연차를 신청하시겠습니까?"

    # 여기서 그래프가 멈춘다. Command(resume=...)가 오면 아래부터 재개한다
    answer = interrupt(prompt)

    if any(kw in answer for kw in ("네", "승인", "신청", "좋아", "응")):
        return {
            "approval_status": "approved",
            "messages": [AIMessage(content="승인 확인. 연차 신청을 처리합니다.")],
        }
    return {
        "approval_status": "rejected",
        "messages": [AIMessage(content="연차 신청이 취소되었습니다.")],
    }


def process_leave(state: LeaveRequestState) -> dict:
    """실제 신청을 반영한다."""
    name, date = state["employee_name"], state["request_date"]
    return {
        "messages": [
            AIMessage(
                content=f"{name}님의 {date} 연차가 정상적으로 신청되었습니다. "
                "관리자에게 알림이 전송되었습니다."
            )
        ]
    }


def notify_cancelled(state: LeaveRequestState) -> dict:
    """사용자가 거부하면 아무것도 바꾸지 않고 종료한다."""
    return {
        "messages": [
            AIMessage(content="연차 신청이 취소되었습니다. 필요하시면 언제든 말씀해 주세요.")
        ]
    }


# ── 라우팅 ────────────────────────────────────────────────────
# 라우팅 함수는 상태 값만 읽어 다음 노드 이름을 돌려준다.
# 판단 로직은 노드 안에서 끝내고, 여기서는 분기만 한다.


def route_after_parse(state: LeaveRequestState) -> str:
    if state.get("employee_name") and state.get("request_date"):
        return "check_balance"
    if state.get("retry_count", 0) >= MAX_RETRY:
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


def build_leave_request_graph(checkpointer=None):
    """연차 신청 그래프를 조립한다.

    interrupt()를 쓰므로 체크포인터가 반드시 필요하다. 중단 시점의 상태를
    저장해 두어야 재개할 때 맥락을 복원할 수 있다.
    """
    builder = StateGraph(LeaveRequestState)
    for name, fn in [
        ("parse_request", parse_request),
        ("ask_more_info", ask_more_info),
        ("give_up", give_up),
        ("check_balance", check_balance),
        ("notify_insufficient", notify_insufficient),
        ("check_meetings", check_meetings),
        ("confirm_request", confirm_request),
        ("process_leave", process_leave),
        ("notify_cancelled", notify_cancelled),
    ]:
        builder.add_node(name, fn)

    builder.add_edge(START, "parse_request")
    builder.add_conditional_edges("parse_request", route_after_parse)
    builder.add_edge("ask_more_info", "parse_request")  # 되묻기 루프
    builder.add_edge("give_up", END)
    builder.add_conditional_edges("check_balance", route_after_balance)
    builder.add_edge("notify_insufficient", END)
    builder.add_edge("check_meetings", "confirm_request")
    builder.add_conditional_edges("confirm_request", route_after_approval)
    builder.add_edge("process_leave", END)
    builder.add_edge("notify_cancelled", END)

    return builder.compile(checkpointer=checkpointer or get_checkpointer())