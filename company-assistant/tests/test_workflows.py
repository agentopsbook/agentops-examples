"""워크플로 라우팅 테스트 (9장).

그래프를 실행하지 않고 라우팅 함수만 검증하므로 LLM이 필요 없다.
"""

from assistant.workflows import split_tasks
from assistant.workflows.leave_request import (
    route_after_approval,
    route_after_balance,
    route_after_parse,
)


def test_route_insufficient_balance():
    assert route_after_balance({"leave_balance": 0}) == "notify_insufficient"
    assert route_after_balance({"leave_balance": 5}) == "check_meetings"


def test_route_retry_limit():
    """정보가 모자라면 되묻고, 한도를 넘기면 포기한다."""
    assert route_after_parse({"retry_count": 0}) == "ask_more_info"
    assert route_after_parse({"retry_count": 3}) == "give_up"
    assert (
        route_after_parse({"employee_name": "김철수", "request_date": "2026-03-18"})
        == "check_balance"
    )


def test_route_after_approval():
    assert route_after_approval({"approval_status": "approved"}) == "process_leave"
    assert route_after_approval({"approval_status": "rejected"}) == "notify_cancelled"


def test_split_tasks_routing():
    tasks = split_tasks("다음 주 워크숍 일정 잡고 출장 규정도 확인해 줘")
    assert "calendar" in tasks
    assert "policy" in tasks
    assert "communication" not in tasks  # 메일 요청이 없으므로


def test_split_tasks_fallback():
    assert split_tasks("안녕하세요") == {"general": {"goal": "일반 질의 응답"}}
