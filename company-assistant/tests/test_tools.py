"""도구 단위 테스트 (9장).

LLM을 호출하지 않으므로 비용이 들지 않고 밀리초 단위로 끝난다.
모든 PR에서 돌려도 부담이 없다.
"""

from assistant.tools import (
    Role,
    ToolEffect,
    book_meeting_room,
    check_leave_balance,
    get_permitted_tools,
    get_tool_metadata,
    search_company_policy,
)
from assistant.tools.hr import ALL_TOOLS


def test_check_leave_balance_existing():
    result = check_leave_balance.invoke({"employee_name": "박민수"})
    assert "12일" in result
    assert "잔여" in result


def test_check_leave_balance_unknown():
    result = check_leave_balance.invoke({"employee_name": "존재하지 않는 사람"})
    assert "찾을 수 없습니다" in result


def test_search_company_policy():
    result = search_company_policy.invoke({"keyword": "연차"})
    assert "팀장" in result


def test_book_meeting_room_is_idempotent():
    """같은 예약을 두 번 호출해도 결과가 같아야 한다."""
    args = {
        "room_name": "회의실 A",
        "time_slot": "16:00-17:00",
        "organizer": "박민수",
        "title": "테스트",
    }
    first = book_meeting_room.invoke(args)
    second = book_meeting_room.invoke(args)
    assert first == second


def test_write_tool_is_not_retryable():
    """쓰기 도구는 자동 재시도 대상에서 빠져야 한다."""
    meta = get_tool_metadata("book_meeting_room")
    assert meta is not None
    assert meta.effect is ToolEffect.WRITE
    assert meta.retryable is False


def test_rbac_hides_salary_tool_from_employee():
    """일반 직원 세션에는 급여 도구가 바인딩되지 않는다."""
    names = [t.name for t in get_permitted_tools(Role.EMPLOYEE, ALL_TOOLS)]
    assert "get_salary_info" not in names
    assert "check_leave_balance" in names

    admin_names = [t.name for t in get_permitted_tools(Role.HR_ADMIN, ALL_TOOLS)]
    assert "get_salary_info" in admin_names
