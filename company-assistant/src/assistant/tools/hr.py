"""사내 비서가 사용하는 도구.

독스트링은 LLM이 읽는 명세다. 무엇을 하는 도구인지, 언제 쓰는지,
인자에 무엇을 넣는지 세 가지를 모두 담아야 모델이 올바르게 선택한다.
"""

from langchain_core.tools import tool

from ..data import (
    COMPANY_POLICIES,
    LEAVE_BALANCE,
    MEETING_ROOMS,
    MEETING_SCHEDULE,
    ROOM_RESERVATIONS,
)
from .base import ToolEffect, register_tool

# 멱등성 키 → 처리 결과. 같은 요청이 두 번 와도 한 번만 실행되게 한다
_PROCESSED_BOOKINGS: dict[str, str] = {}


@tool
@register_tool(effect=ToolEffect.READ)
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]
    results = [v for k, v in COMPANY_POLICIES.items() if keyword in k or keyword in v]
    if results:
        return "\n\n".join(results)
    return f"'{keyword}'에 해당하는 규정을 찾을 수 없습니다."


@tool
@register_tool(effect=ToolEffect.READ)
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in LEAVE_BALANCE:
        return f"'{employee_name}'님의 연차 정보를 찾을 수 없습니다."
    info = LEAVE_BALANCE[employee_name]
    return (
        f"{employee_name}님의 연차 현황: "
        f"총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
    )


@tool
@register_tool(effect=ToolEffect.READ)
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
    lines += [f"  - {m['시간']} | {m['제목']} | {m['장소']}" for m in meetings]
    return "\n".join(lines)


@tool
@register_tool(effect=ToolEffect.WRITE, retryable=False)
def book_meeting_room(room_name: str, time_slot: str, organizer: str, title: str) -> str:
    """회의실을 예약합니다. (쓰기 — 사이드 이펙트 발생)

    참석자 일정과 회의실 빈자리를 확인한 뒤에만 호출해야 합니다.
    time_slot은 "14:00-15:00" 형식으로 입력합니다.
    예: book_meeting_room("회의실 A", "14:00-15:00", "박민수", "주간 회의")
    """
    # 멱등성 키는 업무를 식별하는 값으로 만든다. 난수를 쓰면 재시도마다
    # 다른 키가 생겨 중복 예약을 막지 못한다
    key = f"booking-{room_name}-{time_slot}-{organizer}"
    if key in _PROCESSED_BOOKINGS:
        return _PROCESSED_BOOKINGS[key]

    if room_name not in MEETING_ROOMS:
        return f"'{room_name}'은 존재하지 않는 회의실입니다."

    for r in ROOM_RESERVATIONS.get(room_name, []):
        if r["시간"] == time_slot:
            return f"'{room_name}'의 {time_slot}은 이미 '{r['예약자']}'님이 예약했습니다."

    ROOM_RESERVATIONS.setdefault(room_name, []).append(
        {"시간": time_slot, "예약자": organizer, "제목": title}
    )
    info = MEETING_ROOMS[room_name]
    result = (
        f"예약 완료! {room_name} ({time_slot})\n"
        f"  예약자: {organizer} / 회의: {title}\n"
        f"  수용 인원: {info['수용인원']}명 / 장비: {', '.join(info['장비'])}"
    )
    _PROCESSED_BOOKINGS[key] = result
    return result


@tool
@register_tool(effect=ToolEffect.READ)
def get_salary_info(employee_name: str) -> str:
    """직원의 급여 정보를 조회합니다. (HR 관리자 전용)

    민감 정보이므로 hr_admin 역할만 호출할 수 있습니다.
    employee_name에는 직원 이름을 입력합니다.
    """
    if employee_name not in LEAVE_BALANCE:
        return f"'{employee_name}'님의 정보를 찾을 수 없습니다."
    return f"{employee_name}님의 급여 정보는 HR 시스템에서 직접 확인해 주세요."


# 기본 도구 묶음 — 역할 필터링 전의 전체 목록
ALL_TOOLS = [
    search_company_policy,
    check_leave_balance,
    get_meeting_schedule,
    book_meeting_room,
    get_salary_info,
]
