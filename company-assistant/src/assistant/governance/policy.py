"""정책 엔진 (12.2절).

같은 도구라도 부서에 따라 허용 여부가 다르다. 이 판단을 프롬프트에 글로
써 두면 모델이 어기는 순간 막을 방법이 없다. 코드에서 거르고, 거른 근거를
감사 로그에 남긴다.
"""

DEPARTMENT_POLICIES = {
    "HR": {
        "allowed_tools": [
            "check_leave_balance",
            "search_company_policy",
            "get_salary_info",
            "submit_leave_request",
        ],
        "require_approval_for": [],
        "data_access_scope": "all_employees",
    },
    "개발팀": {
        "allowed_tools": [
            "check_leave_balance",
            "search_company_policy",
            "get_meeting_schedule",
            "book_meeting_room",
            "submit_leave_request",
        ],
        "require_approval_for": ["submit_leave_request"],
        "data_access_scope": "self_or_team",
    },
    "재무팀": {
        "allowed_tools": [
            "check_leave_balance",
            "search_company_policy",
            "submit_leave_request",
        ],
        "require_approval_for": ["submit_leave_request"],
        "data_access_scope": "self_or_team",
    },
}


def check_policy_compliance(department: str, tool_name: str, action: str | None = None) -> dict:
    """부서 정책에 맞는 호출인지 본다.

    정책이 없는 부서는 허용이 아니라 거절로 처리한다. 모르는 조직에
    기본 허용을 주면 권한 관리가 무너진다.
    """
    policy = DEPARTMENT_POLICIES.get(department)
    if policy is None:
        return {"allowed": False, "reason": f"'{department}' 정책이 정의되지 않음"}

    if tool_name not in policy["allowed_tools"]:
        return {
            "allowed": False,
            "reason": f"'{tool_name}'은 {department}에서 허용되지 않음",
        }

    if action and action in policy["require_approval_for"]:
        return {
            "allowed": True,
            "requires_approval": True,
            "reason": f"'{action}'은 {department}에서 사전 승인이 필요함",
        }

    return {"allowed": True, "requires_approval": False, "reason": "정책 준수"}


def check_data_scope(
    requester_id: str,
    requester_department: str,
    target_user_id: str,
    target_department: str,
    access_scope: str,
) -> bool:
    """도구 권한과 별개로, 누구의 데이터를 볼 수 있는지 본다.

    연차 조회 권한이 있다는 말과 남의 연차를 볼 수 있다는 말은 다르다.
    이 둘을 한 번에 처리하면 권한 경계가 흐려진다.
    """
    if access_scope == "all_employees":
        return True
    if access_scope == "self_only":
        return requester_id == target_user_id
    if access_scope == "self_or_team":
        return requester_id == target_user_id or requester_department == target_department
    return False
