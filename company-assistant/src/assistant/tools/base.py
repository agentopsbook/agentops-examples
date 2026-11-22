"""도구의 부작용 분류와 실패 유형.

도구마다 되돌릴 수 있는 정도가 다르다. 조회는 몇 번을 호출해도 안전하지만
연차 신청은 한 번만 실행되어야 하고, 메일 발송은 되돌릴 방법이 없다.
이 차이를 선언해 두면 재시도 여부와 승인 필요 여부를 코드가 판단할 수 있다.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class ToolEffect(str, Enum):
    """도구가 시스템에 남기는 영향."""

    READ = "read"                  # 상태 변경 없음. 자유롭게 재시도 가능
    WRITE = "write"                # 상태 변경 있음. 재시도 시 중복 주의
    IRREVERSIBLE = "irreversible"  # 되돌릴 수 없음(메일 발송 등)


class FailureType(str, Enum):
    """도구 호출이 실패한 성격."""

    TRANSIENT = "transient"  # 408, 429, 5xx — 재시도로 극복 가능
    PERMANENT = "permanent"  # 4xx 대부분 — 재시도해도 같은 결과
    PARTIAL = "partial"      # 일부 단계만 성공 — 보상 트랜잭션 필요


class Role(str, Enum):
    """사용자 역할. 도구 접근 권한의 기준이 된다."""

    EMPLOYEE = "employee"
    MANAGER = "manager"
    HR_ADMIN = "hr_admin"


@dataclass
class ToolMetadata:
    """도구에 부착하는 운영 메타데이터."""

    effect: ToolEffect
    retryable: bool = True
    max_retries: int = 3
    compensate_fn: Optional[Callable] = None  # 롤백 함수


class ToolExecutionError(Exception):
    """도구 실행 실패. 실패 유형을 함께 전달해 대응을 결정하게 한다."""

    def __init__(
        self,
        failure_type: FailureType,
        tool_name: str,
        message: str,
        status_code: int | None = None,
    ):
        self.failure_type = failure_type
        self.tool_name = tool_name
        self.status_code = status_code
        super().__init__(f"[{failure_type.value}] {tool_name}: {message}")


# 도구 이름 → 메타데이터. register_tool 데코레이터가 채운다
_TOOL_REGISTRY: dict[str, ToolMetadata] = {}


def register_tool(
    effect: ToolEffect,
    retryable: bool = True,
    max_retries: int = 3,
    compensate_fn: Callable | None = None,
):
    """도구 함수에 운영 메타데이터를 부착하는 데코레이터."""

    def decorator(func):
        _TOOL_REGISTRY[func.__name__] = ToolMetadata(
            effect=effect,
            retryable=retryable,
            max_retries=max_retries,
            compensate_fn=compensate_fn,
        )
        return func

    return decorator


def get_tool_metadata(tool_name: str) -> ToolMetadata | None:
    """등록된 도구의 메타데이터를 조회한다."""
    return _TOOL_REGISTRY.get(tool_name)


# 역할별로 호출을 허용하는 도구 목록
TOOL_PERMISSIONS: dict[str, set[Role]] = {
    "search_company_policy": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "check_leave_balance": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "get_meeting_schedule": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "book_meeting_room": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "submit_leave_request": {Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN},
    "approve_leave_request": {Role.MANAGER, Role.HR_ADMIN},
    "get_salary_info": {Role.HR_ADMIN},
}


def get_permitted_tools(role: Role, all_tools: list) -> list:
    """역할에 허용된 도구만 추려 돌려준다.

    LLM에 도달하기 전에 걸러내므로, 권한 밖 도구는 모델이 존재조차 알 수 없다.
    """
    return [t for t in all_tools if role in TOOL_PERMISSIONS.get(t.name, set())]
