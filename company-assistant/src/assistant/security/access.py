"""접근 제어와 사용량 제한 (11.2절).

5장에서 역할별로 도구를 걸러 냈다면, 여기서는 그 위에 사용자 신원과
호출량 제한을 얹는다. 권한은 도구 목록에서 한 번, 실행 직전에 한 번
확인한다. 모델이 어떤 이유로든 권한 밖 도구를 지목할 수 있기 때문이다.
"""

from dataclasses import dataclass

from ..tools.base import TOOL_PERMISSIONS, Role


@dataclass
class User:
    """요청을 보낸 사용자. 권한 판단의 기준이 된다."""

    user_id: str
    name: str
    role: Role
    department: str
    tenant_id: str = "techstart"


def can_call(user: User, tool_name: str) -> bool:
    """실행 직전 권한 재확인.

    도구 목록 필터링만 믿으면, 프롬프트로 도구 이름을 유도하는 공격에
    무방비가 된다.
    """
    return user.role in TOOL_PERMISSIONS.get(tool_name, set())


# 분당 요청 수와 일일 토큰 — 오남용과 비용 폭주를 함께 막는다
RATE_LIMITS = {
    Role.EMPLOYEE: {"requests_per_minute": 10, "tokens_per_day": 50_000},
    Role.MANAGER: {"requests_per_minute": 20, "tokens_per_day": 100_000},
    Role.HR_ADMIN: {"requests_per_minute": 30, "tokens_per_day": 200_000},
}

# 부서 단위 월간 한도. 개인 제한만으로는 팀 전체의 과다 사용을 못 막는다
DEPARTMENT_QUOTAS = {
    "HR": {"monthly_tokens": 500_000, "alert_threshold": 0.8},
    "개발팀": {"monthly_tokens": 200_000, "alert_threshold": 0.8},
    "재무팀": {"monthly_tokens": 300_000, "alert_threshold": 0.8},
}


def check_rate_limit(user: User, used_this_minute: int = 0) -> dict:
    """분당 호출 한도를 확인한다.

    실무에서는 Redis INCR과 TTL로 카운터를 둔다. 여기서는 호출한 쪽이
    현재 사용량을 넘겨주는 형태로 계산만 한다.
    """
    limits = RATE_LIMITS.get(user.role, RATE_LIMITS[Role.EMPLOYEE])
    limit = limits["requests_per_minute"]
    return {
        "allowed": used_this_minute < limit,
        "limit": limit,
        "remaining": max(0, limit - used_this_minute),
    }


def check_department_quota(department: str, used_tokens: int) -> dict:
    """부서 월간 토큰 한도를 확인한다."""
    quota = DEPARTMENT_QUOTAS.get(department)
    if quota is None:
        return {"allowed": True, "ratio": 0.0, "alert": False}

    ratio = used_tokens / quota["monthly_tokens"]
    return {
        "allowed": ratio < 1.0,
        "ratio": round(ratio, 2),
        "alert": ratio >= quota["alert_threshold"],
    }
