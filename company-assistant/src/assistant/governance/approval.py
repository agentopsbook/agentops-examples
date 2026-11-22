"""승인 절차 (12.3절).

4장의 interrupt()는 실행을 멈추는 장치였다. 운영에서는 멈춘 뒤가 더
중요하다. 누가 결재하는가, 언제까지 기다리는가, 답이 없으면 어떻게
되는가가 정해져 있어야 한다. 방치된 승인 요청은 장애와 같다.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from .policy import DEPARTMENT_POLICIES, check_policy_compliance


@dataclass
class ApprovalRequest:
    """승인 요청 한 건. 결재자가 판단하는 데 필요한 맥락을 함께 담는다."""

    request_id: str
    trace_id: str
    requester: str
    approver: str
    action: str
    resource: str
    policy_id: str
    expires_at: str
    details: dict = field(default_factory=dict)
    status: str = "pending"  # pending / approved / rejected / timeout
    decision_reason: Optional[str] = None
    delegated_from: Optional[str] = None  # 대리 결재 경로


def create_approval(
    requester: str,
    approver: str,
    action: str,
    resource: str,
    policy_id: str,
    trace_id: str,
    details: dict | None = None,
    ttl_hours: int = 24,
    seq: int = 1,
) -> ApprovalRequest:
    """승인 요청을 만든다.

    트레이스 식별자를 함께 담는 이유는, 결재자가 "무슨 맥락에서 올라온
    요청인가"를 되짚을 수 있어야 하기 때문이다.
    """
    return ApprovalRequest(
        request_id=f"apr-{seq:04d}",
        trace_id=trace_id,
        requester=requester,
        approver=approver,
        action=action,
        resource=resource,
        policy_id=policy_id,
        expires_at=(datetime.now() + timedelta(hours=ttl_hours)).isoformat(),
        details=details or {},
    )


def decide_approval(request: ApprovalRequest, decision: str, reason: str) -> ApprovalRequest:
    """승인이나 거절을 기록한다.

    기록만 할 뿐 실행하지 않는다. 승인 시점과 재개 시점 사이에 권한이
    바뀌거나 자원이 사라질 수 있어, 재개 직전에 정책을 다시 확인해야 한다.
    """
    request.status = decision
    request.decision_reason = reason
    return request


def expire_pending(request: ApprovalRequest, now: datetime | None = None) -> ApprovalRequest:
    """기한이 지난 요청을 만료로 돌린다.

    기본 동작은 자동 승인이 아니라 거절이다. 응답이 없는 것을 동의로
    해석하면 아무도 보지 않은 쓰기 작업이 실행된다.
    """
    if request.status != "pending":
        return request
    if (now or datetime.now()) >= datetime.fromisoformat(request.expires_at):
        request.status = "timeout"
        request.decision_reason = "기한 내 결재 없음 — 자동 거절"
    return request


def needs_approval(department: str, tool_name: str) -> bool:
    """정책에 따라 이 도구 호출이 승인을 거쳐야 하는지 본다."""
    result = check_policy_compliance(department, tool_name, action=tool_name)
    return bool(result.get("requires_approval"))


def resolve_approver(department: str, requester: str) -> str:
    """결재자를 정한다.

    실무에서는 조직도 API를 호출한다. 여기서는 부서 정책이 정의된
    조직은 부서장, 그 외는 HR 담당으로 단순화한다.
    """
    return f"{department}장" if department in DEPARTMENT_POLICIES else "HR담당"
