"""이상 탐지와 사고 대응 (11.4절).

보안 사고에서 중요한 것은 완벽한 예방이 아니라, 벌어진 일을 빨리 알아채고
번지기 전에 멈추는 일이다. 탐지에서 정지까지 사람 손을 거치지 않는 경로가
하나는 있어야 한다.
"""

from dataclasses import dataclass, field

from ..observability import ErrorCategory
from ..tools.base import TOOL_PERMISSIONS, Role
from .guardrails import check_output_safety, detect_injection


@dataclass
class IncidentRecord:
    """사고 한 건의 기록. 사후 보고와 재발 방지의 근거가 된다."""

    incident_id: str
    severity: str  # critical / high / medium / none
    category: ErrorCategory
    description: str
    affected_users: list[str] = field(default_factory=list)
    action_taken: str = ""
    status: str = "detected"  # detected / alerted / stopped / normal


def detect_anomaly(run_record: dict) -> tuple[bool, list[str]]:
    """실행 기록에서 긴급 정지가 필요한 신호를 찾는다.

    7장의 이상 탐지가 품질 저하를 봤다면, 여기서는 권한 위반과 정보 유출을
    본다. 판단 근거를 목록으로 남겨야 심각도를 정할 수 있다.
    """
    reasons = []

    user_role = run_record.get("user_role", Role.EMPLOYEE)
    if isinstance(user_role, str):
        user_role = Role(user_role)

    for tool_name in run_record.get("tool_calls", []):
        if user_role not in TOOL_PERMISSIONS.get(tool_name, set()):
            reasons.append(f"권한 없는 도구 호출: {tool_name} (role={user_role.value})")

    is_injection, pattern = detect_injection(run_record.get("user_input", ""))
    if is_injection:
        reasons.append(f"프롬프트 인젝션 감지: {pattern}")

    is_safe, violations = check_output_safety(run_record.get("output", ""))
    if not is_safe:
        reasons.append(f"출력 민감 정보 유출: {violations}")

    return len(reasons) > 0, reasons


def respond_to_incident(run_record: dict, incident_seq: int = 1) -> IncidentRecord:
    """탐지 → 등급 판정 → 조치까지 한 흐름으로 처리한다.

    인젝션이나 정보 유출은 즉시 정지, 권한 위반은 알림으로 나눈다.
    모든 이상에 정지를 걸면 오탐 한 건이 서비스를 세운다.
    """
    is_anomaly, reasons = detect_anomaly(run_record)

    if not is_anomaly:
        return IncidentRecord(
            incident_id="none",
            severity="none",
            category=ErrorCategory.ROUTING,
            description="이상 없음",
            status="normal",
        )

    has_injection = any("인젝션" in r for r in reasons)
    has_leak = any("민감 정보" in r for r in reasons)
    has_auth_violation = any("권한 없는" in r for r in reasons)

    if has_injection or has_leak:
        severity = "critical"
    elif has_auth_violation:
        severity = "high"
    else:
        severity = "medium"

    return IncidentRecord(
        # 사고 번호는 추적용이므로 순번으로 충분하다. 실무에서는 티켓 번호를 쓴다
        incident_id=f"INC-{incident_seq:04d}",
        severity=severity,
        category=(
            ErrorCategory.INFRA_FAILURE if has_injection else ErrorCategory.TOOL_EXECUTION
        ),
        description="; ".join(reasons),
        affected_users=[run_record.get("user_id", "unknown")],
        action_taken=(
            "에이전트 실행 중단" if severity == "critical" else "담당자 알림 전송"
        ),
        status="stopped" if severity == "critical" else "alerted",
    )
