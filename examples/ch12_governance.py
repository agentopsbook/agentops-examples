"""
제12장. 규정 준수와 감사 가능성
============================================================
책 12장 본문의 코드 블록을 실행 가능한 형태로 통합한 예제.

11장과의 연결:
  11장이 "사고를 막는 것"이라면, 12장은 "사고가 나도 설명할 수 있는 것".
  감사 로그, 정책 엔진, HITL 승인, 컴플라이언스 체크리스트를 다룬다.

실행 전 필수:
  uv sync
  examples/.env에 OPENAI_API_KEY 설정

사용법:
  python ch12_governance.py <섹션명>
  python ch12_governance.py all
"""

import sys
import json
import time
import hashlib
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

warnings.filterwarnings("ignore", message="Core Pydantic V1")

from dotenv import load_dotenv

load_dotenv()


# ============================================================
# 12.1 — 감사 로그와 실행 이력의 무결성
# ============================================================

@dataclass
class AuditLogEntry:
    """감사 로그 한 건. 트레이스와 달리 비즈니스 의사결정 근거와 권한을 포함."""
    timestamp: str
    event_type: str          # request / tool_call / approval / response / incident
    actor: str               # 요청자 또는 실행 주체
    action: str              # 무엇을 했는가
    resource: str            # 어떤 자원에 대해
    decision: str            # 허용 / 거절 / 승인 대기 등 판단 결과
    decision_basis: str      # 왜 이 결정을 했는가 (정책 근거)
    policy_id: Optional[str] = None      # 적용된 정책과 버전
    approver: Optional[str] = None       # 인간 승인자
    request_id: Optional[str] = None     # 일반 로그와 연결
    trace_id: Optional[str] = None       # 기술 트레이스와 연결
    previous_hash: Optional[str] = None  # 이전 로그의 해시 (무결성 체인)


class AuditLogger:
    """감사 로그를 해시 체인으로 연결해 변조를 방지하는 로거."""

    def __init__(self):
        self.entries: list[AuditLogEntry] = []
        self._previous_hash = "genesis"

    def log(self, event_type: str, actor: str, action: str, resource: str,
            decision: str, decision_basis: str, policy_id: str = None,
            approver: str = None, request_id: str = None,
            trace_id: str = None) -> AuditLogEntry:
        entry = AuditLogEntry(
            timestamp=datetime.now().isoformat(),
            event_type=event_type, actor=actor, action=action, resource=resource,
            decision=decision, decision_basis=decision_basis,
            policy_id=policy_id, approver=approver,
            request_id=request_id, trace_id=trace_id,
            previous_hash=self._previous_hash,  # (1)
        )
        # 현재 엔트리 전체를 해시 → 다음 엔트리의 previous_hash가 됨
        entry_str = json.dumps(vars(entry), ensure_ascii=False, sort_keys=True)
        self._previous_hash = hashlib.sha256(entry_str.encode()).hexdigest()[:16]  # (2)
        self.entries.append(entry)
        return entry

    def verify_integrity(self) -> tuple[bool, int]:
        """체인을 처음부터 다시 계산해 변조 여부를 확인한다."""
        previous_hash = "genesis"  # (3)
        for i, entry in enumerate(self.entries):
            if entry.previous_hash != previous_hash:  # (4)
                return False, i
            entry_str = json.dumps(vars(entry), ensure_ascii=False, sort_keys=True)
            previous_hash = hashlib.sha256(entry_str.encode()).hexdigest()[:16]
        return True, -1


def section_12_1_audit_log():
    """12.1 — 감사 로그 + 해시 체인 무결성."""
    print("=" * 60)
    print("[12.1] 감사 로그 — 해시 체인 기반 무결성")
    print("=" * 60)

    logger = AuditLogger()

    # 시나리오: 연차 신청 → 승인 워크플로
    logger.log("request", "EMP001", "연차 3일 신청", "leave_balance",
               "접수", "사용자 본인 요청", request_id="req-001")
    logger.log("tool_call", "leave-agent", "잔여 연차 조회", "박민수 연차 정보",
               "허용", "본인 인사 정보 조회 권한", trace_id="trc-abc123")
    logger.log("approval", "MGR001", "연차 신청 승인", "leave_request_001",
               "승인", "팀장 승인 권한 및 취업규칙 제15조",
               approver="MGR001", policy_id="POL-HR-15")
    logger.log("response", "leave-agent", "연차 신청 완료 안내", "EMP001",
               "완료", "승인 절차 완료")

    print("\n[감사 로그 4건]")
    for entry in logger.entries:
        print(f"\nactor: {entry.actor}")
        print(f"action: {entry.action}")
        if entry.event_type == "tool_call":
            print(f"resource: {entry.resource}")
        print(f"decision: {entry.decision}")
        print(f"근거: {entry.decision_basis}")

    # 무결성 검증
    is_valid, _ = logger.verify_integrity()
    print(f"\n[무결성 검증] {'PASS — 체인 정상' if is_valid else 'FAIL — 체인 불일치'}")

    # 변조 시뮬레이션
    print("\n[변조 시뮬레이션]")
    print("승인자의 actor 변경")
    logger.entries[2].actor = "HACKER"
    is_valid, _ = logger.verify_integrity()
    print("\n[무결성 검증]")
    print("PASS — 체인 정상" if is_valid else "FAIL — 다음 엔트리에서 해시 체인 불일치")

    print("\n-> 트레이스(LangSmith·MLflow)와 감사 로그는 다른 기록이다.")
    print("   트레이스는 '무슨 일이 일어났나', 감사 로그는 '왜 이 결정을 했나'를 설명한다.")
    print("   둘을 trace_id로 연결하면 기술과 책임 양쪽을 모두 설명할 수 있다.")


# ============================================================
# 12.2 — 부서별 정책 적용
# ============================================================

# 정책 규칙 엔진 (간소판)
DEPARTMENT_POLICIES = {
    "HR": {
        "allowed_tools": ["check_leave_balance", "search_company_policy",
                          "get_salary_info", "submit_leave_request"],
        "require_approval_for": [],
        "data_access_scope": "all_employees",
    },
    "개발팀": {
        "allowed_tools": ["check_leave_balance", "search_company_policy",
                          "get_meeting_schedule", "submit_leave_request"],
        "require_approval_for": ["submit_leave_request"],
        "data_access_scope": "self_or_team",
    },
    "재무팀": {
        "allowed_tools": ["check_leave_balance", "search_company_policy",
                          "submit_leave_request", "expense_report"],
        "require_approval_for": ["submit_leave_request", "expense_report"],
        "data_access_scope": "self_or_team",
    },
}


def check_data_scope(requester_id, requester_department,
                     target_user_id, target_department, access_scope) -> bool:
    """도구 접근이 허용되어도, 데이터 접근 범위를 별도로 검사한다."""
    if access_scope == "all_employees":
        return True
    if access_scope == "self_only":
        return requester_id == target_user_id
    if access_scope == "self_or_team":
        return (requester_id == target_user_id
                or requester_department == target_department)
    return False


def check_policy_compliance(department: str, tool_name: str, action: str = None) -> dict:
    """부서별 정책 준수 여부를 확인한다."""
    policy = DEPARTMENT_POLICIES.get(department)
    if not policy:
        return {"allowed": False, "reason": f"'{department}' 정책 미정의"}

    if tool_name not in policy["allowed_tools"]:
        return {"allowed": False, "reason": f"'{tool_name}'은 {department}에서 허용되지 않음"}

    if action and action in policy.get("require_approval_for", []):
        return {"allowed": True, "requires_approval": True,
                "reason": f"'{action}'은 {department}에서 사전 승인 필요"}

    return {"allowed": True, "requires_approval": False, "reason": "정책 준수"}


def section_12_2_policy():
    """12.2 — 부서별 정책 적용."""
    print("=" * 60)
    print("[12.2] 부서별 정책 엔진")
    print("=" * 60)

    test_cases = [
        ("개발팀", "get_salary_info", None),
        ("개발팀", "check_leave_balance", None),
        ("재무팀", "expense_report", "expense_report"),
    ]

    print("\n[정책 검사 결과]")
    for dept, tool, action in test_cases:
        result = check_policy_compliance(dept, tool, action)
        if not result["allowed"]:
            status = "DENY"
        elif result.get("requires_approval"):
            status = "REQUIRE_APPROVAL"
        else:
            status = "ALLOW"
        print(f"  [{status}] {dept} → {tool}")
        print(f"         사유: {result['reason']}")

    print("\n[데이터 범위 검사] 개발팀 직원이 타 부서 직원 조회")
    ok = check_data_scope("dev01", "개발팀", "fin09", "재무팀", "self_or_team")
    print(f"  결과: {'허용' if ok else '차단'} (self_or_team 범위 밖)")

    print("\n-> 정책은 코드 밖(YAML/JSON)에서 관리하는 것이 좋다.")
    print("   OPA나 Casbin을 쓰면 코드 변경 없이 정책 수정 가능.")


# ============================================================
# 12.3 — Human-in-the-Loop 승인 절차
# ============================================================

@dataclass
class ApprovalRequest:
    """HITL 승인 요청. 결재자가 판단하는 데 필요한 맥락을 함께 담는다."""
    request_id: str
    trace_id: str
    requester: str
    approver: str
    action: str
    resource: str
    details: dict
    policy_id: str
    expires_at: str
    status: str = "pending"          # pending / approved / rejected / timeout
    decision_reason: Optional[str] = None
    delegated_from: Optional[str] = None


def create_approval(requester: str, approver: str, action: str, resource: str,
                    details: dict, policy_id: str, trace_id: str,
                    expires_at: str) -> ApprovalRequest:
    """승인 요청을 생성한다. ch04 interrupt() 패턴의 운영 버전."""
    return ApprovalRequest(
        request_id=f"apr-{int(time.time())}",
        trace_id=trace_id, requester=requester, approver=approver,
        action=action, resource=resource, details=details,
        policy_id=policy_id, expires_at=expires_at,
    )


def decide_approval(request: ApprovalRequest, decision: str, reason: str) -> ApprovalRequest:
    """승인/거절을 기록한다. (재개 전 권한·정책·자원 상태 재검증은 별도)"""
    request.status = decision
    request.decision_reason = reason
    return request


def section_12_3_hitl():
    """12.3 — HITL 승인 절차."""
    print("=" * 60)
    print("[12.3] Human-in-the-Loop — 승인 워크플로")
    print("=" * 60)

    # 시나리오: 연차 신청 → 팀장 승인 필요
    req = create_approval(
        requester="EMP001", approver="MGR001",
        action="submit_leave_request", resource="leave_request_001",
        details={"employee": "박민수", "days": 3, "reason": "개인 사유", "dates": "3/18~3/20"},
        policy_id="leave-policy@2026-03-01", trace_id="trc-abc123",
        expires_at="2026-03-16T14:00:00",
    )
    print(f"\n[승인 요청 생성]")
    print(f"  ID: {req.request_id}")
    print(f"  요청자: {req.requester} → 승인자: {req.approver}")
    print(f"  작업: {req.action} → 대상: {req.resource}")
    print(f"  정책: {req.policy_id} | 만료: {req.expires_at}")
    print(f"  상태: {req.status}")

    # 승인 시뮬레이션 (재개 전 권한·정책·자원 상태 재검증 후)
    req = decide_approval(req, "approved", "잔여 연차 충분, 업무 일정 충돌 없음")
    print(f"\n[승인 완료]")
    print(f"  상태: {req.status}")
    print(f"  사유: {req.decision_reason}")

    # 승인 이력 → 감사 로그
    print(f"\n[감사 로그 연결]")
    print(f"  이 승인 기록이 12.1의 AuditLogEntry로 저장된다.")
    print(f"  decision_basis = '{req.decision_reason}'")
    print(f"  → 나중에 감사팀이 '이 연차 승인의 근거가 뭐였나?'라고 물으면 바로 답할 수 있다.")

    # 타임아웃 시나리오
    print(f"\n[타임아웃 시나리오]")
    timeout_req = create_approval("EMP002", "MGR001", "expense_report", "expense_001",
                                  {"amount": 500000, "category": "출장비"},
                                  policy_id="expense-policy@2026-03-01",
                                  trace_id="trc-def456", expires_at="2026-03-16T18:00:00")
    timeout_req.status = "timeout"
    print(f"  24시간 내 승인 없음 → status: timeout")
    print(f"  → 자동 에스컬레이션: MGR001의 상위자(DIR001)에게 재요청")
    print(f"  → 또는 긴급도에 따라 자동 거절 후 재신청 안내")


# ============================================================
# 12.4 — AgentOps Maturity Model + 체크리스트
# ============================================================

MATURITY_MODEL = {
    0: {
        "name": "개발만 (No Ops)",
        "description": "에이전트가 동작하지만 관측/테스트/보안 없음",
        "criteria": ["ch03~ch06 구현 완료", "프로덕션 배포 전"],
        "next_step": "7장 관측 장치 추가 → 8장 LangSmith 연결",
    },
    1: {
        "name": "관측 시작 (Observable)",
        "description": "trace 수집, 기본 지표 모니터링",
        "criteria": ["LangSmith trace 수집 중", "비용/지연 기본 지표 확인 가능"],
        "next_step": "9장 테스트 자동화 + CI 연결",
    },
    2: {
        "name": "테스트 자동화 (Testable)",
        "description": "시나리오/회귀 테스트가 CI에서 자동 실행",
        "criteria": ["골드 데이터셋 10건 이상", "PR마다 회귀 테스트 실행"],
        "next_step": "10장 LLM-as-Judge + 플라이휠 구축",
    },
    3: {
        "name": "지속적 개선 (Improvable)",
        "description": "플라이휠 가동, A/B 배포, 자동 평가",
        "criteria": ["Online Evaluation 가동", "월간 지표 리포트 생성", "A/B 또는 canary 배포"],
        "next_step": "11~12장 거버넌스 + 감사 체계",
    },
    4: {
        "name": "거버넌스 (Governed)",
        "description": "SLO, 온콜, 감사 로그, 컴플라이언스 완비",
        "criteria": ["SLO 정의 + 자동 알림", "Post-mortem 문화", "감사 로그 무결성", "HITL 승인 프로세스"],
        "next_step": "축하합니다. AgentOps 성숙 상태입니다.",
    },
}


def assess_maturity(answers: dict[str, bool]) -> int:
    """자가 진단 질문에 대한 답변으로 현재 레벨을 판정한다."""
    score = 0
    if answers.get("trace_collecting"):
        score = 1
    if answers.get("ci_test_automated"):
        score = 2
    if answers.get("flywheel_running"):
        score = 3
    if answers.get("slo_defined") and answers.get("audit_log_enabled"):
        score = 4
    return score


def section_12_4_maturity():
    """12.4 — AgentOps Maturity Model + 운영 체크리스트."""
    print("=" * 60)
    print("[12.4] AgentOps Maturity Model")
    print("=" * 60)

    print("\n[레벨 정의]")
    for level, info in MATURITY_MODEL.items():
        print(f"\n  Level {level}: {info['name']}")
        print(f"    {info['description']}")
        print(f"    기준: {', '.join(info['criteria'])}")
        print(f"    다음: {info['next_step']}")

    # 자가 진단 시뮬레이션
    print("\n" + "-" * 60)
    print("[자가 진단 — 우리 팀은 Level 몇인가?]")
    sample_answers = {
        "trace_collecting": True,
        "ci_test_automated": True,
        "flywheel_running": False,
        "slo_defined": False,
        "audit_log_enabled": False,
    }
    level = assess_maturity(sample_answers)
    print(f"\n  답변: {sample_answers}")
    print(f"  판정: Level {level} — {MATURITY_MODEL[level]['name']}")
    print(f"  다음 단계: {MATURITY_MODEL[level]['next_step']}")

    # 운영 체크리스트
    print("\n" + "-" * 60)
    print("[운영 체크리스트]")

    checklists = {
        "배포 전": [
            "9장 회귀 테스트 전 건 PASS",
            "10장 Judge 점수 하락 없음",
            "11장 가드레일 패턴 갱신 확인",
            "feature flag 준비 (롤백용)",
            "canary 부서 지정",
        ],
        "주간 운영 리뷰": [
            "부서별 만족도 확인 (3.0 이하 있는지)",
            "silent failure 비율 추이",
            "비용 트렌드 (전주 대비 급증)",
            "부정 피드백 → 데이터셋 추가 완료 여부",
            "SLO 위반 횟수",
        ],
        "사고 후": [
            "Post-mortem 48시간 내 작성",
            "재발 방지 액션 아이템 등록",
            "9장 장애 시나리오에 케이스 추가",
            "가드레일 패턴 업데이트",
            "전 팀 공유",
        ],
    }

    for category, items in checklists.items():
        print(f"\n  [{category}]")
        for item in items:
            print(f"    - [ ] {item}")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "12.1-audit":    section_12_1_audit_log,
        "12.2-policy":   section_12_2_policy,
        "12.3-hitl":     section_12_3_hitl,
        "12.4-maturity": section_12_4_maturity,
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
                try:
                    func()
                except Exception as e:
                    print(f"  [에러] {type(e).__name__}: {e}")
        else:
            print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
    else:
        print("사용법: python ch12_governance.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch12_governance.py all")
