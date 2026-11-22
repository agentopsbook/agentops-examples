"""성숙도 모델 (12.4절).

이 책이 다룬 것들을 한 번에 다 갖출 수는 없다. 순서가 있고, 앞 단계를
건너뛰면 뒤 단계가 작동하지 않는다. 관측이 없는데 테스트를 자동화해도
실패의 원인을 찾을 수 없고, 테스트가 없는데 개선 루프를 돌려도 좋아졌는지
알 수 없다.
"""

MATURITY_MODEL = {
    0: {
        "name": "개발만",
        "description": "에이전트는 동작하지만 관측·테스트·보안 장치가 없다",
        "criteria": ["에이전트 구현 완료", "프로덕션 배포 전"],
        "next_step": "실행 기록을 남기고 관측 플랫폼에 연결한다",
    },
    1: {
        "name": "관측 가능",
        "description": "트레이스를 수집하고 비용·지연 지표를 볼 수 있다",
        "criteria": ["트레이스 수집 중", "비용·지연 기본 지표 확인 가능"],
        "next_step": "시나리오·회귀 테스트를 CI에 연결한다",
    },
    2: {
        "name": "테스트 가능",
        "description": "회귀 테스트가 변경마다 자동으로 돌아간다",
        "criteria": ["골든 데이터 세트 10건 이상", "변경마다 회귀 테스트 실행"],
        "next_step": "평가 결과를 데이터 세트로 되돌리는 루프를 만든다",
    },
    3: {
        "name": "지속 개선",
        "description": "평가와 개선이 한 루프로 돌고, 버전을 비교해 배포한다",
        "criteria": ["운영 중 자동 평가 가동", "주기적 지표 보고", "점진 배포 체계"],
        "next_step": "감사 로그와 승인 절차로 책임 소재를 명확히 한다",
    },
    4: {
        "name": "거버넌스",
        "description": "목표 수준, 당직 체계, 감사 로그, 승인 절차가 모두 있다",
        "criteria": [
            "SLO 정의와 자동 알림",
            "사후 분석 문화",
            "감사 로그 무결성 검증",
            "승인 절차 운영",
        ],
        "next_step": "여기까지 왔다면 운영 체계가 자리 잡은 상태다",
    },
}

# 자가 진단 질문. 앞 단계가 충족되지 않으면 뒤 단계는 세지 않는다
CHECKLIST = {
    "trace_collecting": "모든 실행의 트레이스가 수집되고 있는가",
    "ci_test_automated": "변경마다 회귀 테스트가 자동으로 실행되는가",
    "flywheel_running": "평가 결과가 데이터 세트로 되돌아오는가",
    "slo_defined": "성공률·지연·비용에 목표 수준이 정의되어 있는가",
    "audit_log_enabled": "감사 로그가 남고 무결성을 검증할 수 있는가",
}


def assess_maturity(answers: dict[str, bool]) -> int:
    """자가 진단 답변으로 현재 단계를 판정한다.

    단계를 건너뛸 수 없도록 순서대로 올린다. 감사 로그만 있고 관측이
    없는 상태는 4단계가 아니다.
    """
    level = 0
    if answers.get("trace_collecting"):
        level = 1
    if level == 1 and answers.get("ci_test_automated"):
        level = 2
    if level == 2 and answers.get("flywheel_running"):
        level = 3
    if level == 3 and answers.get("slo_defined") and answers.get("audit_log_enabled"):
        level = 4
    return level


def describe_level(level: int) -> dict:
    """해당 단계의 설명과 다음 할 일을 돌려준다."""
    return MATURITY_MODEL[max(0, min(4, level))]
