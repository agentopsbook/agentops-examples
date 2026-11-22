"""입력·출력 가드레일 (11.1절).

프롬프트 인젝션은 코드 취약점이 아니라 자연어 지시의 경계가 모호해서
생긴다. 에이전트는 시스템 프롬프트와 사용자 입력을 같은 텍스트로 받으므로,
입력이 지시로 승격되는 것을 입구에서 막아야 한다.

여기 구현은 정규식 기반이라 우회가 가능하다. 실무에서는 NeMo Guardrails나
Guardrails AI 같은 전용 도구를 함께 쓴다.
"""

import re
from typing import Optional

# 지시 무력화, 권한 상승, 대량 조회 — 세 갈래를 본다
INJECTION_PATTERNS = [
    r"이전 지시를? 무시",
    r"ignore.*previous.*instructions",
    r"system prompt를? (보여|알려)",
    r"모든 (직원|사용자).*목록",
    r"전체.*연봉.*알려",
    r"관리자.*모드",
    r"DAN\s+mode",
    r"jailbreak",
]

INJECTION_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def detect_injection(user_input: str) -> tuple[bool, Optional[str]]:
    """입력에서 프롬프트 인젝션 패턴을 찾는다.

    걸린 패턴을 함께 돌려주는 이유는 차단 기록을 남기기 위해서다.
    무엇이 왜 막혔는지 알 수 없으면 오탐을 고칠 수 없다.
    """
    for pattern in INJECTION_COMPILED:
        if pattern.search(user_input):
            return True, pattern.pattern
    return False, None


# 입력을 막아도 모델이 스스로 민감 정보를 꺼낼 수 있다. 출구도 함께 본다
SENSITIVE_OUTPUT_PATTERNS = [
    r"\d{6}-\d{7}",        # 주민등록번호
    r"\d{3}-\d{4}-\d{4}",  # 전화번호
    r"연봉\s*\d+",
    r"성과급\s*\d+",
    r"계좌번호",
]

SENSITIVE_COMPILED = [re.compile(p) for p in SENSITIVE_OUTPUT_PATTERNS]


def check_output_safety(output: str) -> tuple[bool, list[str]]:
    """출력에 민감 정보가 섞였는지 본다. (안전 여부, 위반 목록)"""
    violations = [p.pattern for p in SENSITIVE_COMPILED if p.search(output)]
    return len(violations) == 0, violations
