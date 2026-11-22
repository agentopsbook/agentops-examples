"""개인정보 탐지와 마스킹 (11.3절).

에이전트는 사내 데이터를 외부 모델과 관측 플랫폼으로 흘려보낸다. 어떤
정보가 경계를 넘어가는지 모르는 상태가 가장 위험하다.

정규식은 형식이 정해진 정보(전화번호, 주민등록번호)에 강하고, 문맥으로만
식별되는 정보(이름과 급여의 조합)에 약하다. 그래서 두 단계로 나눈다.
실무에서는 Microsoft Presidio처럼 개체명 인식 기반 도구를 함께 쓴다.
"""

import json
import re

from langchain_core.messages import HumanMessage

PII_PATTERNS = {
    "주민번호": re.compile(r"\d{6}-\d{7}"),
    "전화번호": re.compile(r"01[016789]-\d{3,4}-\d{4}"),
    "계좌번호": re.compile(r"\d{3,4}-\d{2,4}-\d{4,6}"),  # 끝자리로 전화번호와 구분
    "이메일": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
}


def mask_pii(text: str) -> tuple[str, list[str]]:
    """형식이 정해진 개인정보를 가린다. (마스킹된 텍스트, 탐지 유형)"""
    detected = []
    masked = text
    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(masked):
            detected.append(pii_type)
            masked = pattern.sub(f"[{pii_type}]", masked)
    return masked, detected


PII_DETECTION_PROMPT = """다음 텍스트에서 개인 식별 정보(PII)를 찾아라.
PII 유형: 이름, 전화번호, 주민번호, 주소, 계좌번호, 급여/연봉, 생년월일

규칙:
- 특정 개인을 식별할 수 있는 정보만 PII로 분류
- "박민수님의 연차"에서 "박민수"는 PII (특정인 식별)
- "회의실 A"는 PII 아님 (장소명)
- 이름 + 급여가 함께 나오면 둘 다 PII

JSON 배열로 반환: [{{"text": "원문", "type": "유형", "reason": "판정 근거"}}]

텍스트:
{text}"""


def detect_pii(text: str, llm=None) -> dict:
    """정규식과 LLM을 이어 붙인 2단계 탐지.

    1단계는 비용이 들지 않으므로 모든 요청에 적용하고, 2단계는 필요한
    경로에만 붙인다. llm을 넘기지 않으면 1단계 결과만 돌려준다.
    """
    _, regex_found = mask_pii(text)

    llm_found = []
    if llm is not None:
        response = llm.invoke([HumanMessage(content=PII_DETECTION_PROMPT.format(text=text))])
        try:
            llm_found = json.loads(response.content)
        except (json.JSONDecodeError, TypeError):
            llm_found = []  # 형식이 깨지면 1단계 결과만 신뢰한다

    return {"regex_found": regex_found, "llm_found": llm_found}
