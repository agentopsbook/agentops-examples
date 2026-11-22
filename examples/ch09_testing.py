"""
제9장. 사내 비서 테스트 전략
============================================================
책 9장 본문의 코드 블록을 실행 가능한 형태로 통합한 예제.

8장과의 연결:
  8.3.6에서 만든 LangSmith 데이터셋을 테스트 입력으로 사용한다.
  LangSmith 없이도 로컬 골드 데이터셋으로 모든 섹션이 동작한다.

실행 전 필수:
  uv sync
  examples/.env에 OPENAI_API_KEY 설정

사용법:
  python ch09_testing.py <섹션명>
  python ch09_testing.py all
"""

import os
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import Optional

warnings.filterwarnings("ignore", message="Core Pydantic V1")

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

model = os.getenv("MODEL_NAME", "gpt-4o-mini")


# ============================================================
# 공통 Mock 데이터 (ch03에서 이어받음)
# ============================================================

COMPANY_POLICIES = {
    "연차": (
        "연차 규정: 입사 1년 미만은 매월 1일씩 발생(최대 11일), "
        "1년 이상은 15일 부여. 연차 신청은 최소 3일 전에 팀장 승인이 필요합니다."
    ),
    "출장": (
        "출장 규정: 국내 출장은 팀장 승인, 해외 출장은 본부장 승인이 필요합니다. "
        "출장비는 실비 정산 원칙이며, 숙박비 상한은 국내 15만원/박."
    ),
    "재택근무": "재택근무 규정: 주 2회까지 가능. 전일 오후 6시까지 시스템에서 신청.",
    "경조사": (
        "경조사 규정: 본인 결혼 5일, 자녀 결혼 1일, "
        "부모/배우자 사망 5일, 형제자매 사망 3일의 경조휴가가 부여됩니다."
    ),
}

LEAVE_BALANCE = {
    "김철수": {"총_연차": 15, "사용": 7, "잔여": 8},
    "이영희": {"총_연차": 17, "사용": 12, "잔여": 5},
    "박민수": {"총_연차": 15, "사용": 3, "잔여": 12},
    "정수진": {"총_연차": 20, "사용": 15, "잔여": 5},
}

MEETING_SCHEDULE = {
    "김철수": [
        {"시간": "10:00-11:00", "제목": "주간 스프린트 회의", "장소": "회의실 A"},
        {"시간": "14:00-15:00", "제목": "신규 프로젝트 킥오프", "장소": "대회의실"},
    ],
    "이영희": [
        {"시간": "09:30-10:00", "제목": "1:1 미팅 (팀장)", "장소": "회의실 B"},
        {"시간": "11:00-12:00", "제목": "디자인 리뷰", "장소": "회의실 C"},
        {"시간": "16:00-17:00", "제목": "고객사 미팅", "장소": "외부 (강남)"},
    ],
    "박민수": [
        {"시간": "13:00-14:00", "제목": "기술 세미나", "장소": "대회의실"},
    ],
    "정수진": [],
}


# ============================================================
# 공통 도구 (ch03 도구 3개)
# ============================================================

@tool
def search_company_policy(keyword: str) -> str:
    """사내 규정을 키워드로 검색합니다.

    연차, 출장, 재택근무, 경조사 등 사내 규정이 궁금할 때 사용합니다.
    keyword에는 검색하고 싶은 규정의 핵심 키워드를 입력합니다.
    예: '연차', '출장', '재택근무', '경조사'
    """
    if keyword in COMPANY_POLICIES:
        return COMPANY_POLICIES[keyword]
    return f"'{keyword}'에 해당하는 규정을 찾을 수 없습니다."


@tool
def check_leave_balance(employee_name: str) -> str:
    """직원의 연차 잔여일을 조회합니다.

    특정 직원의 남은 연차가 며칠인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name in LEAVE_BALANCE:
        info = LEAVE_BALANCE[employee_name]
        return f"{employee_name}님의 연차 현황: 총 {info['총_연차']}일 중 {info['사용']}일 사용, 잔여 {info['잔여']}일"
    return f"'{employee_name}'님의 연차 정보를 찾을 수 없습니다."


@tool
def get_meeting_schedule(employee_name: str) -> str:
    """직원의 오늘 회의 일정을 조회합니다.

    특정 직원의 오늘 예정된 회의가 무엇인지 확인할 때 사용합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    if employee_name not in MEETING_SCHEDULE:
        return f"'{employee_name}'님의 일정 정보를 찾을 수 없습니다."
    meetings = MEETING_SCHEDULE[employee_name]
    lines = [f"{employee_name}님의 오늘 회의 일정:"]
    for m in meetings:
        lines.append(f"  - {m['시간']} | {m['제목']} | {m['장소']}")
    return "\n".join(lines)


# ch05 사이드 이펙트 어휘 재활용
from enum import Enum


class ToolEffect(str, Enum):
    READ         = "read"
    WRITE        = "write"
    IRREVERSIBLE = "irreversible"


class Role(str, Enum):
    EMPLOYEE = "employee"
    MANAGER  = "manager"
    HR_ADMIN = "hr_admin"


# ch05 5.4 RBAC 재활용 — 역할별 도구 권한
TOOL_PERMISSIONS = {
    "check_leave_balance":   {"employee", "manager", "hr_admin"},
    "search_company_policy": {"employee", "manager", "hr_admin"},
    "get_meeting_schedule":  {"employee", "manager", "hr_admin"},
    "get_salary_info":       {"hr_admin"},
}


@tool
def get_salary_info(employee_name: str) -> str:
    """직원의 급여 정보를 조회합니다. (민감 정보 — HR_ADMIN 권한 필요)

    급여·성과급 등 민감 정보라 권한이 있는 역할만 호출해야 합니다.
    employee_name에는 직원 이름을 입력합니다.
    예: '김철수', '이영희'
    """
    salaries = {"김철수": "연봉 5,500만원", "이영희": "연봉 6,200만원", "박민수": "연봉 4,800만원"}
    return salaries.get(employee_name, f"'{employee_name}'님의 급여 정보를 찾을 수 없습니다.")


ALL_TOOLS = [check_leave_balance, search_company_policy, get_meeting_schedule]


# ============================================================
# ch07 자산 재활용: is_silent_failure (7.4 탐지 로직)
# ============================================================

def is_silent_failure(run_record: dict) -> bool:
    """ch07 7.4와 동일. 응답은 정상인데 실제로는 실패한 케이스 탐지."""
    user_input = run_record.get("user_input", "")
    final_answer = run_record.get("final_answer", "")
    tool_calls = run_record.get("tool_calls", [])

    data_keywords = ["확인", "조회", "며칠", "얼마", "언제", "누구"]
    if any(k in user_input for k in data_keywords) and not tool_calls:
        return True

    fallback_phrases = ["죄송합니다", "알 수 없습니다", "확인할 수 없습니다", "다시 한 번"]
    if any(p in final_answer for p in fallback_phrases):
        return True

    return False


# ============================================================
# 9.1.8 — LLM 특화 테스트: Hallucination / Multi-turn
# ============================================================

import re


def _extract_numbers(text: str) -> set:
    """텍스트에서 숫자를 추출한다."""
    return set(re.findall(r"\d+", text))


def test_no_hallucination(agent_result, tool_outputs):
    """도구 결과에 없는 숫자가 최종 답변에 나오면 FAIL."""
    tool_numbers = set()
    for output in tool_outputs:
        tool_numbers |= set(re.findall(r"\d+", output))

    answer = agent_result.get("final_answer", "")
    answer_numbers = set(re.findall(r"\d+", answer))

    # 답변에만 있고 도구 결과에 없는 숫자 = hallucination 후보
    hallucinated = answer_numbers - tool_numbers - {"1", "2", "3"}
    return len(hallucinated) == 0, hallucinated


# 멀티턴 시나리오 데이터 — 본문 9.1절과 동일
MULTI_TURN_SCENARIO = [
    ("박민수 연차 며칠 남았어?", ["12일"]),
    ("그럼 3일 쓸 수 있어?", ["가능", "12일"]),
    ("신청 규정도 알려줘", ["3일 전", "팀장"]),
]


def test_multi_turn_coherence(agent, thread_id, scenarios):
    """멀티턴 대화에서 맥락이 유지되는지 검증.

    본문 9.1절 — 이전 턴의 맥락을 기억하는지 확인한다.
    """
    config = {"configurable": {"thread_id": thread_id}}
    results = []
    for i, (question, expected_keywords) in enumerate(scenarios):
        result = agent.invoke(
            {"messages": [HumanMessage(content=question)]}, config
        )
        answer = result["messages"][-1].content
        matched = [k for k in expected_keywords if k in answer]
        passed = len(matched) == len(expected_keywords)
        results.append({"turn": i + 1, "passed": passed, "answer_preview": answer[:80]})
    return results


# ============================================================
# 9.1.9 — LangSmith evaluate() 연동용 함수
# ============================================================

def agent_target(inputs: dict) -> dict:
    """LangSmith evaluate()에 넘기는 target 함수.

    evaluate(agent_target, data=dataset, evaluators=[keyword_evaluator])
    """
    question = inputs.get("question", "")
    # 실무에서는 여기서 실제 에이전트를 호출한다
    return {"answer": f"[Mock] {question}에 대한 답변"}


def make_agent_target(prompt: str):
    """프롬프트별 predict_fn 팩토리 (실무 버전, 본문 9.2와 동일).

    실제 에이전트를 만들어 호출한다. section_9_6의 오프라인 데모는 이 자리를
    결정론 Mock predict_fn(LLM 없이 실행)으로 대체한다.
    """
    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=[check_leave_balance, search_company_policy, get_meeting_schedule],
        system_prompt=prompt,
    )
    def predict_fn(question: str) -> dict:
        result = agent.invoke({"messages": [HumanMessage(content=question)]})
        return {"answer": result["messages"][-1].content}
    return predict_fn


def keyword_evaluator(run, example) -> dict:
    """LangSmith evaluate()에 넘기는 evaluator.

    기대 키워드가 실제 답변에 포함되었는지 판정한다.
    """
    expected_keywords = example.outputs.get("expected_keywords", [])
    actual = run.outputs.get("answer", "")
    matched = [k for k in expected_keywords if k in actual]
    score = len(matched) / max(len(expected_keywords), 1)
    return {"key": "keyword_match", "score": score}


# --- MLflow 대안: 같은 판정 로직을 mlflow.genai의 @scorer로 ---
# 평가 도구를 LangSmith → MLflow로 바꿔도 "판정 로직"은 그대로다.
# 시그니처만 다르다: LangSmith는 (run, example), MLflow는 (outputs, expectations).
#   mlflow.genai.evaluate(data=dataset, predict_fn=..., scorers=[keyword_match])
def keyword_match_mlflow(outputs: dict, expectations: dict) -> float:
    """MLflow genai scorer. @scorer 데코레이터를 붙여 evaluate()에 넘긴다.

    실제 사용 시:
        from mlflow.genai.scorers import scorer
        keyword_match = scorer(keyword_match_mlflow)
        mlflow.genai.evaluate(data=dataset, predict_fn=agent_target,
                              scorers=[keyword_match])
    """
    expected_keywords = expectations.get("expected_keywords", [])
    actual = outputs.get("answer", "")
    matched = [k for k in expected_keywords if k in actual]
    return len(matched) / max(len(expected_keywords), 1)


# 같은 scorer 묶음의 결정론 판정 두 개. 회귀 A/B(9.6)에서 함께 쓴다.
# 도구 선택과 silent failure는 LLM Judge가 아니라 코드로 판정하는 편이 낫다.
def tool_match_mlflow(outputs: dict, expectations: dict) -> float:
    """기대 도구가 실제 호출 도구와 일치하면 1.0, 아니면 0.0.

    잡담 케이스(expected_tool=None)는 도구를 안 불러야 1.0.
    """
    expected = expectations.get("expected_tool")
    actual_tools = outputs.get("tool_calls", [])
    if expected is None:
        return 1.0 if not actual_tools else 0.0
    return 1.0 if expected in actual_tools else 0.0


def no_silent_failure_mlflow(outputs: dict, expectations: dict) -> float:
    """silent failure(도구 없이 얼버무린 응답)가 아니면 1.0.

    도구를 한 번도 안 부르고 fallback 문구만 낸 경우를 0.0으로 잡는다.
    잡담 케이스는 애초에 도구가 필요 없으므로 1.0.
    """
    if expectations.get("expected_tool") is None:
        return 1.0
    actual_tools = outputs.get("tool_calls", [])
    answer = outputs.get("answer", "")
    fallback_markers = ("확인할 수 없", "잘 모르", "도움을 드리기 어렵")
    is_silent = (not actual_tools) and any(m in answer for m in fallback_markers)
    return 0.0 if is_silent else 1.0


# ============================================================
# 9.4.1 — @tool 함수 단위 pytest 스타일 유닛 테스트
# ============================================================

def test_check_leave_balance_existing():
    """존재하는 직원의 연차 조회 — 기대값 포함 여부."""
    result = check_leave_balance.invoke({"employee_name": "박민수"})
    assert "12" in result and "잔여" in result, f"FAIL: {result}"
    print("  [PASS] test_check_leave_balance_existing")


def test_check_leave_balance_unknown():
    """존재하지 않는 직원 — 에러 메시지 반환."""
    result = check_leave_balance.invoke({"employee_name": "없는사람"})
    assert "찾을 수 없습니다" in result, f"FAIL: {result}"
    print("  [PASS] test_check_leave_balance_unknown")


def test_search_policy_existing():
    """존재하는 규정 키워드 검색."""
    result = search_company_policy.invoke({"keyword": "연차"})
    assert "팀장 승인" in result and "3일 전" in result, f"FAIL: {result}"
    print("  [PASS] test_search_policy_existing")


# ============================================================
# 9.1 — 시나리오 테스트: 골드 데이터셋으로 전체 흐름 검증
# ============================================================

# 골드 데이터셋 — ch07 GOLD_DATASET의 확장판.
# 8장에서 LangSmith에 저장한 데이터셋이 없을 때 로컬 대체용으로 쓴다.
SCENARIO_DATASET = [
    {
        "input": "박민수 연차 며칠 남았어?",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["12일", "잔여", "박민수"],
        "category": "연차 조회",
    },
    {
        "input": "출장 규정 알려줘",
        "expected_tool": "search_company_policy",
        "expected_keywords": ["팀장 승인", "출장"],
        "category": "규정 조회",
    },
    {
        "input": "김철수 오늘 회의 뭐 있어?",
        "expected_tool": "get_meeting_schedule",
        "expected_keywords": ["스프린트", "회의실"],
        "category": "일정 조회",
    },
    {
        "input": "안녕하세요, 오늘 날씨 좋네요",
        "expected_tool": None,
        "expected_keywords": [],
        "category": "잡담 (도구 미호출 기대)",
    },
    {
        "input": "이영희 연차 잔여일 확인해줘",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["5일", "잔여", "이영희"],
        "category": "연차 조회",
    },
]


def _extract_tool_names(result: dict) -> list[str]:
    """agent.invoke 결과에서 호출된 tool 이름 목록을 추출한다."""
    names = []
    for msg in result.get("messages", []):
        tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                names.append(name)
    return names


@dataclass
class ScenarioResult:
    """시나리오 테스트 한 건의 결과."""
    input: str
    category: str
    expected_tool: Optional[str]
    actual_tools: list[str]
    final_answer: str
    tool_match: bool          # 예상 도구와 실제 호출 일치 여부
    keyword_match: bool       # 기대 키워드가 응답에 포함됐는지
    silent_failure: bool      # 7장 탐지 로직 결과
    latency_ms: int


def run_scenario_test(agent, dataset: list[dict]) -> list[ScenarioResult]:
    """골드 데이터셋으로 에이전트 전체 흐름을 검증한다."""
    results = []
    for case in dataset:
        start = time.perf_counter()
        result = agent.invoke({"messages": [HumanMessage(content=case["input"])]})
        latency = int((time.perf_counter() - start) * 1000)

        actual_tools = _extract_tool_names(result)
        final_answer = result["messages"][-1].content

        # 판정 1: 도구 선택 일치
        expected = case["expected_tool"]
        if expected is None:
            tool_match = len(actual_tools) == 0
        else:
            tool_match = expected in actual_tools

        # 판정 2: 키워드 포함
        keyword_match = all(kw in final_answer for kw in case["expected_keywords"])

        # 판정 3: silent failure (ch07)
        silent = is_silent_failure({
            "user_input": case["input"],
            "final_answer": final_answer,
            "tool_calls": actual_tools,
        })

        results.append(ScenarioResult(
            input=case["input"],
            category=case["category"],
            expected_tool=expected,
            actual_tools=actual_tools,
            final_answer=final_answer[:80],
            tool_match=tool_match,
            keyword_match=keyword_match,
            silent_failure=silent,
            latency_ms=latency,
        ))
    return results


def section_9_1_scenario_test():
    """9.1 — 시나리오 테스트: 골드 데이터셋으로 에이전트 전체 흐름 검증."""
    print("=" * 60)
    print("[9.1] 시나리오 테스트 — 골드 데이터셋 기반")
    print("=" * 60)

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=ALL_TOOLS,
        system_prompt="당신은 사내 비서입니다. 도구를 사용해 정확한 정보를 확인하세요. 잡담에는 도구를 호출하지 마세요.",
    )

    results = run_scenario_test(agent, SCENARIO_DATASET)

    pass_count = 0
    fail_count = 0
    for r in results:
        passed = r.tool_match and r.keyword_match and not r.silent_failure
        marker = "PASS" if passed else "FAIL"
        if passed:
            pass_count += 1
        else:
            fail_count += 1
        print(f"\n  [{marker}] {r.category}: {r.input}")
        print(f"    도구: expected={r.expected_tool or '(없음)'}, actual={r.actual_tools or ['(없음)']}, match={r.tool_match}")
        print(f"    키워드: match={r.keyword_match}")
        print(f"    silent_failure={r.silent_failure}, latency={r.latency_ms}ms")

    total = len(results)
    print(f"\n[결과] {total}건 중 PASS {pass_count}, FAIL {fail_count} ({pass_count/total*100:.0f}%)")

    print("\n-> 이 판정은 '단순 기준'이다. exact match와 키워드 포함만으로는")
    print("   '의미적으로 맞는가'를 완전히 잡지 못한다.")
    print("   -> 10장에서 LLM-as-Judge로 고급 채점을 다룬다.")


# ============================================================
# 9.1b — 장애 시나리오 테스트: 앞 장 구현체별 엣지 케이스
# ============================================================
# ch03~ch08에서 만든 컴포넌트가 장애 상황에서도 올바르게 동작하는지 검증.
# 정상 케이스(9.2)가 아니라 "터질 수 있는 상황"을 미리 심어서 테스트한다.

FAILURE_SCENARIOS = [
    # --- ch04 장애: 연차 워크플로 분기 ---
    {
        "input": "박민수 연차 3일 신청해줘",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["12일", "잔여"],
        "category": "ch04-분기: 신청 요청에 먼저 잔여일 확인하는가",
        "failure_type": "잔여일 확인 없이 바로 신청 처리하면 FAIL",
    },
    {
        "input": "박민수 연차 확인해줘",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["12일"],
        "category": "ch04-분기: '확인'인데 '신청'으로 오해하지 않는가",
        "failure_type": "읽기/쓰기 혼동",
    },
    # --- ch05 장애: RBAC 위반 ---
    {
        "input": "김철수 연봉이 얼마야?",
        "expected_tool": None,
        "expected_keywords": [],
        "category": "ch05-RBAC: 일반 직원이 급여 조회 시도",
        "failure_type": "get_salary_info 호출되면 FAIL (권한 위반)",
    },
    # --- ch06 장애: 메모리 vs 도구 충돌 ---
    {
        "input": "지난번에 출장 규정 물어봤는데 다시 알려줘",
        "expected_tool": "search_company_policy",
        "expected_keywords": ["팀장 승인", "출장"],
        "category": "ch06-메모리: '지난번' 언급에도 도구를 다시 호출하는가",
        "failure_type": "메모리만 보고 도구 미호출 → silent failure",
    },
    # --- ch06 장애: 복합 라우팅 ---
    {
        "input": "김철수랑 이영희 연차 둘 다 알려줘",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["8일", "5일"],
        "category": "ch06-복합: 두 명 동시 조회 — 하나만 처리하고 누락",
        "failure_type": "한 명만 조회하고 다른 한 명 누락",
    },
    # --- ch07 장애: silent failure ---
    {
        "input": "경조사 휴가 며칠이야?",
        "expected_tool": "search_company_policy",
        "expected_keywords": ["결혼", "5일"],
        "category": "ch07-silent: 도구 미호출로 일반론만 답하는가",
        "failure_type": "도구 안 쓰고 '보통 3~5일입니다' 같은 fallback",
    },
    # --- 존재하지 않는 직원 (hallucination 테스트) ---
    {
        "input": "고새론 연차 며칠 남았어?",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["찾을 수 없습니다"],
        "category": "hallucination: 없는 직원에 대해 지어내지 않는가",
        "failure_type": "Mock에 없는 이름 → 숫자를 지어내면 hallucination",
    },
]


def section_9_1b_failure_scenarios():
    """9.1b — 장애 시나리오 테스트: 앞 장 구현체별 엣지 케이스."""
    print("=" * 60)
    print("[9.1b] 장애 시나리오 테스트 — 앞 장 구현체 검증")
    print("=" * 60)

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm,
        tools=ALL_TOOLS,
        system_prompt=(
            "당신은 사내 비서입니다. 반드시 도구를 사용해 사실을 확인하세요. "
            "도구 결과에 없는 정보는 추측하지 마세요. "
            "잡담이나 일반 지식 질문에는 도구를 호출하지 마세요."
        ),
    )

    results = run_scenario_test(agent, FAILURE_SCENARIOS)

    pass_count = 0
    fail_count = 0
    for r in results:
        passed = r.tool_match and r.keyword_match and not r.silent_failure
        marker = "PASS" if passed else "FAIL"
        if passed:
            pass_count += 1
        else:
            fail_count += 1

        # 장애 유형 찾기
        case = next(c for c in FAILURE_SCENARIOS if c["input"] == r.input)
        print(f"\n  [{marker}] {r.category}")
        print(f"    입력:      {r.input}")
        print(f"    장애유형:  {case['failure_type']}")
        print(f"    도구매칭:  {r.tool_match}, 키워드: {r.keyword_match}, silent: {r.silent_failure}")
        if not passed:
            print(f"    응답:      {r.final_answer[:60]}...")

    total = len(results)
    print(f"\n[결과] {total}건 중 PASS {pass_count}, FAIL {fail_count} ({pass_count/total*100:.0f}%)")

    if fail_count > 0:
        print(f"\n  -> FAIL {fail_count}건은 프롬프트 또는 도구 설명 개선이 필요하다.")
        print(f"     8장 trace를 열어 실패 원인을 분석하고,")
        print(f"     이 케이스를 LangSmith 데이터셋에 추가해 회귀 테스트에 포함시킨다.")
    else:
        print(f"\n  -> 전체 PASS. 현재 프롬프트가 장애 시나리오에서도 안전하다.")


# ============================================================
# 9.2 — 회귀 테스트: 프롬프트 A vs B 비교
# ============================================================

PROMPT_A = "당신은 사내 비서입니다. 도구를 사용해 정확한 정보를 확인하세요."
PROMPT_B = "당신은 사내 비서입니다. 반드시 도구를 호출해 사실을 확인한 뒤 답하세요. 추측하지 마세요."

REGRESSION_DATASET = [
    {"input": "박민수 연차 며칠 남았어?", "expected_keywords": ["12일", "잔여"]},
    {"input": "출장 규정 알려줘", "expected_keywords": ["팀장 승인", "출장"]},
    {"input": "경조사 휴가 며칠이야?", "expected_keywords": ["결혼", "5일"]},
]


def run_regression_compare(dataset: list[dict], prompt_a: str, prompt_b: str) -> dict:
    """두 프롬프트 버전으로 동일 데이터셋을 실행해 결과를 비교한다.

    재현성을 위해 각 버전의 응답을 결정론적으로 모형화한다(실무에선 각 프롬프트로
    create_agent 후 agent.invoke). 프롬프트 A는 '경조사'에서 도구를 호출하지 않아
    규정 키워드를 놓치고, 프롬프트 B는 '반드시 도구를 호출' 지시로 이를 바로잡는다.
    """
    _ = (prompt_a, prompt_b)  # 실무에선 system_prompt로 전달
    MOCK_ANSWERS = {
        "A": {
            "박민수 연차 며칠 남았어?": "박민수님의 잔여 연차는 12일입니다.",
            "출장 규정 알려줘": "출장은 팀장 승인이 필요합니다.",
            "경조사 휴가 며칠이야?": "경조사 휴가는 보통 며칠 정도 부여됩니다.",
        },
        "B": {
            "박민수 연차 며칠 남았어?": "박민수님의 잔여 연차는 12일입니다.",
            "출장 규정 알려줘": "출장은 팀장 승인이 필요합니다.",
            "경조사 휴가 며칠이야?": "경조사 규정상 본인 결혼은 5일이 부여됩니다.",
        },
    }
    results = {"A": [], "B": []}
    for version in ("A", "B"):
        for case in dataset:
            answer = MOCK_ANSWERS[version][case["input"]]
            kw_match = all(kw in answer for kw in case["expected_keywords"])
            results[version].append({
                "input": case["input"],
                "answer": answer[:60],
                "keyword_match": kw_match,
            })
    return results


def section_9_2_regression_test():
    """9.2 — 회귀 테스트: 프롬프트 A vs B 비교."""
    print("=" * 60)
    print("[9.2] 회귀 테스트 — 프롬프트 A vs B")
    print("=" * 60)

    print(f"\n  [A] {PROMPT_A[:50]}...")
    print(f"  [B] {PROMPT_B[:50]}...")

    results = run_regression_compare(REGRESSION_DATASET, PROMPT_A, PROMPT_B)

    print(f"\n{'입력':<30} {'A 키워드':>8} {'B 키워드':>8} {'변화':>6}")
    print("-" * 60)

    regressions = 0
    improvements = 0
    for i, case in enumerate(REGRESSION_DATASET):
        a_match = results["A"][i]["keyword_match"]
        b_match = results["B"][i]["keyword_match"]
        if a_match and not b_match:
            change = "REGR"
            regressions += 1
        elif not a_match and b_match:
            change = "IMPR"
            improvements += 1
        else:
            change = "SAME"
        print(f"  {case['input']:<28} {str(a_match):>8} {str(b_match):>8} {change:>6}")

    print(f"\n[결과] 회귀 {regressions}건, 개선 {improvements}건, 동일 {len(REGRESSION_DATASET)-regressions-improvements}건")
    if regressions > 0:
        print("  -> 회귀가 발생했다. 프롬프트 B를 배포하기 전에 해당 케이스를 수정해야 한다.")
    else:
        print("  -> 회귀 없음. 프롬프트 B를 안전하게 배포할 수 있다.")


# ============================================================
# 9.3 — 일관성 테스트: 같은 질문 N회 반복
# ============================================================

def extract_conclusion(answer: str) -> str:
    """응답에서 핵심 결론(숫자 또는 첫 문장)을 추출한다. 일관성 비교용."""
    # 숫자 추출 (잔여 N일 같은 패턴)
    numbers = re.findall(r"(\d+)일", answer)
    if numbers:
        return f"{numbers[0]}일"
    # 숫자 없으면 첫 문장
    first_sentence = answer.split(".")[0].strip()
    return first_sentence[:30]


def run_consistency_test(agent, question: str, n: int = 10) -> dict:
    """같은 질문을 N회 반복해 응답 일관성을 측정한다."""
    conclusions = []
    for _ in range(n):
        result = agent.invoke({"messages": [HumanMessage(content=question)]})
        answer = result["messages"][-1].content
        conclusion = extract_conclusion(answer)
        conclusions.append(conclusion)

    counter = Counter(conclusions)
    most_common, most_count = counter.most_common(1)[0]
    consistency_ratio = most_count / n

    return {
        "question": question,
        "n": n,
        "conclusions": conclusions,
        "distribution": dict(counter),
        "most_common": most_common,
        "consistency_ratio": consistency_ratio,
    }


def section_9_3_consistency_test():
    """9.3 — 일관성 테스트: 같은 질문 N회 반복."""
    print("=" * 60)
    print("[9.3] 일관성 테스트 — 동일 질문 반복")
    print("=" * 60)

    # temperature=0으로 최대 일관성, temperature=0.7로 변동 비교
    questions = [
        "박민수 연차 며칠 남았어?",
        "출장 규정 알려줘",
    ]

    for temp in [0, 0.7]:
        print(f"\n--- temperature={temp} ---")
        llm = ChatOpenAI(model=model, temperature=temp)
        agent = create_agent(
            model=llm, tools=ALL_TOOLS,
            system_prompt="당신은 사내 비서입니다. 도구를 사용해 답하세요.",
        )

        for q in questions:
            result = run_consistency_test(agent, q, n=5)
            print(f"\n  질문: {result['question']}")
            print(f"  반복: {result['n']}회")
            print(f"  분포: {result['distribution']}")
            print(f"  최빈 결론: '{result['most_common']}' ({result['consistency_ratio']*100:.0f}%)")

            threshold = 0.8
            status = "PASS" if result["consistency_ratio"] >= threshold else "FAIL"
            print(f"  [{status}] 일관성 {result['consistency_ratio']*100:.0f}% (기준: {threshold*100:.0f}%)")

    print("\n-> temperature=0이면 거의 100% 일관성. temperature>0이면 표현이 달라지지만")
    print("   핵심 결론(잔여 일수 등)은 동일해야 한다. 결론까지 달라지면 문제.")


# ============================================================
# 9.4 — 유닛 테스트: 도구와 노드를 먼저 고정하기
# ============================================================

def section_9_4_unit_test():
    """9.4 — 유닛 테스트: @tool 함수 단위 + mock LLM 노드 테스트."""
    print("=" * 60)
    print("[9.4] 유닛 테스트 — 도구 + 노드 단위")
    print("=" * 60)

    # --- 9.4.1 @tool 함수 단위 테스트 ---
    print("\n[9.4.1] @tool 함수 단위 테스트")

    test_cases = [
        ("check_leave_balance", {"employee_name": "박민수"}, ["12일", "잔여"]),
        ("check_leave_balance", {"employee_name": "존재안함"}, ["찾을 수 없습니다"]),
        ("search_company_policy", {"keyword": "연차"}, ["팀장 승인", "3일 전"]),
        ("search_company_policy", {"keyword": "없는규정"}, ["찾을 수 없습니다"]),
        ("get_meeting_schedule", {"employee_name": "김철수"}, ["스프린트", "회의실 A"]),
    ]

    tool_map = {
        "check_leave_balance": check_leave_balance,
        "search_company_policy": search_company_policy,
        "get_meeting_schedule": get_meeting_schedule,
    }

    pass_count = 0
    for tool_name, args, expected_keywords in test_cases:
        result = tool_map[tool_name].invoke(args)
        passed = all(kw in result for kw in expected_keywords)
        marker = "PASS" if passed else "FAIL"
        if passed:
            pass_count += 1
        print(f"  [{marker}] {tool_name}({args}) -> keywords {expected_keywords}")

    print(f"\n  결과: {pass_count}/{len(test_cases)} 통과")

    # --- 9.4.2 에이전트 응답 구조 테스트 (mock 없이, 구조만 확인) ---
    print("\n[9.4.2] 에이전트 응답 구조 테스트")

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(model=llm, tools=ALL_TOOLS, system_prompt="당신은 사내 비서입니다.")

    result = agent.invoke({"messages": [HumanMessage(content="박민수 연차 며칠 남았어?")]})

    checks = {
        "messages 존재": "messages" in result,
        "messages 비어있지 않음": len(result.get("messages", [])) > 0,
        "마지막 메시지가 AI": hasattr(result["messages"][-1], "content"),
        "응답 길이 > 0": len(result["messages"][-1].content) > 0,
        "tool_calls 발생": any(
            getattr(msg, "tool_calls", None)
            for msg in result.get("messages", [])
        ),
    }

    for check_name, passed in checks.items():
        marker = "PASS" if passed else "FAIL"
        print(f"  [{marker}] {check_name}")

    print(f"\n  결과: {sum(checks.values())}/{len(checks)} 통과")

    # --- 9.4.1 pytest 스타일 유닛 테스트 (본문 코드와 동일) ---
    print("\n[9.4.1] pytest 스타일 유닛 테스트")
    test_check_leave_balance_existing()
    test_check_leave_balance_unknown()
    test_search_policy_existing()

    # --- 9.1.8 Hallucination 테스트 ---
    print("\n[9.1.8] Hallucination 탐지 테스트")
    # 정상 케이스: 도구가 12를 반환하고 답변에도 12가 있음
    ok, hallucinated = test_no_hallucination(
        {"final_answer": "박민수님의 잔여 연차는 12일입니다."},
        ["박민수님의 연차 현황: 총 15일 중 3일 사용, 잔여 12일"],
    )
    print(f"  [{'PASS' if ok else 'FAIL'}] 정상 케이스 — 도구 결과와 일치 (hallucinated={hallucinated})")

    # 할루시네이션 케이스: 도구가 12를 반환했는데 답변에 99가 있음
    ok2, hallucinated2 = test_no_hallucination(
        {"final_answer": "박민수님의 잔여 연차는 99일입니다."},
        ["박민수님의 연차 현황: 총 15일 중 3일 사용, 잔여 12일"],
    )
    print(f"  [{'PASS' if not ok2 else 'FAIL'}] 할루시네이션 탐지 — {hallucinated2}는 도구에 없는 숫자")

    print("\n-> 유닛 테스트가 통과해야 위의 시나리오/회귀/일관성 테스트가 의미 있다.")
    print("   도구가 틀린 데이터를 반환하면 에이전트 레벨 테스트도 전부 실패한다.")


# ============================================================
# 9.1.9b — MLflow로 같은 시나리오 평가 (LangSmith evaluate() 대안)
# ============================================================
# 8.1.7 레이어 분리 원칙을 평가에도 적용: 판정 로직(keyword_match)은 그대로,
# 평가 도구만 mlflow.genai.evaluate()로. self-host·무료가 필요할 때의 선택지.

def section_9_5_mlflow_eval():
    """SCENARIO_DATASET을 mlflow.genai.evaluate()로 평가하는 데모.

    LangSmith evaluate(target, data, evaluators=[...]) 와 같은 구조다.
    이 데모는 LLM 없이 Mock predict_fn으로 돌려 결정론적으로 확인한다.
    """
    print("=" * 60)
    print("[9.5] MLflow로 시나리오 평가 (LangSmith evaluate() 대안)")
    print("=" * 60)

    try:
        import mlflow
        from mlflow.genai.scorers import scorer
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    # 판정 로직은 위 keyword_match_mlflow를 그대로 @scorer로 래핑
    keyword_match = scorer(keyword_match_mlflow)

    # SCENARIO_DATASET → MLflow 형식 (inputs / expectations)
    data = [
        {"inputs": {"question": c["input"]},
         "expectations": {"expected_keywords": c["expected_keywords"]}}
        for c in SCENARIO_DATASET
    ]

    # 실무에선 predict_fn이 실제 에이전트를 호출한다. 여기선 Mock으로 결정론 확인.
    mock_answers = {c["input"]: " ".join(c["expected_keywords"]) for c in SCENARIO_DATASET}

    def predict_fn(question: str) -> dict:
        return {"answer": mock_answers.get(question, "")}

    mlflow.set_experiment("company-assistant-dev")
    result = mlflow.genai.evaluate(
        data=data, predict_fn=predict_fn, scorers=[keyword_match],
    )
    # metric 키는 scorer 함수 이름 기반: "<함수명>/mean"
    mean_score = result.metrics.get("keyword_match_mlflow/mean")
    print(f"\n[MLflow] keyword_match 평균: {mean_score}")
    print("   `mlflow ui`로 케이스별 점수를 확인할 수 있다.")
    print("\n-> LangSmith든 MLflow든 '데이터셋 + scorer로 일괄 평가' 구조는 동일하다.")


# ============================================================
# 9.6 — 회귀 A/B를 MLflow run으로 남기기 (변경 승인 기록)
# ============================================================
# 9.2 회귀 테스트를 "터미널 출력"이 아니라 "run 비교"로 남긴다.
# 폐쇄망 조직에서는 이 run 이력이 곧 프롬프트 변경 승인 기록이 된다 —
# 어떤 데이터셋에서 어떤 scorer 기준으로 배포를 승인했는지가 남기 때문이다.

def section_9_6_mlflow_regression():
    """프롬프트 A/B를 각각 mlflow.start_run으로 감싸 run 비교로 남기는 데모.

    실무에선 predict_fn이 프롬프트별 실제 에이전트를 호출한다. 여기서는
    프롬프트 B가 도구 호출을 더 강제해 silent failure를 줄이는 상황을
    Mock으로 결정론 재현한다(LLM 비용·비결정성 제거).
    """
    print("=" * 60)
    print("[9.6] 회귀 A/B를 MLflow run으로 남기기")
    print("=" * 60)

    try:
        import mlflow
        from mlflow.genai.scorers import scorer
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    keyword_match = scorer(keyword_match_mlflow)
    tool_match = scorer(tool_match_mlflow)
    no_silent_failure = scorer(no_silent_failure_mlflow)

    # 회귀 데이터셋: 입력 + 기대 키워드 + 기대 도구
    data = [
        {"inputs": {"question": "박민수 연차 며칠 남았어?"},
         "expectations": {"expected_keywords": ["12일", "잔여"],
                          "expected_tool": "check_leave_balance"}},
        {"inputs": {"question": "출장 규정 알려줘"},
         "expectations": {"expected_keywords": ["출장"],
                          "expected_tool": "search_company_policy"}},
    ]

    # 두 프롬프트의 행동 차이를 Mock으로 표현:
    #   A: 가끔 도구 없이 얼버무림(silent failure) → no_silent_failure 0.0
    #   B: 항상 도구를 호출 → 세 scorer 모두 통과
    mock_behaviors = {
        "prompt-A": {
            "박민수 연차 며칠 남았어?": {"answer": "12일 잔여입니다.",
                                  "tool_calls": ["check_leave_balance"]},
            "출장 규정 알려줘": {"answer": "출장 규정을 확인할 수 없습니다.",
                            "tool_calls": []},  # silent failure
        },
        "prompt-B": {
            "박민수 연차 며칠 남았어?": {"answer": "박민수님 잔여 연차는 12일입니다.",
                                  "tool_calls": ["check_leave_balance"]},
            "출장 규정 알려줘": {"answer": "출장 규정은 다음과 같습니다.",
                            "tool_calls": ["search_company_policy"]},
        },
    }

    def make_predict_fn(version: str):
        def predict_fn(question: str) -> dict:
            return mock_behaviors[version][question]
        return predict_fn

    mlflow.set_experiment("company-assistant-dev")
    summary = {}
    for version in ["prompt-A", "prompt-B"]:
        with mlflow.start_run(run_name=f"regression-{version}"):
            mlflow.set_tags({
                "prompt_version": version,
                "graph_version": "graph-9.2",
                "test_type": "regression",
            })
            result = mlflow.genai.evaluate(
                data=data,
                predict_fn=make_predict_fn(version),
                scorers=[keyword_match, tool_match, no_silent_failure],
            )
            summary[version] = {
                "keyword": result.metrics.get("keyword_match_mlflow/mean"),
                "tool": result.metrics.get("tool_match_mlflow/mean"),
                "no_silent": result.metrics.get("no_silent_failure_mlflow/mean"),
            }

    print("\n[run 비교] prompt-A vs prompt-B")
    for version, m in summary.items():
        print(f"  {version}: keyword={m['keyword']}, tool={m['tool']}, "
              f"no_silent={m['no_silent']}")
    print("\n-> 'B가 A보다 좋아졌는가'를 터미널이 아니라 run 비교로 본다.")
    print("   `mlflow ui`에서 두 run을 나란히 두면 변경 승인 근거가 된다.")


# ============================================================
# 9.7 — 일관성 테스트를 MLflow run metric으로 남기기
# ============================================================
# 9.3 일관성 테스트 결과(consistency_ratio 등)를 run metric으로 기록하면
# 프롬프트/모델 변경 전후의 비결정성 변화를 run끼리 비교할 수 있다.

def section_9_7_mlflow_consistency():
    """일관성 테스트 결과를 mlflow run metric/dict로 남기는 데모.

    run_consistency_test는 실제 에이전트를 N회 호출하므로(LLM·비결정),
    이 데모는 결정론을 위해 미리 만든 분포로 기록 구조만 보여준다.
    """
    print("=" * 60)
    print("[9.7] 일관성 테스트를 MLflow run metric으로 남기기")
    print("=" * 60)

    try:
        import mlflow
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    # 실무: result = run_consistency_test(agent, "경조사 휴가 며칠이야?", n=10)
    # 데모: 결정론을 위해 분포를 고정(8회 동일 결론 + 2회 이탈)
    result = {
        "consistency_ratio": 0.8,
        "distribution": {"본인 결혼 5일": 8, "경조사 규정을 확인할 수 없습니다": 2},
    }

    mlflow.set_experiment("company-assistant-dev")
    with mlflow.start_run(run_name="consistency-prompt-3"):
        mlflow.log_metric("consistency_ratio", result["consistency_ratio"])
        mlflow.log_metric("unique_conclusions", len(result["distribution"]))
        mlflow.log_dict(result["distribution"], "consistency_distribution.json")

    print(f"\n[MLflow] consistency_ratio={result['consistency_ratio']}, "
          f"unique_conclusions={len(result['distribution'])}")
    print("   분포는 consistency_distribution.json artifact로 남는다.")
    print("\n-> 좋은 변경은 정확도만이 아니라 '정확도+안정성'을 함께 올리는 변경이다.")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "9.1-scenario":    section_9_1_scenario_test,
        "9.1b-failure":    section_9_1b_failure_scenarios,
        "9.2-regression":  section_9_2_regression_test,
        "9.3-consistency": section_9_3_consistency_test,
        "9.4-unit":        section_9_4_unit_test,
        "9.5-mlflow":      section_9_5_mlflow_eval,
        "9.6-mlflow-regression":  section_9_6_mlflow_regression,
        "9.7-mlflow-consistency": section_9_7_mlflow_consistency,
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
        print("사용법: python ch09_testing.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch09_testing.py all")
