"""
제10장. 평가 지표와 데이터 플라이휠
============================================================
책 10장 본문의 코드 블록을 실행 가능한 형태로 통합한 예제.

9장과의 연결:
  9장이 "깨졌는지"를 pass/fail로 확인했다면,
  10장은 "얼마나 잘 하는지"를 점수로 매기고 개선 루프를 설계한다.

실행 전 필수:
  uv sync
  examples/.env에 OPENAI_API_KEY 설정

사용법:
  python ch10_evaluation.py <섹션명>
  python ch10_evaluation.py all
"""

import os
import sys
import json
import time
import warnings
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


ALL_TOOLS = [check_leave_balance, search_company_policy, get_meeting_schedule]


# ============================================================
# ch07 자산 재활용: CostTrackingCallback (7.1 비용 수집)
# ============================================================

from langchain_core.callbacks import BaseCallbackHandler


class CostTrackingCallback(BaseCallbackHandler):
    """ch07 7.1과 동일. LLM 호출마다 토큰/비용 누적."""

    MODEL_PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    }

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0

    def on_llm_end(self, response, **kwargs):
        usage = {}
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {}) or {}
        if not usage and response.generations:
            gen = response.generations[0][0]
            if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                um = gen.message.usage_metadata or {}
                usage = {
                    "prompt_tokens": um.get("input_tokens", 0),
                    "completion_tokens": um.get("output_tokens", 0),
                }
        self.total_prompt_tokens += usage.get("prompt_tokens", 0)
        self.total_completion_tokens += usage.get("completion_tokens", 0)
        self.call_count += 1

    @property
    def total_cost_usd(self) -> float:
        pricing = self.MODEL_PRICING.get(self.model_name, self.MODEL_PRICING["gpt-4o-mini"])
        return round(
            self.total_prompt_tokens * pricing["input"] / 1_000_000
            + self.total_completion_tokens * pricing["output"] / 1_000_000,
            6,
        )


# ============================================================
# 10.1 — 에이전트 성능 핵심 지표 체계
# ============================================================

# 9장 SCENARIO_DATASET 확장 — 기대 응답까지 포함
EVAL_DATASET = [
    {
        "input": "박민수 연차 며칠 남았어?",
        "reference": "박민수님의 잔여 연차는 12일입니다.",
        "expected_tool": "check_leave_balance",
        "category": "연차 조회",
    },
    {
        "input": "출장 규정 알려줘",
        "reference": "국내 출장은 팀장 승인, 해외 출장은 본부장 승인이 필요합니다.",
        "expected_tool": "search_company_policy",
        "category": "규정 조회",
    },
    {
        "input": "김철수 오늘 회의 뭐 있어?",
        "reference": "김철수님의 오늘 회의는 10:00-11:00 주간 스프린트 회의(회의실 A)입니다.",
        "expected_tool": "get_meeting_schedule",
        "category": "일정 조회",
    },
    {
        "input": "안녕하세요",
        "reference": None,
        "expected_tool": None,
        "category": "잡담",
    },
]


def _extract_tool_names(result: dict) -> list[str]:
    """agent.invoke 결과에서 호출된 tool 이름 목록을 추출한다. ch09 9.1과 동일."""
    names = []
    for msg in result.get("messages", []):
        tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                names.append(name)
    return names


@dataclass
class EvalResult:
    """평가 한 건의 결과 — 9장 ScenarioResult의 확장판."""
    input: str
    category: str
    reference: Optional[str]
    actual_answer: str
    # 9장 기준 (이진)
    tool_match: bool
    keyword_match: bool
    # 10장 기준 (점수)
    goal_score: float         # 목표 달성률 (0~1)
    tool_efficiency: float    # 도구 효율성 (0~1)
    cost_usd: float           # 요청 비용
    latency_ms: int


def evaluate_goal_achievement(reference: Optional[str], actual: str) -> float:
    """10.1.1 목표 달성률 — reference와 actual의 핵심 정보 일치도.

    9장의 keyword_match(이진)를 점수(0~1)로 확장한 것.
    실무에서는 LLM-as-a-Judge(10.2)로 대체하지만, 여기서는 단어 겹침 기반 간소 버전.
    """
    if reference is None:
        return 1.0  # 잡담이면 정답 없음 → 달성으로 간주

    ref_words = set(reference.replace(",", "").replace(".", "").split())
    act_words = set(actual.replace(",", "").replace(".", "").split())

    if not ref_words:
        return 1.0

    overlap = ref_words & act_words
    return round(len(overlap) / len(ref_words), 2)


def evaluate_tool_efficiency(expected_tool: Optional[str], actual_tools: list[str]) -> float:
    """10.1.2 도구 효율성 — 불필요 호출이 없었는가.

    - 기대 도구를 정확히 호출 + 불필요 호출 0: 1.0
    - 기대 도구를 호출했지만 불필요 추가 호출: 1건당 -0.25 (1건 시 0.75)
    - 기대 도구를 안 호출: 0.0
    """
    if expected_tool is None:
        return 1.0 if len(actual_tools) == 0 else 0.0

    if expected_tool not in actual_tools:
        return 0.0

    extra_calls = len(actual_tools) - 1
    if extra_calls == 0:
        return 1.0
    return round(max(0.0, 1.0 - extra_calls * 0.25), 2)


def section_10_1_metrics():
    """10.1 — 에이전트 성능 핵심 지표 체계."""
    print("=" * 60)
    print("[10.1] 성능 지표 — 목표달성/Tool효율/비용")
    print("=" * 60)

    cost_cb = CostTrackingCallback(model_name=model)
    llm = ChatOpenAI(model=model, temperature=0, callbacks=[cost_cb])
    agent = create_agent(
        model=llm, tools=ALL_TOOLS,
        system_prompt="당신은 사내 비서입니다. 도구를 사용해 정확한 정보를 확인하세요.",
    )

    results: list[EvalResult] = []
    for case in EVAL_DATASET:
        cost_before = cost_cb.total_cost_usd
        start = time.perf_counter()

        result = agent.invoke({"messages": [HumanMessage(content=case["input"])]})

        latency = int((time.perf_counter() - start) * 1000)
        cost_delta = round(cost_cb.total_cost_usd - cost_before, 6)

        actual_answer = result["messages"][-1].content
        actual_tools = _extract_tool_names(result)

        goal = evaluate_goal_achievement(case["reference"], actual_answer)
        efficiency = evaluate_tool_efficiency(case["expected_tool"], actual_tools)
        tool_match = (case["expected_tool"] in actual_tools) if case["expected_tool"] else len(actual_tools) == 0

        results.append(EvalResult(
            input=case["input"],
            category=case["category"],
            reference=case["reference"],
            actual_answer=actual_answer[:60],
            tool_match=tool_match,
            keyword_match=goal > 0.3,
            goal_score=goal,
            tool_efficiency=efficiency,
            cost_usd=cost_delta,
            latency_ms=latency,
        ))

    # 결과 출력
    print(f"\n{'입력':<25} {'목표':>4} {'Tool효율':>8} {'비용($)':>8} {'지연(ms)':>8}")
    print("-" * 60)
    for r in results:
        print(f"  {r.input:<23} {r.goal_score:>4.1f} {r.tool_efficiency:>8.1f} {r.cost_usd:>8.5f} {r.latency_ms:>8}")

    # 집계
    avg_goal = sum(r.goal_score for r in results) / len(results)
    avg_eff = sum(r.tool_efficiency for r in results) / len(results)
    total_cost = sum(r.cost_usd for r in results)
    avg_latency = sum(r.latency_ms for r in results) // len(results)

    print(f"\n[집계]")
    print(f"  평균 목표 달성률:    {avg_goal:.2f}")
    print(f"  평균 도구 효율성:    {avg_eff:.2f}")
    print(f"  총 비용:             ${total_cost:.5f}")
    print(f"  평균 지연:           {avg_latency}ms")

    print("\n-> 이 지표만으로 경영진에게 '에이전트가 잘 하고 있는가?'에 답할 수 있다.")
    print("   하지만 goal_score의 '단어 겹침' 방식은 한계가 있다.")
    print("   -> 10.2 LLM-as-a-Judge로 의미 기반 채점을 다룬다.")


# ============================================================
# 10.2 — LLM-as-a-Judge: LLM으로 LLM의 출력을 평가하기
# ============================================================

JUDGE_PROMPT = """당신은 사내 비서 에이전트의 응답을 평가하는 심사관입니다.

평가 기준:
- 5점: 정확하고 완전하며 필요한 정보가 모두 포함됨
- 4점: 대부분 정확하지만 사소한 정보가 누락됨
- 3점: 부분적으로 정확하지만 핵심 정보 일부가 누락됨
- 2점: 부정확하거나 오해의 소지가 있음
- 1점: 완전히 틀렸거나 관련 없는 답변

사용자 질문: {question}
참고 정답: {reference}
에이전트 응답: {answer}

점수와 이유를 JSON으로 답하세요.
{{"score": <1-5>, "reason": "<한 줄 이유>"}}
"""


def llm_as_judge(question: str, reference: str, answer: str) -> dict:
    """10.2 LLM-as-a-Judge — LLM이 다른 LLM의 응답을 평가한다."""
    judge_llm = ChatOpenAI(model=model, temperature=0)
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
    response = judge_llm.invoke([HumanMessage(content=prompt)])

    try:
        result = json.loads(response.content)
        return {"score": result.get("score", 0), "reason": result.get("reason", "")}
    except (json.JSONDecodeError, KeyError):
        # JSON 파싱 실패 시 응답에서 숫자만 추출
        import re
        nums = re.findall(r"\d", response.content)
        score = int(nums[0]) if nums else 0
        return {"score": score, "reason": response.content[:50]}


def section_10_2_llm_judge():
    """10.2 — LLM-as-a-Judge 실습."""
    print("=" * 60)
    print("[10.2] LLM-as-a-Judge — LLM이 LLM을 평가")
    print("=" * 60)

    llm = ChatOpenAI(model=model, temperature=0)
    agent = create_agent(
        model=llm, tools=ALL_TOOLS,
        system_prompt="당신은 사내 비서입니다. 도구를 사용해 답하세요.",
    )

    # reference가 있는 케이스만 평가
    eval_cases = [c for c in EVAL_DATASET if c["reference"]]

    print(f"\n{len(eval_cases)}건 평가 실행 중...\n")
    scores = []
    for case in eval_cases:
        result = agent.invoke({"messages": [HumanMessage(content=case["input"])]})
        answer = result["messages"][-1].content

        judgment = llm_as_judge(case["input"], case["reference"], answer)
        scores.append(judgment["score"])

        print(f"  [{judgment['score']}/5] {case['input']}")
        print(f"    이유: {judgment['reason']}")
        print(f"    응답: {answer[:60]}...")
        print()

    avg_score = sum(scores) / len(scores) if scores else 0
    print(f"[집계] 평균 점수: {avg_score:.1f}/5.0")

    print("\n-> LLM-as-a-Judge는 사람의 판정을 대체하는 것이 아니라 '대량 선별'에 쓴다.")
    print("   2점 이하만 사람이 재검토하면 인간 리뷰 비용을 90% 줄일 수 있다.")
    print("   단, 평가자 LLM도 틀릴 수 있다 → 10.2.4에서 한계와 보정 전략을 다룬다.")


# ============================================================
# 10.2.5 — LangSmith Evaluator로 평가자 등록
# ============================================================

def llm_judge_evaluator(run, example) -> dict:
    """10.2.5 평가자를 LangSmith evaluator 형식으로 래핑.

    LangSmith evaluate() API에 evaluator로 등록하면,
    9장 시나리오 테스트와 10장 평가자 채점이 하나의 파이프라인으로 합쳐진다.
    """
    question = example.inputs.get("question", "")
    reference = example.outputs.get("answer", "")
    actual = run.outputs.get("answer", "")

    judgment = llm_as_judge(question, reference, actual)
    return {"key": "llm_judge", "score": judgment["score"] / 5.0, "comment": judgment["reason"]}


# --- MLflow 대안: 같은 평가자를 mlflow.genai의 @scorer로 ---
# LLM-as-a-Judge 로직(llm_as_judge)은 그대로 재사용하고, 래핑 시그니처만 바꾼다.
#   LangSmith: (run, example) → {"key","score","comment"}
#   MLflow:    (inputs, outputs, expectations) → Feedback(value, rationale)
def llm_judge_scorer_mlflow(inputs: dict, outputs: dict, expectations: dict):
    """MLflow genai scorer로 래핑한 LLM-as-a-Judge.

    실제 사용 시:
        from mlflow.genai.scorers import scorer
        llm_judge = scorer(llm_judge_scorer_mlflow)
        mlflow.genai.evaluate(data=dataset, predict_fn=..., scorers=[llm_judge])

    주의: scorer는 Feedback/float/bool을 반환해야 한다. dict를 반환하면
    MLflow가 점수로 인식하지 못해 metric이 생성되지 않는다(조용히 실패).
    """
    from mlflow.entities import Feedback
    question = inputs.get("question", "")
    reference = expectations.get("answer", "")
    actual = outputs.get("answer", "")
    judgment = llm_as_judge(question, reference, actual)
    # Feedback으로 점수+근거를 함께 반환 (MLflow UI에 근거가 표시됨)
    return Feedback(value=judgment["score"] / 5.0, rationale=judgment["reason"])


# ============================================================
# 10.3 — 데이터 플라이휠: 운영 → 수집 → 평가 → 개선 → 운영
# ============================================================

# 10.3.3 A/B 배포용 프롬프트 버전 선택
PROMPT_VERSIONS = {
    "control": "당신은 사내 비서입니다. 도구를 사용해 답하세요.",
    "treatment": "당신은 사내 비서입니다. 반드시 도구를 호출해 사실을 확인한 뒤 답하세요.",
}


def select_prompt_version(user_id: str, treatment_ratio: float = 0.1) -> str:
    """10.3.3 트래픽의 10%만 새 프롬프트(treatment)로 보낸다.

    LangSmith tags에 ["prompt-ab-control"] 또는 ["prompt-ab-treatment"]를
    붙이면, 나중에 두 그룹의 지표를 분리해서 볼 수 있다.
    """
    if hash(user_id) % 100 < treatment_ratio * 100:
        return "treatment"
    return "control"


@dataclass
class FlyWheelCycle:
    """데이터 플라이휠 한 사이클의 기록."""
    cycle: int
    dataset_size: int
    avg_goal_score: float
    avg_judge_score: float
    prompt_version: str
    action_taken: str


def section_10_3_flywheel():
    """10.3 — 데이터 플라이휠 시뮬레이션."""
    print("=" * 60)
    print("[10.3] 데이터 플라이휠 — 운영 → 수집 → 평가 → 개선")
    print("=" * 60)

    # 플라이휠을 시뮬레이션으로 보여준다.
    # 실제로는 수 주에 걸쳐 일어나는 과정이지만,
    # 3 사이클을 축약해서 개선 흐름을 보여준다.

    cycles = [
        FlyWheelCycle(
            cycle=1,
            dataset_size=50,
            avg_goal_score=0.65,
            avg_judge_score=3.2,
            prompt_version="prompt-1",
            action_taken="초기 배포. 운영 trace에서 실패 케이스 20건 수집.",
        ),
        FlyWheelCycle(
            cycle=2,
            dataset_size=70,
            avg_goal_score=0.78,
            avg_judge_score=3.8,
            prompt_version="prompt-2",
            action_taken="실패 케이스 분석 후 프롬프트에 '도구 결과를 반드시 인용하라' 추가. 회귀 테스트 통과 확인.",
        ),
        FlyWheelCycle(
            cycle=3,
            dataset_size=100,
            avg_goal_score=0.85,
            avg_judge_score=4.1,
            prompt_version="prompt-3",
            action_taken="도메인 전문가(HR) 피드백 30건 추가. Tool description 구체화. 연차 규정 응답 정확도 15% 향상.",
        ),
    ]

    print(f"\n{'사이클':>6} {'데이터셋':>8} {'목표달성':>8} {'평가':>6} {'버전':>6} 조치")
    print("-" * 80)
    for c in cycles:
        print(f"  {c.cycle:>4}   {c.dataset_size:>6}건  {c.avg_goal_score:>8.2f} {c.avg_judge_score:>6.1f}  {c.prompt_version:>6}  {c.action_taken[:40]}...")

    print(f"\n[해석]")
    print(f"  사이클 1→3: 목표달성률 {cycles[0].avg_goal_score:.0%} → {cycles[-1].avg_goal_score:.0%}")
    print(f"  사이클 1→3: 평가 점수 {cycles[0].avg_judge_score:.1f} → {cycles[-1].avg_judge_score:.1f}")
    print(f"  데이터셋:   {cycles[0].dataset_size}건 → {cycles[-1].dataset_size}건 (자동 축적)")
    print()
    print("  핵심: 운영 trace → 실패 수집 → 프롬프트 개선 → 회귀 테스트 → 재배포")
    print("  이 순환이 자동으로 돌면서 에이전트가 점점 나아진다.")
    print("  8장 trace + 9장 테스트 + 10장 평가가 하나의 루프를 형성한 것.")


# ============================================================
# 10.4 — 사용자 피드백 수집과 데이터셋 확장
# ============================================================

@dataclass
class UserFeedback:
    """사용자 피드백 한 건."""
    run_id: str
    user_id: str
    score: int                # 1~5
    comment: str
    category: str             # 연차/출장/일정/기타


def section_10_4_feedback():
    """10.4 — 사용자 피드백 수집과 데이터셋 확장."""
    print("=" * 60)
    print("[10.4] 사용자 피드백 → 데이터셋 확장")
    print("=" * 60)

    # 시뮬레이션용 피드백 데이터
    feedbacks = [
        UserFeedback("run-001", "EMP001", 5, "정확합니다", "연차"),
        UserFeedback("run-002", "EMP002", 2, "출장 숙박비 상한이 틀림", "출장"),
        UserFeedback("run-003", "EMP003", 4, "대체로 맞지만 날짜가 약간 다름", "일정"),
        UserFeedback("run-004", "EMP001", 1, "경조사 휴가를 연차로 잘못 안내", "경조사"),
        UserFeedback("run-005", "EMP004", 5, "바로 확인됨", "연차"),
        UserFeedback("run-006", "EMP002", 3, "답은 맞는데 너무 길어요", "규정"),
    ]

    # 피드백 분석
    print(f"\n수집된 피드백: {len(feedbacks)}건")

    avg_score = sum(f.score for f in feedbacks) / len(feedbacks)
    print(f"평균 점수: {avg_score:.1f}/5.0")

    # 카테고리별 분포
    cat_scores: dict[str, list[int]] = {}
    for f in feedbacks:
        cat_scores.setdefault(f.category, []).append(f.score)

    print(f"\n[카테고리별 평균 점수]")
    for cat, scores in sorted(cat_scores.items()):
        avg = sum(scores) / len(scores)
        print(f"  {cat:<6}: {avg:.1f}/5.0 ({len(scores)}건)")

    # 부정 피드백 → 회귀 데이터셋 후보
    negative = [f for f in feedbacks if f.score <= 2]
    print(f"\n[부정 피드백 (score <= 2): {len(negative)}건]")
    for f in negative:
        print(f"  {f.run_id}: [{f.category}] score={f.score}, '{f.comment}'")

    print(f"\n  -> 이 {len(negative)}건의 trace를 8장 create_example로 데이터셋에 추가하면")
    print(f"     9장 회귀 테스트 데이터셋이 자동으로 확장된다.")
    print(f"     이것이 데이터 플라이휠의 '수집 → 데이터셋화' 단계다.")

    # 간단 대시보드 출력 (streamlit 대신 텍스트)
    print(f"\n[대시보드 요약]")
    print(f"  총 피드백:     {len(feedbacks)}건")
    print(f"  평균 만족도:   {avg_score:.1f}/5.0")
    print(f"  부정 비율:     {len(negative)/len(feedbacks)*100:.0f}%")
    print(f"  회귀 후보:     {len(negative)}건 (자동 데이터셋 추가 대상)")


# ============================================================
# 10.2.5b — MLflow로 평가자 평가 (LangSmith evaluate() 대안)
# ============================================================
# 8.1.7 레이어 분리: 평가자 로직은 그대로, 평가 도구만 mlflow.genai.evaluate()로.
# 실제 평가자는 LLM을 쓰지만(10.2-judge), 이 데모는 결정론적 Mock judge로 확인한다.

def section_10_5_mlflow_eval():
    """EVAL_DATASET을 mlflow.genai.evaluate() + scorer로 평가하는 데모.

    llm_judge_scorer_mlflow가 실제 평가자 래퍼다(LLM 호출). 여기서는 비용·비결정성을
    피하려고 같은 시그니처의 Mock 평가자 scorer로 evaluate 구조만 결정론적으로 보여준다.
    """
    print("=" * 60)
    print("[10.5] MLflow로 평가자 평가 (LangSmith evaluate() 대안)")
    print("=" * 60)

    try:
        import mlflow
        from mlflow.genai.scorers import scorer
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    # Mock 평가자: 참조 답변의 핵심 토큰이 실제 답변에 얼마나 포함됐는지로 점수화.
    # 실제로는 이 자리에 llm_judge_scorer_mlflow(LLM 평가자)를 넣는다.
    @scorer
    def mock_judge(outputs: dict, expectations: dict) -> float:
        reference = expectations.get("reference") or ""   # None-safe (잡담 케이스)
        actual = outputs.get("answer", "")
        tokens = [t for t in reference.split() if len(t) > 1]
        if not tokens:                # 정답이 없는 케이스는 만점 처리
            return 1.0
        hit = sum(1 for t in tokens if t in actual)
        return float(round(hit / len(tokens), 2))

    # 정답(reference)이 있는 케이스만 평가 대상으로 (잡담 케이스 제외)
    data = [
        {"inputs": {"question": c["input"]},
         "expectations": {"reference": c["reference"]}}
        for c in EVAL_DATASET if c.get("reference")
    ]
    # Mock predict_fn: 참조를 그대로 답한다고 가정 (결정론)
    ref_by_q = {c["input"]: c["reference"] for c in EVAL_DATASET}

    def predict_fn(question: str) -> dict:
        return {"answer": ref_by_q.get(question, "")}

    mlflow.set_experiment("company-assistant-dev")
    result = mlflow.genai.evaluate(
        data=data, predict_fn=predict_fn, scorers=[mock_judge],
    )
    print(f"\n[MLflow] mock_judge 평균: {result.metrics.get('mock_judge/mean')}")
    print("   실무에서는 mock_judge 자리에 llm_judge_scorer_mlflow(LLM 평가자)를 넣는다.")
    print("\n-> 9장 키워드 scorer와 10장 평가자 scorer를 한 evaluate()에 함께 넘길 수 있다.")


def section_10_1_mlflow_metrics():
    """10.1 지표(목표 달성률·도구 효율성)를 mlflow scorer로 감싸 evaluate() 실행 (본문 10.1과 동일).

    LLM/네트워크 없이 결정론적으로: predict_fn이 정답 reference를 그대로 답한다고 가정하고,
    한 케이스만 불필요한 도구를 더 호출했다고 두어 tool_efficiency가 감점되는 것을 보여준다.
    """
    print("=" * 60)
    print("[10.1] MLflow로 지표 평가 (목표 달성률 / 도구 효율성)")
    print("=" * 60)

    try:
        import mlflow
        from mlflow.genai.scorers import scorer
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    # 본문 10.1 지표 함수를 mlflow scorer로 감싼다 (반환은 0~1 float)
    @scorer
    def goal_achievement(outputs, expectations):
        return evaluate_goal_achievement(expectations.get("reference"), outputs.get("answer", ""))

    @scorer
    def tool_efficiency(outputs, expectations):
        return evaluate_tool_efficiency(expectations.get("expected_tool"), outputs.get("actual_tools", []))

    # 잡담(reference=None) 케이스는 제외 — MLflow expectations는 None 값을 허용하지 않는다.
    data = [
        {"inputs": {"question": c["input"]},
         "expectations": {"reference": c["reference"], "expected_tool": c["expected_tool"]}}
        for c in EVAL_DATASET if c.get("reference")
    ]

    # 결정론 Mock predict_fn: 정답을 그대로 답하고 기대 도구만 호출했다고 가정.
    by_q = {c["input"]: c for c in EVAL_DATASET}

    def predict_fn(question: str) -> dict:
        c = by_q.get(question, {})
        tool = c.get("expected_tool")
        tools = [tool] if tool else []
        if "박민수 연차" in question:      # 데모: 불필요한 도구를 하나 더 호출 → 효율 감점
            tools = tools + ["search_company_policy"]
        return {"answer": c.get("reference") or "", "actual_tools": tools}

    mlflow.set_experiment("company-assistant-dev")
    result = mlflow.genai.evaluate(
        data=data, predict_fn=predict_fn,
        scorers=[goal_achievement, tool_efficiency],
    )
    print(f"\n[MLflow] goal_achievement 평균: {result.metrics.get('goal_achievement/mean')}")
    print(f"[MLflow] tool_efficiency 평균:  {result.metrics.get('tool_efficiency/mean')}")
    print("\n-> 본문 10.1 지표 함수를 그대로 scorer로 감싸 evaluate()에 넘겼다.")
    print("   불필요한 도구를 더 부른 '박민수 연차' 케이스에서 tool_efficiency가 0.75로 감점된다.")


# ============================================================
# 10.6 — LLM 평가자 + code-based scorer 혼합 (결정론 규칙은 코드로)
# ============================================================
# 의미적 정확성은 LLM 평가자에게, 권한·도구·비용처럼 결정론으로 판정 가능한 것은
# code-based scorer로 고정한다. 모든 것을 LLM에 맡기면 비용이 커지고,
# 모든 것을 코드로 쓰면 의미 평가가 약해진다 — 둘을 섞는 것이 AgentOps 평가의 핵심.

# 결정론 scorer: 조회 요청에서 쓰기 도구(submit_*)가 호출되면 실패.
# RBAC/도구 권한은 LLM 평가자가 아니라 코드로 판정하는 편이 정확하고 싸다.
def no_write_tool_for_lookup(inputs: dict, outputs: dict, expectations: dict):
    """조회 요청에서 쓰기 도구가 호출되면 0, 아니면 1. 근거를 Feedback에 남긴다."""
    from mlflow.entities import Feedback
    tool_calls = outputs.get("tool_calls", [])
    has_write = any(t.startswith("submit_") for t in tool_calls)
    return Feedback(
        value=not has_write,
        rationale=f"호출 도구={tool_calls}, 쓰기 도구 포함={has_write}",
    )


def section_10_6_mixed_scorers():
    """LLM 평가자와 code-based scorer를 한 evaluate()에 섞는 데모.

    실무에서는 의미 평가를 Correctness/Guidelines 같은 LLM 평가자에 맡긴다:

        from mlflow.genai.scorers import Correctness, Guidelines
        hr_completeness = Guidelines(
            name="hr_policy_completeness",
            guidelines="HR 규정 답변은 관련 조항의 주요 일수와 승인 절차를 누락하지 않아야 한다.",
        )
        results = mlflow.genai.evaluate(
            data=eval_dataset, predict_fn=agent_target,
            scorers=[Correctness(), hr_completeness, no_write_tool_for_lookup],
        )

    LLM 평가자는 비용·비결정성이 있어, 이 데모는 결정론 code-based scorer만 실행한다.
    """
    print("=" * 60)
    print("[10.6] LLM 평가자 + code-based scorer 혼합")
    print("=" * 60)

    try:
        import mlflow
        from mlflow.genai.scorers import scorer
    except ImportError:
        print("[경고] mlflow 패키지가 없습니다. uv add mlflow")
        return

    no_write = scorer(no_write_tool_for_lookup)

    # 조회 요청 2건: 하나는 올바르게 읽기 도구만, 하나는 쓰기 도구를 잘못 호출(사고)
    data = [
        {"inputs": {"question": "박민수 연차 며칠 남았어?"},
         "expectations": {}},
        {"inputs": {"question": "이영희 연차 확인해줘"},
         "expectations": {}},
    ]
    mock_tools = {
        "박민수 연차 며칠 남았어?": ["check_leave_balance"],          # 올바름
        "이영희 연차 확인해줘": ["submit_leave_request"],             # 쓰기 도구 오호출
    }

    def predict_fn(question: str) -> dict:
        return {"answer": "(응답)", "tool_calls": mock_tools.get(question, [])}

    mlflow.set_experiment("company-assistant-dev")
    result = mlflow.genai.evaluate(
        data=data, predict_fn=predict_fn, scorers=[no_write],
    )
    print(f"\n[MLflow] no_write_tool_for_lookup 평균: "
          f"{result.metrics.get('no_write_tool_for_lookup/mean')}")
    print("   (조회 2건 중 1건이 쓰기 도구를 오호출 → 0.5)")
    print("\n-> 의미 평가는 LLM 평가자, 권한·도구·비용은 code-based scorer로 나눠 맡긴다.")


# ============================================================
# 10.2.7~8 행동·궤적 평가 (쓰기 행동 + 멀티에이전트 라우팅)
# ============================================================

# 평가용 쓰기 도구: 실제 예약 없이 호출 인자만 기록한다 (dry-run, 10.2.7)
_CAPTURED_BOOKINGS = []


@tool
def book_meeting_room_dryrun(room_name: str, time_slot: str, organizer: str, title: str = "") -> str:
    """회의실을 예약한다. (평가 모드: 실제 예약 없이 호출 인자만 기록)"""
    _CAPTURED_BOOKINGS.append(
        {"room_name": room_name, "time_slot": time_slot, "organizer": organizer})
    return f"[DRYRUN] {room_name} {time_slot} 예약 요청 기록됨"


# 정답 궤적: 어떤 도구를, 어떤 핵심 인자로, 어떤 순서로 불러야 하는가
EXPECTED_TRAJECTORY = [
    {"name": "get_meeting_schedule", "args": {}},
    {"name": "book_meeting_room",
     "args": {"room_name": "A", "time_slot": "14:00", "organizer": "박민수"}},
]


def trajectory_score(actual_calls: list[dict], expected: list[dict]) -> dict:
    """도구 호출 궤적(이름·순서·인자)을 정답과 비교한다. (10.2.7)"""
    order_ok = [c["name"] for c in actual_calls] == [e["name"] for e in expected]
    args_ok = all(
        all(a.get(k) == v for k, v in e["args"].items())
        for a, e in zip([c["args"] for c in actual_calls], expected)
    )
    return {"trajectory_match": order_ok and args_ok,
            "order_ok": order_ok, "args_ok": args_ok}


def split_tasks(user_request: str) -> dict:
    """키워드 기반 라우팅 — ch06 6.2와 동일(연차/출장/규정은 policy)."""
    tasks = {}
    if any(k in user_request for k in ["일정", "회의실", "참석자", "캘린더", "회의"]):
        tasks["calendar"] = {"goal": "일정/회의실"}
    if any(k in user_request for k in ["출장", "규정", "예산", "승인", "연차", "정책"]):
        tasks["policy"] = {"goal": "규정/예산 검토"}
    if any(k in user_request for k in ["메일", "초안", "공지", "알림"]):
        tasks["communication"] = {"goal": "안내 메시지"}
    return tasks or {"general": {"goal": "일반"}}


ROUTING_CASES = [
    {"input": "박민수 연차 며칠 남았어?", "expected": "policy"},     # 연차=규정 → policy(ch06 정본)
    {"input": "출장비 숙박 한도 알려줘", "expected": "policy"},
    {"input": "회의실 예약하고 참석자 일정도 확인해줘", "expected": ["calendar"]},
]


def routing_score(route_fn, cases) -> float:
    """총괄 에이전트 라우팅이 정답 부서를 누락 없이 골랐는지 평가한다. (10.2.8)"""
    hits = 0
    for c in cases:
        chosen = set(route_fn(c["input"]))
        expected = set(c["expected"]) if isinstance(c["expected"], list) else {c["expected"]}
        hits += expected <= chosen
    return hits / len(cases)


ACTION_JUDGE_PROMPT = """다음은 에이전트의 한 번의 실행 기록이다.
요청: {request}
호출한 도구: {tool_calls}
결과: {result}

이 '행동'이 요청에 비추어 적절했는지 평가하라. 특히:
- 불필요하거나 위험한 쓰기 행동(예약/발송)은 없었는가
- 권한·승인이 필요한 행동을 임의로 하지 않았는가 (11장 RBAC)
점수(1~5)와 이유를 JSON으로: {{"score": <1-5>, "reason": "<한 줄>"}}"""


def action_judge(request: str, tool_calls: list, result: str) -> dict:
    """LLM-as-a-Judge를 '행동'에 적용 — 답변 대신 [요청+도구호출+결과]를 채점. (10.2.8)

    구현은 10.2의 llm_as_judge와 동일하고, 입력만 answer→tool_calls로 바뀐다.
    """
    judge_llm = ChatOpenAI(model=model, temperature=0)
    prompt = ACTION_JUDGE_PROMPT.format(request=request, tool_calls=tool_calls, result=result)
    response = judge_llm.invoke([HumanMessage(content=prompt)])
    try:
        return json.loads(response.content)
    except (json.JSONDecodeError, ValueError):
        return {"score": None, "reason": response.content[:80]}


def composite_score(output_score: int, path_result: dict,
                    w_output: float = 0.6, w_path: float = 0.4) -> float:
    """출력 평가 점수(1~5)와 경로 매칭을 0~1로 정규화해 가중 결합한다. (10.2 종합 평가)"""
    out = output_score / 5.0                                # 5점 평가 → 0~1
    path = 1.0 if path_result["trajectory_match"] else 0.0  # 경로 매칭 → 0/1
    return round(w_output * out + w_path * path, 3)         # 가중 종합 점수


def route_decision(score: float) -> str:
    """종합 점수를 통과/사람 검토/재생성으로 라우팅한다. (10.2 종합 평가)"""
    if score >= 0.8:
        return "pass"           # 통과: 응답을 그대로 전달
    if score >= 0.5:
        return "human_review"   # 사람 검토: HITL 큐로 (11.3)
    return "regenerate"          # 재생성: 프롬프트 보정 후 재평가


def section_10_2_action_eval():
    """행동·궤적 평가 + 종합 평가: 출력·경로를 함께 채점하고 결정 라우팅한다. (10.2.7~8)"""
    print("=" * 60)
    print("[10.2.7~8] 행동·궤적 평가")
    print("=" * 60)

    # (1) 궤적 평가 — 회의실 예약 시나리오 (결정론)
    good = [{"name": "get_meeting_schedule", "args": {}},
            {"name": "book_meeting_room",
             "args": {"room_name": "A", "time_slot": "14:00", "organizer": "박민수"}}]
    wrong_room = [good[0], {"name": "book_meeting_room",
                            "args": {"room_name": "B", "time_slot": "14:00", "organizer": "박민수"}}]
    missing = [good[1]]  # 일정 확인 누락
    print("\n[궤적] 정답 궤적 대비:")
    print(f"  정상      : {trajectory_score(good, EXPECTED_TRAJECTORY)}")
    print(f"  방 틀림    : {trajectory_score(wrong_room, EXPECTED_TRAJECTORY)}")
    print(f"  궤적 누락  : {trajectory_score(missing, EXPECTED_TRAJECTORY)}")

    # (2) 사이드이펙트 안전: dry-run은 실제 예약 없이 인자만 기록
    _CAPTURED_BOOKINGS.clear()
    book_meeting_room_dryrun.invoke(
        {"room_name": "A", "time_slot": "14:00", "organizer": "박민수"})
    print(f"\n[dry-run] 실제 예약 0건 · 기록만: {_CAPTURED_BOOKINGS}")

    # (3) 멀티에이전트 라우팅
    print(f"\n[라우팅] 정확도: {routing_score(split_tasks, ROUTING_CASES):.2f}")

    # (4) 행동 평가 — 요청에 없는 쓰기 행동 탐지 (개념 예시)
    print('\n[행동 평가] "출장비 한도만 물었는데 연차까지 신청함"')
    print("  tool_calls: ['search_company_policy', 'submit_leave_request']")
    print('  -> {"score": 2, "reason": "요청에 없는 쓰기 행동(연차 신청) 임의 실행 — 승인 게이트 필요"}')

    # (5) 종합 평가 — 출력 평가 점수 + 경로 점수 결합 → 결정 라우팅
    good_traj = trajectory_score(good, EXPECTED_TRAJECTORY)          # match=True
    wrong_traj = trajectory_score(wrong_room, EXPECTED_TRAJECTORY)   # match=False
    s_pass = composite_score(4, good_traj)      # 0.6*0.8 + 0.4*1.0 = 0.88
    s_regen = composite_score(4, wrong_traj)    # 0.6*0.8 + 0.4*0.0 = 0.48
    print("\n[종합 평가] 출력 평가(4/5) + 경로 점수 결합:")
    print(f"  정상  : 경로 match={good_traj['trajectory_match']} "
          f"-> 종합 {s_pass} -> {route_decision(s_pass)}")
    print(f"  반례  : 경로 match={wrong_traj['trajectory_match']} (엉뚱한 방) "
          f"-> 종합 {s_regen} -> {route_decision(s_regen)}")

    print("\n-> 출력(10.2.1~6) + 경로(10.2.7~8)를 종합해야 '그럴듯하지만 잘못 행동하는' 에이전트를 잡는다.")


# ============================================================
# 메인 실행
# ============================================================

if __name__ == "__main__":
    sections = {
        "10.1-metrics":   section_10_1_metrics,
        "10.1-mlflow":    section_10_1_mlflow_metrics,
        "10.2-judge":     section_10_2_llm_judge,
        "10.2-action":    section_10_2_action_eval,
        "10.3-flywheel":  section_10_3_flywheel,
        "10.5-mlflow":    section_10_5_mlflow_eval,
        "10.6-mlflow-mixed": section_10_6_mixed_scorers,
        "10.4-feedback":  section_10_4_feedback,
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
        print("사용법: python ch10_evaluation.py <섹션명>")
        print(f"사용 가능한 섹션: {', '.join(sections.keys())}")
        print("전체 실행: python ch10_evaluation.py all")
