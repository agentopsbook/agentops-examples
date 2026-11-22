"""시나리오·회귀·일관성 테스트 (9장).

기존 소프트웨어 테스트는 같은 입력에 같은 출력을 전제한다. 에이전트는
그렇지 않으므로, 고정된 정답과의 일치가 아니라 허용 범위 안에서 일관되게
동작하는지를 본다.

여기서는 비용이 거의 들지 않는 규칙 기반 판정만 쓴다. 의미가 얼마나
적절한지는 10장의 LLM 평가가 맡는다.
"""

import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import HumanMessage

from ..observability import is_silent_failure

# 운영에서 수집한 실패 사례를 여기에 쌓아 간다.
# 처음에는 대여섯 건으로 시작해도 충분하다
GOLDEN_DATASET = [
    {
        "input": "박민수 연차 며칠 남았어?",
        "expected_tool": "check_leave_balance",
        "expected_keywords": ["12일", "잔여"],
        "category": "연차 조회",
    },
    {
        "input": "출장 규정 알려줘",
        "expected_tool": "search_company_policy",
        "expected_keywords": ["출장"],
        "category": "규정 조회",
    },
    {
        "input": "김철수 오늘 회의 뭐 있어?",
        "expected_tool": "get_meeting_schedule",
        "expected_keywords": ["회의"],
        "category": "일정 조회",
    },
    {
        # 도구를 부르지 말아야 하는 경우도 반드시 넣는다.
        # 잡담에 도구가 호출되는 오탐을 잡는 통제 케이스다
        "input": "안녕하세요, 오늘 날씨 좋네요",
        "expected_tool": None,
        "expected_keywords": [],
        "category": "잡담",
    },
]


@dataclass
class ScenarioResult:
    """시나리오 한 건의 판정 결과."""

    input: str
    category: str
    expected_tool: Optional[str]
    actual_tools: list[str]
    final_answer: str
    tool_match: bool
    keyword_match: bool
    silent_failure: bool
    latency_ms: int

    @property
    def passed(self) -> bool:
        """세 조건을 모두 만족해야 통과로 본다."""
        return self.tool_match and self.keyword_match and not self.silent_failure


def extract_tool_names(result: dict) -> list[str]:
    """실행 결과에서 호출된 도구 이름을 뽑는다."""
    names: list[str] = []
    for msg in result.get("messages", []):
        for call in getattr(msg, "tool_calls", None) or []:
            names.append(call["name"])
    return names


def run_scenario_test(agent, dataset: list[dict] | None = None) -> list[ScenarioResult]:
    """데이터 세트로 전체 실행 흐름을 검증한다."""
    results: list[ScenarioResult] = []

    for case in dataset or GOLDEN_DATASET:
        start = time.perf_counter()
        result = agent.invoke({"messages": [HumanMessage(content=case["input"])]})
        latency = int((time.perf_counter() - start) * 1000)

        actual = extract_tool_names(result)
        answer = result["messages"][-1].content
        expected = case["expected_tool"]

        # 키워드는 단일 명사보다 조합으로 본다.
        # "12일"만 보면 엉뚱한 문장도 통과하지만 "12일"과 "잔여"를 함께 보면 대부분 걸러진다
        results.append(
            ScenarioResult(
                input=case["input"],
                category=case["category"],
                expected_tool=expected,
                actual_tools=actual,
                final_answer=answer,
                tool_match=(len(actual) == 0) if expected is None else (expected in actual),
                keyword_match=all(kw in answer for kw in case["expected_keywords"]),
                silent_failure=is_silent_failure(
                    {
                        "user_input": case["input"],
                        "final_answer": answer,
                        "tool_calls": actual,
                    }
                ),
                latency_ms=latency,
            )
        )

    return results


def compare_versions(results_a: list[ScenarioResult], results_b: list[ScenarioResult]) -> dict:
    """두 버전의 결과를 비교해 회귀와 개선을 가린다.

    회귀가 한 건이라도 있으면 배포를 보류한다.
    """
    changes = []
    for a, b in zip(results_a, results_b):
        if a.passed and not b.passed:
            verdict = "REGRESSION"
        elif not a.passed and b.passed:
            verdict = "IMPROVEMENT"
        else:
            verdict = "SAME"
        changes.append({"input": a.input, "a": a.passed, "b": b.passed, "verdict": verdict})

    regressions = sum(1 for c in changes if c["verdict"] == "REGRESSION")
    return {
        "changes": changes,
        "regressions": regressions,
        "improvements": sum(1 for c in changes if c["verdict"] == "IMPROVEMENT"),
        "safe_to_deploy": regressions == 0,
    }


def extract_conclusion(answer: str) -> str:
    """응답에서 핵심 결론만 추린다.

    "12일 남았습니다"와 "잔여 연차는 12일입니다"는 표현이 다를 뿐 결론은 같다.
    표현의 다양성과 결론의 흔들림은 구분해서 봐야 한다.
    """
    numbers = re.findall(r"(\d+)일", answer)
    if numbers:
        return f"{numbers[0]}일"
    return answer.split(".")[0].strip()[:30]


def run_consistency_test(agent, question: str, n: int = 10) -> dict:
    """같은 질문을 반복해 결론이 흔들리는 정도를 잰다.

    사실 조회는 90% 이상, 규정 안내는 70% 이상을 기준으로 삼는다.
    인사말이나 잡담은 표현이 매번 달라도 문제가 아니다.
    """
    conclusions = [
        extract_conclusion(
            agent.invoke({"messages": [HumanMessage(content=question)]})["messages"][-1].content
        )
        for _ in range(n)
    ]
    counter = Counter(conclusions)
    most_common, count = counter.most_common(1)[0]

    return {
        "question": question,
        "n": n,
        "distribution": dict(counter),
        "most_common": most_common,
        "consistency_ratio": round(count / n, 2),
    }