"""조용한 실패 탐지와 이상 판정 (7.3~7.4절).

에이전트에서 더 위험한 장애는 프로세스가 멈추는 쪽이 아니라, HTTP 200을
돌려주면서 할 일을 하지 않는 쪽이다. 사람이 일일이 보지 않으면 놓치므로
규칙으로라도 표시해 둔다.
"""

from .latency import LATENCY_BUDGET_MS
from .records import ObservabilityRecord

# 도구를 호출해야 마땅한 요청을 가리키는 표현
DATA_KEYWORDS = ("확인", "조회", "며칠", "얼마", "언제", "누구")

# 도구 대신 안내로 때울 때 나오는 문구.
# 상수로 분리해 두면 11장 알림 규칙, 12장 로그 필터에서도 같은 기준을 쓴다
FALLBACK_PHRASES = ("죄송합니다", "알 수 없습니다", "확인할 수 없습니다", "다시 한 번")


def is_silent_failure(run_record: dict) -> bool:
    """정상처럼 보이지만 실제로는 수행하지 않은 실행을 찾는다.

    두 가지만 본다. 조회 의도인데 도구 호출이 없었는가, 그리고 최종 답변이
    안내 문구로 끝났는가. 단순하지만 사람이 놓치는 것을 기계가 표시해 준다.
    더 정밀한 판정은 10장의 LLM 평가가 맡는다.
    """
    user_input = run_record.get("user_input", "")
    final_answer = run_record.get("final_answer", "")
    tool_calls = run_record.get("tool_calls", [])

    if any(k in user_input for k in DATA_KEYWORDS) and not tool_calls:
        return True
    if any(p in final_answer for p in FALLBACK_PHRASES):
        return True
    return False


def is_anomalous(record: ObservabilityRecord) -> tuple[bool, list[str]]:
    """기록된 실행이 정상 범위를 벗어났는지 판정한다."""
    reasons: list[str] = []

    if record.total_latency_ms > LATENCY_BUDGET_MS["total"]:
        reasons.append(
            f"총 지연 초과: {record.total_latency_ms}ms > {LATENCY_BUDGET_MS['total']}ms"
        )
    if record.tool_failure_count > 0:
        reasons.append(f"도구 실패 {record.tool_failure_count}회")
    if record.error_category:
        reasons.append(f"오류 범주: {record.error_category}")
    if record.is_silent_failure:
        reasons.append("조용한 실패로 표시됨")

    return bool(reasons), reasons


def evaluate_tool_selection(expected: str | None, actual: list[str]) -> dict:
    """의도한 도구를 호출했는지 본다.

    HTTP 200이어도 잘못된 도구를 불렀다면 운영 관점에서는 실패다.
    도구를 부르지 말았어야 하는 경우(expected=None)도 함께 본다.
    """
    if expected is None:
        matched = len(actual) == 0
    else:
        matched = expected in actual

    extra = [t for t in actual if t != expected]
    return {
        "tool_match": matched,
        "expected": expected,
        "actual": actual,
        "extra_calls": extra,
    }
