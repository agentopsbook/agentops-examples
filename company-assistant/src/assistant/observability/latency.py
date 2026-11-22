"""지연 시간 계측 (7.2절).

"왜 느린가"는 답하기 어렵지만 "어느 단계가 할당된 예산을 넘겼는가"는
답할 수 있다. 단계별로 시간을 쪼개 두면 질문이 그렇게 바뀐다.
"""

import time
from functools import wraps
from typing import Optional

# 단계별 허용 시간(밀리초). 요청 유형에 따라 달라지므로 고정값이 아니라
# 기능별로 따로 정의해 쓴다
LATENCY_BUDGET_MS = {
    "route": 300,
    "memory_load": 100,
    "llm_call": 2000,
    "tool_call": 500,
    "synthesize": 1000,
    "total": 4000,
}


def measure_latency(step_name: str):
    """함수 실행 시간을 latencies 딕셔너리에 기록하는 데코레이터."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, latencies: Optional[dict] = None, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = int((time.perf_counter() - start) * 1000)
                if latencies is not None:
                    latencies[step_name] = elapsed
                else:
                    print(f"  [지연] {step_name}: {elapsed}ms")

        return wrapper

    return decorator


def calculate_percentiles(latencies_ms: list[int]) -> dict:
    """평균에 가려지는 롱테일 지연을 드러낸다.

    평균 814ms라도 상위 1%가 4초를 넘길 수 있다. 사용자 불만은 대개
    그 구간에서 나온다.
    """
    if not latencies_ms:
        return {}
    values = sorted(latencies_ms)
    n = len(values)

    def pct(p: float) -> int:
        return values[min(int(n * p), n - 1)]

    return {
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": values[-1],
        "avg": sum(values) // n,
    }


def check_budget(latencies: dict) -> list[str]:
    """예산을 넘긴 단계를 찾아 돌려준다."""
    return [
        f"{step}: {ms}ms > {LATENCY_BUDGET_MS[step]}ms"
        for step, ms in latencies.items()
        if step in LATENCY_BUDGET_MS and ms > LATENCY_BUDGET_MS[step]
    ]
