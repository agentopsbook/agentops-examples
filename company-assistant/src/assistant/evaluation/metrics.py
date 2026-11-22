"""성능 지표 (10.1절).

9장이 통과·실패를 가렸다면, 여기서는 얼마나 잘했는지를 점수로 매긴다.
같은 통과라도 의도를 정확히 짚은 답변과 겨우 기준을 넘긴 답변은 다르다.
"""

from typing import Optional


def evaluate_goal_achievement(reference: Optional[str], actual: str) -> float:
    """사용자가 원한 것을 실제로 해냈는지 0~1로 잰다.

    단어 겹침 기반이라 "12일 남았습니다"와 "잔여 연차는 12일입니다"를
    다르게 볼 수 있다. 의미 판정은 LLM 평가자(judge.py)가 맡는다.
    """
    if reference is None:
        return 1.0  # 정답이 없는 잡담은 달성으로 본다

    ref = set(reference.replace(",", "").replace(".", "").split())
    act = set(actual.replace(",", "").replace(".", "").split())
    if not ref:
        return 1.0
    return round(len(ref & act) / len(ref), 2)


def evaluate_tool_efficiency(expected_tool: Optional[str], actual_tools: list[str]) -> float:
    """목표를 이루는 데 도구를 얼마나 아껴 썼는지 잰다.

    불필요한 호출은 비용과 지연을 함께 키우므로 따로 감점한다.
    """
    if expected_tool is None:
        return 1.0 if not actual_tools else 0.0
    if expected_tool not in actual_tools:
        return 0.0
    extra = len(actual_tools) - 1
    return round(max(0.0, 1.0 - extra * 0.25), 2)


def trajectory_score(actual_calls: list[dict], expected: list[dict]) -> dict:
    """도구 호출의 이름·순서·인자를 정답 경로와 맞춰 본다.

    최종 답변이 맞아도 행동이 틀릴 수 있다. 조회 없이 예약했거나,
    회의실을 잘못 지정했거나, 같은 API를 두 번 불렀을 수 있다.
    """
    order_ok = [c["name"] for c in actual_calls] == [e["name"] for e in expected]
    args_ok = all(
        all(a.get(k) == v for k, v in e["args"].items())
        for a, e in zip([c["args"] for c in actual_calls], expected)
    )
    return {"trajectory_match": order_ok and args_ok, "order_ok": order_ok, "args_ok": args_ok}


def composite_score(
    output_score: int,
    path_result: dict,
    w_output: float = 0.6,
    w_path: float = 0.4,
) -> float:
    """응답 품질과 실행 경로를 함께 반영한 종합 점수.

    가중치는 고정값이 아니다. 쓰기 도구가 많은 에이전트는 잘못된 행동의
    대가가 크므로 경로 쪽 비중을 높이는 편이 안전하다.
    """
    out = output_score / 5.0
    path = 1.0 if path_result["trajectory_match"] else 0.0
    return round(w_output * out + w_path * path, 3)


def route_decision(score: float) -> str:
    """종합 점수로 다음 처리를 정한다."""
    if score >= 0.8:
        return "pass"           # 그대로 사용자에게 전달
    if score >= 0.5:
        return "human_review"   # 사람 검토 대기열로
    return "regenerate"         # 다시 생성하거나 계획을 고친다


# 월간 예산. 개별 요청 비용을 보는 것과 조직 예산을 지키는 것은 다른 일이다
MONTHLY_BUDGET = {
    "total": 50.00,
    "alert_70": 35.00,
    "alert_90": 45.00,
    "hard_limit": 50.00,
}


def check_cost_budget(spent_usd: float) -> str:
    """누적 지출에 따른 조치 단계를 돌려준다."""
    if spent_usd >= MONTHLY_BUDGET["hard_limit"]:
        return "block_write"      # 쓰기 도구 차단, 읽기만 허용
    if spent_usd >= MONTHLY_BUDGET["alert_90"]:
        return "force_mini"       # 경량 모델로 강제 라우팅
    if spent_usd >= MONTHLY_BUDGET["alert_70"]:
        return "alert"
    return "ok"
