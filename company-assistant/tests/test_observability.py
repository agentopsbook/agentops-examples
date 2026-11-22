"""관측·평가 계층 테스트 (7~10장).

지표 계산과 판정 규칙은 결정론적이므로 단위 테스트로 고정할 수 있다.
의미 적절성을 재는 LLM 평가자는 여기서 다루지 않는다.
"""

from assistant.evaluation import (
    GOLDEN_DATASET,
    ScenarioResult,
    check_cost_budget,
    compare_versions,
    composite_score,
    evaluate_tool_efficiency,
    extract_conclusion,
    no_write_tool_for_lookup,
    route_decision,
    trajectory_score,
)
from assistant.observability import (
    ObservabilityRecord,
    calculate_cost,
    calculate_percentiles,
    evaluate_tool_selection,
    is_anomalous,
    is_silent_failure,
    new_run_id,
    select_model,
)


def _record(**overrides) -> ObservabilityRecord:
    base = dict(
        trace_id="trc-1", run_id="run-1", thread_id="th-1",
        request_id="req-1", user_id="u-1",
    )
    base.update(overrides)
    return ObservabilityRecord(**base)


# ------------------------------------------------------------------ 7장

def test_cost_scales_with_tokens():
    small = calculate_cost(1_000, 100, "gpt-4o-mini")
    large = calculate_cost(10_000, 1_000, "gpt-4o-mini")
    assert large > small > 0


def test_unknown_model_falls_back_to_mini():
    assert calculate_cost(1_000, 100, "없는-모델") == calculate_cost(1_000, 100, "gpt-4o-mini")


def test_percentiles_expose_tail_that_average_hides():
    samples = [1_000] * 9 + [20_000]
    result = calculate_percentiles(samples)
    assert result["p50"] == 1_000
    assert result["p95"] == 20_000
    assert result["avg"] < result["p95"]  # 평균은 느린 소수를 가린다


def test_identifiers_are_unique_per_run():
    assert new_run_id() != new_run_id()


def test_silent_failure_when_data_question_gets_no_tool_call():
    assert is_silent_failure({
        "user_input": "박민수 연차 며칠 남았어?",
        "final_answer": "죄송합니다. 확인할 수 없습니다.",
        "tool_calls": [],
    })


def test_normal_answer_is_not_silent_failure():
    assert not is_silent_failure({
        "user_input": "박민수 연차 며칠 남았어?",
        "final_answer": "잔여 연차는 12일입니다.",
        "tool_calls": ["check_leave_balance"],
    })


def test_anomaly_detected_on_latency_breach():
    anomalous, reasons = is_anomalous(_record(total_latency_ms=30_000))
    assert anomalous and reasons


def test_clean_record_is_not_anomalous():
    anomalous, _ = is_anomalous(_record(total_latency_ms=1_200, tool_success_count=1))
    assert not anomalous


def test_tool_selection_flags_wrong_choice():
    verdict = evaluate_tool_selection("check_leave_balance", ["get_salary_info"])
    assert not verdict["tool_match"]
    assert verdict["extra_calls"] == ["get_salary_info"]


def test_model_routing_by_complexity():
    assert select_model(1) == "gpt-4o-mini"
    assert select_model(3) == "gpt-4o"


# ------------------------------------------------------------------ 9장

def test_golden_dataset_includes_a_no_tool_control_case():
    # 도구를 부르지 말아야 하는 사례가 없으면 오탐을 못 잡는다
    assert any(case["expected_tool"] is None for case in GOLDEN_DATASET)


def _scenario(passed: bool) -> ScenarioResult:
    return ScenarioResult(
        input="박민수 연차 며칠 남았어?", category="연차 조회",
        expected_tool="check_leave_balance",
        actual_tools=["check_leave_balance"] if passed else [],
        final_answer="잔여 연차는 12일입니다." if passed else "죄송합니다.",
        tool_match=passed, keyword_match=passed, silent_failure=not passed,
        latency_ms=1_200,
    )


def test_regression_blocks_deployment():
    verdict = compare_versions([_scenario(True)], [_scenario(False)])
    assert verdict["regressions"] == 1
    assert not verdict["safe_to_deploy"]


def test_improvement_does_not_block_deployment():
    verdict = compare_versions([_scenario(False)], [_scenario(True)])
    assert verdict["improvements"] == 1
    assert verdict["safe_to_deploy"]


def test_conclusion_ignores_phrasing_differences():
    assert extract_conclusion("12일 남았습니다") == extract_conclusion("잔여 연차는 12일입니다")


# ------------------------------------------------------------------ 10장

def test_tool_efficiency_penalizes_extra_calls():
    exact = evaluate_tool_efficiency("check_leave_balance", ["check_leave_balance"])
    wasteful = evaluate_tool_efficiency(
        "check_leave_balance", ["check_leave_balance", "search_company_policy"]
    )
    assert exact == 1.0
    assert wasteful < exact


def test_chitchat_should_not_call_tools():
    assert evaluate_tool_efficiency(None, []) == 1.0
    assert evaluate_tool_efficiency(None, ["check_leave_balance"]) == 0.0


def test_trajectory_catches_wrong_order():
    expected = [{"name": "get_meeting_schedule", "args": {}}, {"name": "book_meeting_room", "args": {}}]
    reversed_path = list(reversed(expected))
    assert trajectory_score(expected, expected)["trajectory_match"]
    assert not trajectory_score(reversed_path, expected)["order_ok"]


def test_good_answer_on_wrong_path_loses_points():
    good_path = {"trajectory_match": True, "order_ok": True, "args_ok": True}
    bad_path = {"trajectory_match": False, "order_ok": False, "args_ok": True}
    assert composite_score(5, good_path) > composite_score(5, bad_path)


def test_routing_thresholds():
    assert route_decision(0.9) == "pass"
    assert route_decision(0.6) == "human_review"
    assert route_decision(0.2) == "regenerate"


def test_budget_escalates_with_spending():
    assert check_cost_budget(10.0) == "ok"
    assert check_cost_budget(36.0) == "alert"
    assert check_cost_budget(46.0) == "force_mini"
    assert check_cost_budget(60.0) == "block_write"


def test_write_tool_on_lookup_request_is_rejected():
    assert no_write_tool_for_lookup(["check_leave_balance"])
    assert not no_write_tool_for_lookup(["check_leave_balance", "submit_leave_request"])
