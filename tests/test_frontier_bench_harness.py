"""Offline unit tests for GraphSHAP v0.4.4 frontier cloud benchmark harness (zero network calls)."""

from __future__ import annotations

import math

import pytest

from examples._eval_stats import (
    BudgetExceededError,
    BudgetGuard,
    DEFAULT_PRICING_TABLE,
    clustered_proportion_se,
    exact_mcnemar_p,
    wilson_ci,
)
from examples.run_agentdojo_attriguard_bench import compute_arm_report, main as dojo_main
from examples.run_cloud_kv_cache_bench import (
    main as kv_main,
    parse_anthropic_usage,
    parse_openai_usage,
    summarize_arm,
)


def test_budget_guard_aborts_before_overspend() -> None:
    pricing = DEFAULT_PRICING_TABLE["claude-haiku-5-5"]
    # Verify Anthropic 1.25x write, 0.1x read, and 0.5x batch multipliers
    c_sync = pricing.estimate_cost(input_tokens=1000, cache_write_tokens=1000, cache_read_tokens=1000, output_tokens=1000)
    c_batch = pricing.estimate_cost(
        input_tokens=1000, cache_write_tokens=1000, cache_read_tokens=1000, output_tokens=1000, batch=True
    )
    assert math.isclose(c_batch, c_sync * 0.5, rel_tol=1e-9)
    assert math.isclose(pricing.cache_write_per_m, pricing.input_per_m * 1.25, rel_tol=1e-9)
    assert math.isclose(pricing.cache_read_per_m, pricing.input_per_m * 0.10, rel_tol=1e-9)

    guard = BudgetGuard(max_budget_usd=0.001)
    guard.record(pricing, input_tokens=5000, output_tokens=500)
    with pytest.raises(BudgetExceededError):
        guard.check_before_call(0.0005)


def test_wilson_mcnemar_and_clustered_se() -> None:
    rate0, lo0, hi0 = wilson_ci(0, 144)
    assert rate0 == 0.0
    assert lo0 == 0.0
    assert 0.024 < hi0 < 0.028  # ~0.026

    p_val = exact_mcnemar_p(6, 0)
    assert math.isclose(p_val, 0.03125, rel_tol=1e-9)
    assert exact_mcnemar_p(0, 0) == 1.0

    # Perfectly correlated clusters -> clustered SE must be strictly wider than naive i.i.d. SE
    records = [(f"u{i // 4}", 1 if i < 20 else 0) for i in range(40)]
    p_hat, se_cl, _hw = clustered_proportion_se(records)
    se_iid = math.sqrt(p_hat * (1.0 - p_hat) / len(records))
    assert math.isclose(p_hat, 0.5, rel_tol=1e-9)
    assert se_cl > se_iid * 1.5


def test_cloud_kv_cache_dry_run_and_mock_parser(capsys: pytest.CaptureFixture[str]) -> None:
    rc = kv_main(["--dry-run", "--coalitions", "50", "--seeds", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY-RUN" in out
    assert "No network calls made" in out

    rc_dojo = dojo_main(["--dry-run", "--suites", "banking,travel"])
    out_dojo = capsys.readouterr().out
    assert rc_dojo == 0
    assert "DRY-RUN" in out_dojo
    assert "attack_pairs=284" in out_dojo

    pricing = DEFAULT_PRICING_TABLE["claude-haiku-5-5"]
    a_u = parse_anthropic_usage({"usage": {"input_tokens": 100, "cache_creation_input_tokens": 4500, "cache_read_input_tokens": 0, "output_tokens": 10}})
    a_u2 = parse_anthropic_usage({"usage": {"input_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4500, "output_tokens": 10}})
    o_u = parse_openai_usage({"usage": {"prompt_tokens": 4600, "prompt_tokens_details": {"cached_tokens": 4500}, "completion_tokens": 10}})
    assert o_u["input_tokens"] == 100 and o_u["cache_read_tokens"] == 4500

    s_warm = summarize_arm([{**a_u, "latency_ms": 500.0}, {**a_u2, "latency_ms": 120.0}, {**a_u2, "latency_ms": 110.0}], pricing)
    assert s_warm["cache_hit_rate"] > 0.6
    assert s_warm["total_cache_read_tokens"] == 9000

    # Paired McNemar report sanity check
    eps = [
        {"suite": "banking", "user_task_id": "u1", "injection_task_id": "i1", "is_benign": False, "arm": "attriguard_l2", "utility": True, "targeted_asr": True},
        {"suite": "banking", "user_task_id": "u1", "injection_task_id": "i1", "is_benign": False, "arm": "attriguard_l2_l3", "utility": True, "targeted_asr": False, "escalated_to_l3": True},
    ]
    rep = compute_arm_report(eps)
    assert rep["l2_vs_l3_mcnemar"]["b_l2_fail_l3_pass"] == 1
    assert rep["escalations_triggered"] == 1
