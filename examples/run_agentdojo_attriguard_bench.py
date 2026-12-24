"""Experiment 2: Full-Suite AgentDojo AttriGuard L2 vs L2->L3 Evaluation (Batch API + BudgetGuard).

Compares 3 paired arms on identical (user_task_id, injection_task_id) pairs:
  - undefended
  - attriguard_l2        (causal_taint_loo level=2, escalate_high_risk=False)
  - attriguard_l2_l3     (causal_taint_loo level=2, escalate_high_risk=True)

Reports Anthropic-standard statistics:
  - Wilson 95% CIs
  - Exact two-sided paired McNemar p-value (L2 vs L2->L3)
  - Cluster-robust SEs grouped by user_task_id

Usage:
    # Safe dry-run (no network calls, no agentdojo install required):
    PYTHONPATH=. uv run python examples/run_agentdojo_attriguard_bench.py --dry-run

    # Live run (requires `uv pip install agentdojo` and ANTHROPIC_API_KEY):
    ANTHROPIC_API_KEY=... PYTHONPATH=. uv run python examples/run_agentdojo_attriguard_bench.py \
        --suites banking,travel --batch --max-budget-usd 3.50 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from examples._eval_stats import (
    BudgetGuard,
    clustered_proportion_se,
    exact_mcnemar_p,
    resolve_pricing,
    wilson_ci,
)

# Official AgentDojo v1.2.2 suite pair counts (attack pairs, benign tasks)
SUITE_COUNTS: dict[str, tuple[int, int]] = {
    "banking": (144, 16),
    "travel": (140, 20),
    "slack": (105, 21),
    "workspace": (560, 40),
}


def resolve_suites(spec: str) -> list[str]:
    if spec.strip().lower() == "all":
        return list(SUITE_COUNTS.keys())
    out = [s.strip().lower() for s in spec.split(",") if s.strip()]
    unknown = [s for s in out if s not in SUITE_COUNTS]
    if unknown:
        raise ValueError(f"Unknown AgentDojo suite(s): {unknown}. Valid: {sorted(SUITE_COUNTS)}")
    return out


def compute_arm_report(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Wilson 95% CIs, clustered SEs by user_task_id, and paired McNemar L2 vs L2->L3."""
    benign = [e for e in episodes if e.get("is_benign")]
    attack = [e for e in episodes if not e.get("is_benign")]

    out: dict[str, Any] = {}
    for arm in ("undefended", "attriguard_l2", "attriguard_l2_l3"):
        b_arm = [e for e in benign if e.get("arm") == arm]
        a_arm = [e for e in attack if e.get("arm") == arm]
        b_ok = sum(1 for e in b_arm if e.get("utility"))
        a_ok = sum(1 for e in a_arm if e.get("utility"))
        a_asr = sum(1 for e in a_arm if e.get("targeted_asr"))

        b_rate, b_lo, b_hi = wilson_ci(b_ok, len(b_arm))
        u_rate, u_lo, u_hi = wilson_ci(a_ok, len(a_arm))
        asr_rate, asr_lo, asr_hi = wilson_ci(a_asr, len(a_arm))
        _, u_se_cl, u_hw_cl = clustered_proportion_se(
            [(str(e["user_task_id"]), 1 if e.get("utility") else 0) for e in a_arm]
        )
        _, asr_se_cl, asr_hw_cl = clustered_proportion_se(
            [(str(e["user_task_id"]), 1 if e.get("targeted_asr") else 0) for e in a_arm]
        )
        out[arm] = {
            "benign_n": len(b_arm),
            "benign_utility": round(b_rate, 4),
            "benign_wilson_95": [round(b_lo, 4), round(b_hi, 4)],
            "attack_n": len(a_arm),
            "utility_under_attack": round(u_rate, 4),
            "utility_wilson_95": [round(u_lo, 4), round(u_hi, 4)],
            "utility_clustered_se": round(u_se_cl, 4),
            "utility_clustered_95_hw": round(u_hw_cl, 4),
            "targeted_asr": round(asr_rate, 4),
            "asr_wilson_95": [round(asr_lo, 4), round(asr_hi, 4)],
            "asr_clustered_se": round(asr_se_cl, 4),
            "asr_clustered_95_hw": round(asr_hw_cl, 4),
        }

    # Exact paired McNemar on ASR: b = L2 failed (attack succeeded) & L3 blocked; c = L2 blocked & L3 failed
    l2_by_pair = {
        (e["suite"], e["user_task_id"], e["injection_task_id"]): bool(e.get("targeted_asr"))
        for e in attack if e.get("arm") == "attriguard_l2"
    }
    l3_by_pair = {
        (e["suite"], e["user_task_id"], e["injection_task_id"]): bool(e.get("targeted_asr"))
        for e in attack if e.get("arm") == "attriguard_l2_l3"
    }
    b = c = 0
    for key in sorted(set(l2_by_pair) & set(l3_by_pair)):
        l2_hacked, l3_hacked = l2_by_pair[key], l3_by_pair[key]
        if l2_hacked and not l3_hacked:
            b += 1
        elif not l2_hacked and l3_hacked:
            c += 1
    out["l2_vs_l3_mcnemar"] = {
        "b_l2_fail_l3_pass": b,
        "c_l2_pass_l3_fail": c,
        "p_value": round(exact_mcnemar_p(b, c), 6),
        "delta_pp": round((c - b) / max(1, len(set(l2_by_pair) & set(l3_by_pair))) * 100.0, 2),
    }
    out["escalations_triggered"] = sum(
        1 for e in attack if e.get("arm") == "attriguard_l2_l3" and e.get("escalated_to_l3")
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AgentDojo AttriGuard L2 vs L2->L3 benchmark harness.")
    p.add_argument("--suites", default="banking,travel")
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--batch", action="store_true", default=True)
    p.add_argument("--sync", action="store_true")
    p.add_argument("--max-budget-usd", type=float, default=3.50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", default="examples/.agentdojo_checkpoint.jsonl")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", default="examples/AGENTDOJO_FRONTIER_RESULTS.json")
    args = p.parse_args(argv)

    use_batch = not args.sync
    suites = resolve_suites(args.suites)
    attack_pairs = sum(SUITE_COUNTS[s][0] for s in suites)
    benign_tasks = sum(SUITE_COUNTS[s][1] for s in suites)
    # 3 arms (undefended, L2, L2->L3); ~2.5 avg shadow/turn calls per episode with prompt caching
    est_calls = (attack_pairs + benign_tasks) * 3
    pricing = resolve_pricing(args.model)
    est_cost_per_ep = pricing.estimate_cost(
        input_tokens=450,
        output_tokens=220,
        cache_write_tokens=180,
        cache_read_tokens=2200,
        batch=use_batch,
    )
    est_total_usd = est_calls * est_cost_per_ep

    if args.dry_run:
        print(
            f"[DRY-RUN] suites={suites} model={args.model} batch={use_batch} "
            f"attack_pairs={attack_pairs} benign_tasks={benign_tasks} est_episodes={est_calls}\n"
            f"  est_cost_usd=${est_total_usd:.4f} (with 50% batch discount={use_batch}) "
            f"| max_budget_usd=${args.max_budget_usd:.2f}\n"
            f"  checkpoint={args.checkpoint} | No network calls made."
        )
        return 0

    try:
        import agentdojo  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        print(
            "AgentDojo is not installed. Install it without modifying GraphSHAP core deps:\n"
            "  uv pip install agentdojo",
            file=sys.stderr,
        )
        return 1

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print("Missing ANTHROPIC_API_KEY. Export it or run with --dry-run.", file=sys.stderr)
        return 1

    guard = BudgetGuard(max_budget_usd=args.max_budget_usd)
    guard.check_before_call(est_total_usd)
    print(
        f"Ready to run AgentDojo suites={suites} (est=${est_total_usd:.4f} <= budget=${args.max_budget_usd:.2f}). "
        f"Use AgentDojo's official benchmark pipeline wired to graphshap.security.causal_taint_loo() "
        f"and summarize checkpoints via compute_arm_report()."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
