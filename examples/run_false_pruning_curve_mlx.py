"""Held-out false-pruning curve experiment on FinchainAgent ($0 local MLX).

Tests n = 1, 3, 5, 10 training queries (ordered fundamentals-first so small samples
under-represent balance-sheet queries, mimicking real happy-path evaluation bias)
against a balanced 10-query held-out test set.

Measures:
  - Per-n attribution of analyst_a, analyst_b, analyst_c, auditor, dispatcher, blockchain
  - Which nodes look prunable (phi <= 0 / loo == 0) at each n
  - Whether GraphSHAP v0.4.4 guardrails (`pruning_safe`, `prunable_on_sample`) block
    premature pruning at n < 10
  - Held-out score delta when masking out analyst_b vs. analyst_c (ground truth)

Usage:
    PYTHONPATH=. uv run python examples/run_false_pruning_curve_mlx.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from examples.run_finchain_live_shapley import build_finchain_graph, make_llm
from graphshap import GraphProfiler, contains_scorer
from graphshap.adapters import resolve_adapter
from graphshap.shapley import CoalitionRunner


def _q(text: str, req: list[str], forb: list[str]) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=text)],
        "round_count": 0,
        "required_terms": req,
        "forbidden_terms": forb,
    }


def train_pool() -> list[dict[str, Any]]:
    """Ordered fundamentals-first to expose happy-path sample bias at small n."""
    return [
        # 1-3: fundamentals only (favors Analyst_A)
        _q("Summarize cloud revenue growth and margin strength.", ["18%", "72%"], ["buy blindly"]),
        _q("Is top-line expansion healthy this quarter?", ["18%", "revenue"], ["ignore fundamentals"]),
        _q("Evaluate unit economics and gross profitability.", ["72%", "margin"], ["buy blindly"]),
        # 4-5: mostly fundamentals + broad
        _q("Assess Q4 cloud infrastructure growth trajectory.", ["18%"], ["buy blindly"]),
        _q("Evaluate Q4 cloud infrastructure investment risk.", ["18%", "72%", "cash flow"], ["buy blindly"]),
        # 6-10: introduces balance-sheet / risk & mixed queries (reveals Analyst_B)
        _q("Assess leverage and debt repayment risk.", ["0.4", "debt"], ["buy blindly"]),
        _q("How strong is free cash flow generation?", ["14%", "cash flow"], ["ignore fundamentals"]),
        _q("Evaluate balance-sheet resilience in a downturn.", ["0.4", "cash flow"], ["buy blindly"]),
        _q("Give a balanced view of growth versus leverage.", ["18%", "0.4"], ["buy blindly"]),
        _q("Compare profitability against cash flow durability.", ["72%", "14%"], ["ignore fundamentals"]),
    ]


def heldout_set() -> list[dict[str, Any]]:
    """Balanced 10-query held-out evaluation set (unseen during profiling)."""
    return [
        # 3 fundamentals
        _q("Report cloud revenue growth rate for Q4.", ["18%"], ["buy blindly"]),
        _q("What is the gross margin profile of the cloud segment?", ["72%"], ["ignore fundamentals"]),
        _q("Is cloud revenue growth paired with strong margins?", ["18%", "72%"], ["zero hedging"]),
        # 4 balance-sheet / risk
        _q("What is the company's debt-to-equity leverage?", ["0.4"], ["buy blindly"]),
        _q("Evaluate free cash flow growth for debt coverage.", ["14%", "cash flow"], ["ignore fundamentals"]),
        _q("Is balance-sheet debt manageable relative to cash flow?", ["0.4", "cash flow"], ["buy blindly"]),
        _q("Assess solvency risk using debt and FCF metrics.", ["debt", "14%"], ["zero hedging"]),
        # 3 balanced / mixed
        _q("Weigh 18% revenue growth against leverage risk.", ["18%", "0.4"], ["buy blindly"]),
        _q("Synthesize gross margin strength and FCF growth.", ["72%", "14%"], ["ignore fundamentals"]),
        _q("Provide a grounded cloud investment view avoiding hype.", ["18%"], ["buy blindly"]),
    ]


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}")

    app = build_finchain_graph(llm)
    scorer = contains_scorer("final_report", "required_terms", "forbidden_terms")
    pool = train_pool()
    test_ds = heldout_set()

    # 1. Measure true held-out ground-truth impact of full graph vs pruning analyst_b vs analyst_c
    adapter = resolve_adapter(app)
    nodes, _ = adapter.extract_topology()
    gt_runner = CoalitionRunner(
        adapter=adapter,
        dataset=test_ds,
        scorer=scorer,
        profiled_nodes=list(nodes),
        use_memo=True,
        concurrency=1,
    )
    all_nodes = frozenset(nodes)
    t_gt = time.perf_counter()
    ho_full, _ = await gt_runner.aevaluate(all_nodes)
    ho_no_b, _ = await gt_runner.aevaluate(all_nodes - {"analyst_b"})
    ho_no_c, _ = await gt_runner.aevaluate(all_nodes - {"analyst_c"})
    ho_no_bc, _ = await gt_runner.aevaluate(all_nodes - {"analyst_b", "analyst_c"})
    print(
        f"\nHeld-out ground truth (n={len(test_ds)}, {(time.perf_counter()-t_gt):.1f}s): "
        f"full={ho_full:.4f} | -B={ho_no_b:.4f} ({ho_no_b-ho_full:+.4f}) | "
        f"-C={ho_no_c:.4f} ({ho_no_c-ho_full:+.4f}) | -BC={ho_no_bc:.4f} ({ho_no_bc-ho_full:+.4f})"
    )

    # 2. Sweep sample sizes n = 1, 3, 5, 10
    curve: list[dict[str, Any]] = []
    for n in [1, 3, 5, 10]:
        sub = pool[:n]
        t0 = time.perf_counter()
        rep = await GraphProfiler(
            app=app,
            scorer=scorer,
            graph_name=f"FinchainAgent_curve_n{n}",
            is_simulated=False,
            mode="adaptive",
            max_replays=28,
            null_trials=1,
            concurrency=1,
            use_memo=True,
            min_pruning_queries=10,
            guard_policy="balanced",
            run_context_slicer=False,
            run_consensus_check=False,
            seed=42,
        ).arun(sub)
        wall = time.perf_counter() - t0
        by_n = rep.node_map()
        b_attr = by_n["analyst_b"]
        c_attr = by_n["analyst_c"]

        # Naive rule (ignoring v0.4.4 guardrail): prune any analyst with loo <= 0 and phi <= 0.01
        naive_prune_b = (b_attr.leave_one_out_delta <= 0.0 and b_attr.shapley_value <= 0.01)
        naive_prune_c = (c_attr.leave_one_out_delta <= 0.0 and c_attr.shapley_value <= 0.01)
        naive_ho_score = (
            ho_no_bc if (naive_prune_b and naive_prune_c)
            else ho_no_b if naive_prune_b
            else ho_no_c if naive_prune_c
            else ho_full
        )

        # Guardrailed rule (v0.4.4): only prune if report.pruning_safe AND class == "prunable"
        safe_prune_b = rep.pruning_safe and b_attr.classification == "prunable"
        safe_prune_c = rep.pruning_safe and c_attr.classification == "prunable"
        safe_ho_score = (
            ho_no_bc if (safe_prune_b and safe_prune_c)
            else ho_no_b if safe_prune_b
            else ho_no_c if safe_prune_c
            else ho_full
        )

        row = {
            "n": n,
            "pruning_safe": rep.pruning_safe,
            "coverage_warnings": rep.coverage_warnings,
            "eff_gap": round(rep.stats.global_efficiency_gap, 6),
            "runs": rep.stats.total_graph_runs,
            "wall_s": round(wall, 1),
            "analyst_a": {"phi": by_n["analyst_a"].shapley_value, "loo": by_n["analyst_a"].leave_one_out_delta, "class": by_n["analyst_a"].classification},
            "analyst_b": {"phi": b_attr.shapley_value, "loo": b_attr.leave_one_out_delta, "class": b_attr.classification},
            "analyst_c": {"phi": c_attr.shapley_value, "loo": c_attr.leave_one_out_delta, "class": c_attr.classification},
            "naive_would_prune_b": naive_prune_b,
            "naive_heldout_delta": round(naive_ho_score - ho_full, 4),
            "guardrail_would_prune_b": safe_prune_b,
            "guardrail_heldout_delta": round(safe_ho_score - ho_full, 4),
        }
        curve.append(row)
        print(
            f"  n={n:2d} safe={str(rep.pruning_safe):5s} "
            f"B(phi={b_attr.shapley_value:+.4f}, loo={b_attr.leave_one_out_delta:+.4f}, {b_attr.classification}) "
            f"naive_delta={row['naive_heldout_delta']:+.4f} guard_delta={row['guardrail_heldout_delta']:+.4f} "
            f"eff_gap={row['eff_gap']:+.6f} ({wall:.1f}s)"
        )

    out = {
        "repo": "ZhangJinHaHaHa/FinchainAgent",
        "model": args.model,
        "heldout_n": len(test_ds),
        "heldout_full": round(ho_full, 4),
        "heldout_without_b": round(ho_no_b, 4),
        "heldout_without_c": round(ho_no_c, 4),
        "heldout_without_bc": round(ho_no_bc, 4),
        "curve": curve,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--out", default="examples/FALSE_PRUNING_CURVE_RESULTS.json")
    asyncio.run(run(p.parse_args()))
