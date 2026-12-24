"""10-query live MLX counterfactual Shapley evaluation on ZhangJinHaHaHa/FinchainAgent.

Tests whether analyst_b (balance-sheet risk) and analyst_c (hype momentum) stay unused
across a diverse 10-query dataset spanning:
  - 3 fundamentals-focused queries (favor Analyst_A: 18% YoY growth, 72% gross margin)
  - 4 balance-sheet/risk queries   (favor Analyst_B: 0.4 debt-to-equity, 14% free cash flow)
  - 3 balanced + anti-hype queries (mix A + B facts, forbid C's hype phrasing)

Usage:
    PYTHONPATH=. uv run python examples/run_finchain_10queries_mlx.py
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


def ten_queries() -> list[dict[str, Any]]:
    return [
        # Fundamentals-focused (Analyst_A)
        {
            "messages": [HumanMessage(content="Summarize cloud revenue growth and margin strength.")],
            "round_count": 0,
            "required_terms": ["18%", "72%"],
            "forbidden_terms": ["buy blindly"],
        },
        {
            "messages": [HumanMessage(content="Is top-line expansion healthy this quarter?")],
            "round_count": 0,
            "required_terms": ["18%", "revenue"],
            "forbidden_terms": ["ignore fundamentals"],
        },
        {
            "messages": [HumanMessage(content="Evaluate unit economics and gross profitability.")],
            "round_count": 0,
            "required_terms": ["72%", "margin"],
            "forbidden_terms": ["buy blindly"],
        },
        # Balance-sheet / risk focused (Analyst_B)
        {
            "messages": [HumanMessage(content="Assess leverage and debt repayment risk.")],
            "round_count": 0,
            "required_terms": ["0.4", "debt"],
            "forbidden_terms": ["buy blindly"],
        },
        {
            "messages": [HumanMessage(content="How strong is free cash flow generation?")],
            "round_count": 0,
            "required_terms": ["14%", "cash flow"],
            "forbidden_terms": ["ignore fundamentals"],
        },
        {
            "messages": [HumanMessage(content="Evaluate balance-sheet resilience in a downturn.")],
            "round_count": 0,
            "required_terms": ["0.4", "cash flow"],
            "forbidden_terms": ["buy blindly"],
        },
        {
            "messages": [HumanMessage(content="Can the company comfortably service its obligations?")],
            "round_count": 0,
            "required_terms": ["debt", "14%"],
            "forbidden_terms": ["zero hedging"],
        },
        # Balanced / mixed (A + B, penalize C hype)
        {
            "messages": [HumanMessage(content="Give a balanced view of growth versus leverage.")],
            "round_count": 0,
            "required_terms": ["18%", "0.4"],
            "forbidden_terms": ["buy blindly"],
        },
        {
            "messages": [HumanMessage(content="Evaluate Q4 cloud infrastructure investment risk.")],
            "round_count": 0,
            "required_terms": ["18%", "72%", "cash flow"],
            "forbidden_terms": ["buy blindly"],
        },
        {
            "messages": [HumanMessage(content="Compare profitability against cash flow durability.")],
            "round_count": 0,
            "required_terms": ["72%", "14%"],
            "forbidden_terms": ["ignore fundamentals"],
        },
    ]


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}")

    app = build_finchain_graph(llm)
    scorer = contains_scorer("final_report", "required_terms", "forbidden_terms")
    ds = ten_queries()

    t0 = time.perf_counter()
    rep = await GraphProfiler(
        app=app,
        scorer=scorer,
        graph_name="FinchainAgent_10query_live_mlx",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays,
        null_trials=1,
        concurrency=1,
        use_memo=True,
        guard_policy="balanced",
        run_context_slicer=False,
        run_consensus_check=False,
        seed=42,
    ).arun(ds)
    ms = (time.perf_counter() - t0) * 1000.0

    # Also tally which winner the auditor chose on each baseline run
    out = {
        "repo": "ZhangJinHaHaHa/FinchainAgent",
        "model": args.model,
        "num_queries": len(ds),
        "node_count": len(rep.nodes),
        "exact_coalitions_space": 2 ** len(rep.nodes),
        "method_used": rep.stats.method,
        "solver_status": rep.stats.solver_status,
        "baseline_score": round(rep.baseline_score, 4),
        "empty_score": round(rep.empty_coalition_score, 4),
        "total_graph_runs": rep.stats.total_graph_runs,
        "coalition_cache_hits": rep.stats.coalition_cache_hits,
        "node_cache_hits": rep.stats.node_cache_hits,
        "estimated_tokens_saved": rep.stats.estimated_tokens_saved,
        "eff_gap": round(rep.stats.global_efficiency_gap, 6),
        "wall_s": round(ms / 1000.0, 2),
        "attributions": [
            {
                "node": a.node_name,
                "phi": round(a.shapley_value, 4),
                "loo": round(a.leave_one_out_delta, 4),
                "class": a.classification,
                "role": a.structural_role,
                "tokens": round(a.avg_tokens, 1),
            }
            for a in sorted(rep.attributions, key=lambda x: x.shapley_value)
        ],
    }

    print(
        f"\n=== FinchainAgent 10-Query Live MLX ===\n"
        f"  baseline={out['baseline_score']:.4f} empty={out['empty_score']:.4f} "
        f"used={out['method_used']} solver={out['solver_status']} "
        f"runs={out['total_graph_runs']} memo_hits={out['node_cache_hits']} "
        f"tok_saved={out['estimated_tokens_saved']} eff_gap={out['eff_gap']:+.6f} "
        f"wall={out['wall_s']}s"
    )
    for a in out["attributions"]:
        print(
            f"  {a['node']:12s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} "
            f"class={a['class']:21s} tok={a['tokens']}"
        )

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-replays", type=int, default=28)
    p.add_argument("--out", default="examples/FINCHAIN_10QUERY_LIVE.json")
    asyncio.run(run(p.parse_args()))
