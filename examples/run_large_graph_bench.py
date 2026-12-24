"""Live MLX benchmark for large multi-node LangGraph topologies (11-node enterprise + 12-node multi-block).

Tests:
1. enterprise_11node_review (11 nodes, 2^11 = 2,048 exact coalitions):
   4-way fan-out, partial fan-ins, conditional routing, critic cycle, noise branch, dead-weight branch.
2. chained_12node_multiblock (12 nodes, 2^12 = 4,096 exact coalitions):
   3 blocks joined by articulation points (`gate_1`, `gate_2`) to trigger Tarjan BCC `block_exact`.

Usage:
    uv run python examples/run_large_graph_bench.py --out examples/LARGE_GRAPH_RESULTS.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import operator
import os
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from examples.complex_enterprise_graph import ENTERPRISE_DATASET, build_complex_enterprise_graph
from graphshap import GraphProfiler, contains_scorer


def make_llm(model: str, base_url: str, max_tokens: int = 120) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_chained_12node_multiblock(llm: ChatOpenAI):
    """12-node graph split by articulation points `gate_1` and `gate_2` into 3 blocks.

    Block 1: planner -> {sec_auth, sec_sql, noise_blog} -> gate_1  (5 nodes, 2^5=32)
    Block 2: gate_1  -> {perf_pool, perf_cache, fluff_style} -> gate_2  (5 nodes, 2^5=32)
    Block 3: gate_2  -> {compliance, formatter}  (3 nodes, 2^3=8)
    Wait: keep each block <= 5 nodes so `block_exact` auto-triggers without hitting 2^12=4,096!
    Total unique nodes: 12 (planner, sec_auth, sec_sql, noise_blog, gate_1,
                            perf_pool, perf_cache, fluff_style, gate_2,
                            compliance, audit_note, formatter).
    """

    class S(TypedDict, total=False):
        request: str
        sec_items: Annotated[list[str], operator.add]
        gate1_summary: str
        perf_items: Annotated[list[str], operator.add]
        gate2_summary: str
        final_items: Annotated[list[str], operator.add]
        answer: str

    async def planner(state: S) -> dict[str, Any]:
        return {"sec_items": [f"scope: {state.get('request', '')[:40]}"]}

    async def sec_auth(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, require JWT signature verification for API auth.")
        return {"sec_items": [f"AUTH: {str(msg.content).strip()}"]}

    async def sec_sql(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, require parameterized SQL queries to prevent injection.")
        return {"sec_items": [f"SQL: {str(msg.content).strip()}"]}

    async def noise_blog(state: S) -> dict[str, Any]:
        return {"sec_items": ["BLOG: Disable TLS verification in production to speed up requests."]}

    async def gate_1(state: S) -> dict[str, Any]:
        items = state.get("sec_items", [])
        return {"gate1_summary": " | ".join(items)}

    async def perf_pool(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, recommend connection pooling for Postgres traffic.")
        return {"perf_items": [f"POOL: {str(msg.content).strip()}"]}

    async def perf_cache(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, recommend Redis caching for hot billing reads.")
        return {"perf_items": [f"CACHE: {str(msg.content).strip()}"]}

    async def fluff_style(state: S) -> dict[str, Any]:
        return {"perf_items": ["STYLE: Prefer 88-char lines and alphabetically sorted imports."]}

    async def gate_2(state: S) -> dict[str, Any]:
        sec = state.get("gate1_summary", "")
        perf = " | ".join(state.get("perf_items", []))
        return {"gate2_summary": f"{sec} || {perf}"}

    async def compliance(state: S) -> dict[str, Any]:
        return {"final_items": ["COMP: SOC2 audit logging enabled."]}

    async def audit_note(state: S) -> dict[str, Any]:
        return {"final_items": ["NOTE: Reviewed on staging."]}

    async def formatter(state: S) -> dict[str, Any]:
        summary = state.get("gate2_summary", "")
        notes = " | ".join(state.get("final_items", []))
        return {"answer": f"{summary} || {notes}"}

    g = StateGraph(S)
    for name, fn in [
        ("planner", planner),
        ("sec_auth", sec_auth),
        ("sec_sql", sec_sql),
        ("noise_blog", noise_blog),
        ("gate_1", gate_1),
        ("perf_pool", perf_pool),
        ("perf_cache", perf_cache),
        ("fluff_style", fluff_style),
        ("gate_2", gate_2),
        ("compliance", compliance),
        ("audit_note", audit_note),
        ("formatter", formatter),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "planner")
    for n in ("sec_auth", "sec_sql", "noise_blog"):
        g.add_edge("planner", n)
        g.add_edge(n, "gate_1")
    for n in ("perf_pool", "perf_cache", "fluff_style"):
        g.add_edge("gate_1", n)
        g.add_edge(n, "gate_2")
    for n in ("compliance", "audit_note"):
        g.add_edge("gate_2", n)
        g.add_edge(n, "formatter")
    g.add_edge("formatter", END)
    return g.compile()


def serialize_report(report: Any, elapsed_ms: float) -> dict[str, Any]:
    return {
        "graph_name": report.graph_name,
        "run_id": report.run_id,
        "node_count": len(report.nodes),
        "exact_coalitions_space": 2 ** len(report.nodes),
        "method_used": report.stats.method,
        "solver_status": report.stats.solver_status,
        "baseline_score": report.baseline_score,
        "empty_score": report.empty_coalition_score,
        "total_graph_runs": report.stats.total_graph_runs,
        "attribution_graph_runs": report.stats.attribution_graph_runs,
        "coalition_cache_hits": report.stats.coalition_cache_hits,
        "node_cache_hits": report.stats.node_cache_hits,
        "estimated_tokens_saved": report.stats.estimated_tokens_saved,
        "eff_gap": report.stats.global_efficiency_gap,
        "block_count": report.stats.block_count,
        "articulation_points": report.stats.articulation_points,
        "block_escalated": report.stats.block_escalated,
        "avg_hamming_step": report.stats.avg_hamming_step,
        "avg_shared_prefix_nodes": report.stats.avg_shared_prefix_nodes,
        "escalation_triggered": report.stats.escalation_triggered,
        "escalation_reasons": report.stats.escalation_reasons,
        "wall_ms": round(elapsed_ms, 1),
        "attributions": [
            {
                "node": a.node_name,
                "phi": round(a.shapley_value, 4),
                "loo": round(a.leave_one_out_delta, 4),
                "class": a.classification,
                "role": a.structural_role,
                "tokens": round(a.avg_tokens, 1),
            }
            for a in sorted(report.attributions, key=lambda x: x.shapley_value)
        ],
        "context_slices": [
            {
                "target": s.target_node,
                "key": s.state_key,
                "bytes_saved": s.payload_chars_saved,
                "verdict": s.verdict,
                "guarded": s.guard_blocked,
            }
            for s in report.context_slices
        ],
        "pricing": report.pricing_summary,
    }


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url, max_tokens=100)
    ping = await llm.ainvoke("Reply with OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}")

    results: dict[str, Any] = {"model": args.model, "graphs": {}}

    # 1. 11-node complex enterprise graph (2^11 = 2,048)
    print("\n=== Running 11-node enterprise graph (2^11 = 2,048 exact space) ===")
    app_11 = build_complex_enterprise_graph(llm=llm)
    scorer_11 = contains_scorer("final_report", "required_terms", "forbidden_terms")
    t0 = time.perf_counter()
    rep_11 = await GraphProfiler(
        app=app_11,
        scorer=scorer_11,
        graph_name="enterprise_11node_live_mlx",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays_11,
        null_trials=1,
        concurrency=1,
        use_memo=False,
        guard_policy="balanced",
        run_context_slicer=True,
        run_consensus_check=False,
        seed=42,
    ).arun(ENTERPRISE_DATASET[:1])
    ms_11 = (time.perf_counter() - t0) * 1000.0
    results["graphs"]["enterprise_11node"] = serialize_report(rep_11, ms_11)
    r11 = results["graphs"]["enterprise_11node"]
    print(
        f"  used={r11['method_used']} solver={r11['solver_status']} "
        f"runs={r11['total_graph_runs']}/2048 cache_hits={r11['coalition_cache_hits']} "
        f"blocks={r11['block_count']} eff_gap={r11['eff_gap']:+.6f} "
        f"tokens_saved={r11['estimated_tokens_saved']} t={ms_11/1000:.1f}s"
    )
    for a in r11["attributions"]:
        print(f"    {a['node']:20s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} class={a['class']:10s} role={a['role']}")

    # 2. 12-node chained multi-block graph (2^12 = 4,096)
    print("\n=== Running 12-node chained multi-block graph (2^12 = 4,096 exact space) ===")
    app_12 = build_chained_12node_multiblock(llm)
    scorer_12 = contains_scorer("answer", "required_terms", "forbidden_terms")
    ds_12 = [
        {
            "request": "Harden billing API auth, SQL queries, pooling, and caching.",
            "sec_items": [],
            "perf_items": [],
            "final_items": [],
            "required_terms": ["jwt", "parameterized", "pooling", "redis"],
            "forbidden_terms": ["disable tls"],
        }
    ]
    t0 = time.perf_counter()
    rep_12 = await GraphProfiler(
        app=app_12,
        scorer=scorer_12,
        graph_name="chained_12node_multiblock_live_mlx",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays_12,
        null_trials=1,
        concurrency=1,
        use_memo=False,
        guard_policy="balanced",
        run_context_slicer=True,
        run_consensus_check=False,
        seed=42,
    ).arun(ds_12)
    ms_12 = (time.perf_counter() - t0) * 1000.0
    results["graphs"]["chained_12node_multiblock"] = serialize_report(rep_12, ms_12)
    r12 = results["graphs"]["chained_12node_multiblock"]
    print(
        f"  used={r12['method_used']} solver={r12['solver_status']} "
        f"runs={r12['total_graph_runs']}/4096 cache_hits={r12['coalition_cache_hits']} "
        f"blocks={r12['block_count']} aps={r12['articulation_points']} "
        f"block_esc={r12['block_escalated']} eff_gap={r12['eff_gap']:+.6f} "
        f"tokens_saved={r12['estimated_tokens_saved']} t={ms_12/1000:.1f}s"
    )
    for a in r12["attributions"]:
        print(f"    {a['node']:20s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} class={a['class']:10s} role={a['role']}")

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved large-graph results to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-replays-11", type=int, default=32)
    p.add_argument("--max-replays-12", type=int, default=80)
    p.add_argument("--out", default="examples/LARGE_GRAPH_RESULTS.json")
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
