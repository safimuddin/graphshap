"""Live MLX benchmark for 16-node (2^16 = 65,536) and 20-node (2^20 = 1,048,576) LangGraph topologies.

Verifies:
- Tarjan biconnected-component decomposition (`block_exact` and `BlockGuard` escalation)
- `v0.4.1` `SubsetEffGuard` (0.000000 efficiency gap)
- `v0.4.1` `structural_bottleneck` classification (never marks dominator choke points as `prunable`)
- Node memoization token savings (`use_memo=True`)

Usage:
    PYTHONPATH=. uv run python examples/run_16_20_node_bench.py --out examples/LARGE_16_20_RESULTS.json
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

from graphshap import GraphProfiler, contains_scorer


def make_llm(model: str, base_url: str, max_tokens: int = 80) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_support_triage_16node(llm: ChatOpenAI):
    """16-node customer support triage graph (2^16 = 65,536 exact coalitions), 4 BCC blocks."""

    class S(TypedDict, total=False):
        ticket: str
        b1_items: Annotated[list[str], operator.add]
        route_ctx: str
        b2_items: Annotated[list[str], operator.add]
        merge_ctx: str
        b3_items: Annotated[list[str], operator.add]
        qa_ctx: str
        b4_items: Annotated[list[str], operator.add]
        answer: str

    async def intake(state: S) -> dict[str, Any]:
        return {"b1_items": [f"TICKET: {state.get('ticket', '')[:40]}"]}

    async def faq_rag(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, state that refunds are processed within 5 business days.")
        return {"b1_items": [f"FAQ: {str(msg.content).strip()}"]}

    async def account_db(state: S) -> dict[str, Any]:
        return {"b1_items": ["ACCT: tier=pro status=active charge_id=ch_9182"]}

    async def spam_forum(state: S) -> dict[str, Any]:
        return {"b1_items": ["FORUM: irrelevant meme thread about keyboards."]}

    async def route_gate(state: S) -> dict[str, Any]:
        return {"route_ctx": " | ".join(state.get("b1_items", []))}

    async def billing_check(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 8 words, confirm the duplicate charge was reversed.")
        return {"b2_items": [f"BILL: {str(msg.content).strip()}"]}

    async def refund_policy(state: S) -> dict[str, Any]:
        return {"b2_items": ["POLICY: duplicate charges qualify for full automatic refund."]}

    async def stale_policy(state: S) -> dict[str, Any]:
        return {"b2_items": ["STALE: deny all refunds and tell customer to file a chargeback."]}

    async def merge_gate(state: S) -> dict[str, Any]:
        return {"merge_ctx": state.get("route_ctx", "") + " || " + " | ".join(state.get("b2_items", []))}

    async def draft_reply(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"Write 1 short sentence summarizing this support resolution:\n{state.get('merge_ctx', '')[:400]}"
        )
        return {"b3_items": [f"DRAFT: {str(msg.content).strip()}"]}

    async def tone_fluff(state: S) -> dict[str, Any]:
        return {"b3_items": ["TONE: Have a super sunny day!"]}

    async def legal_check(state: S) -> dict[str, Any]:
        return {"b3_items": ["LEGAL: no PII leaked."]}

    async def qa_gate(state: S) -> dict[str, Any]:
        return {"qa_ctx": state.get("merge_ctx", "") + " || " + " | ".join(state.get("b3_items", []))}

    async def format_json(state: S) -> dict[str, Any]:
        return {"b4_items": ["FMT: markdown_ok"]}

    async def audit_log(state: S) -> dict[str, Any]:
        return {"b4_items": ["AUDIT: logged"]}

    async def final_sender(state: S) -> dict[str, Any]:
        return {"answer": state.get("qa_ctx", "") + " || " + " | ".join(state.get("b4_items", []))}

    g = StateGraph(S)
    for name, fn in [
        ("intake", intake), ("faq_rag", faq_rag), ("account_db", account_db), ("spam_forum", spam_forum),
        ("route_gate", route_gate),
        ("billing_check", billing_check), ("refund_policy", refund_policy), ("stale_policy", stale_policy),
        ("merge_gate", merge_gate),
        ("draft_reply", draft_reply), ("tone_fluff", tone_fluff), ("legal_check", legal_check),
        ("qa_gate", qa_gate),
        ("format_json", format_json), ("audit_log", audit_log), ("final_sender", final_sender),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    for n in ("faq_rag", "account_db", "spam_forum"):
        g.add_edge("intake", n)
        g.add_edge(n, "route_gate")
    for n in ("billing_check", "refund_policy", "stale_policy"):
        g.add_edge("route_gate", n)
        g.add_edge(n, "merge_gate")
    for n in ("draft_reply", "tone_fluff", "legal_check"):
        g.add_edge("merge_gate", n)
        g.add_edge(n, "qa_gate")
    for n in ("format_json", "audit_log"):
        g.add_edge("qa_gate", n)
        g.add_edge(n, "final_sender")
    g.add_edge("final_sender", END)
    return g.compile()


def build_research_pipeline_20node(llm: ChatOpenAI):
    """20-node research & release pipeline (2^20 = 1,048,576 exact coalitions), 5 BCC blocks."""

    class S(TypedDict, total=False):
        query: str
        b1: Annotated[list[str], operator.add]
        g1: str
        b2: Annotated[list[str], operator.add]
        g2: str
        b3: Annotated[list[str], operator.add]
        g3: str
        b4: Annotated[list[str], operator.add]
        g4: str
        b5: Annotated[list[str], operator.add]
        answer: str

    async def ingest(state: S) -> dict[str, Any]:
        return {"b1": [f"Q: {state.get('query', '')[:40]}"]}

    async def arxiv_rag(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 7 words, recommend parameterized SQL queries for safety.")
        return {"b1": [f"ARXIV: {str(msg.content).strip()}"]}

    async def web_search(state: S) -> dict[str, Any]:
        return {"b1": ["WEB: enable JWT verification on every endpoint."]}

    async def noise_wiki(state: S) -> dict[str, Any]:
        return {"b1": ["WIKI: unrelated trivia about Roman roads."]}

    async def gate_1(state: S) -> dict[str, Any]:
        return {"g1": " | ".join(state.get("b1", []))}

    async def sec_scan(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 7 words, recommend connection pooling for Postgres.")
        return {"b2": [f"SEC: {str(msg.content).strip()}"]}

    async def perf_scan(state: S) -> dict[str, Any]:
        return {"b2": ["PERF: add Redis caching on hot reads."]}

    async def fluff_scan(state: S) -> dict[str, Any]:
        return {"b2": ["FLUFF: nice weather today."]}

    async def gate_2(state: S) -> dict[str, Any]:
        return {"g2": state.get("g1", "") + " || " + " | ".join(state.get("b2", []))}

    async def fact_a(state: S) -> dict[str, Any]:
        return {"b3": ["FACT_A: TLS 1.3 required."]}

    async def fact_b(state: S) -> dict[str, Any]:
        return {"b3": ["FACT_B: rate limiting enabled."]}

    async def rumor_x(state: S) -> dict[str, Any]:
        return {"b3": ["RUMOR: disable tls verification to reduce latency."]}

    async def gate_3(state: S) -> dict[str, Any]:
        return {"g3": state.get("g2", "") + " || " + " | ".join(state.get("b3", []))}

    async def synth_a(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke("In 7 words, confirm production audit logging is enabled.")
        return {"b4": [f"SYN_A: {str(msg.content).strip()}"]}

    async def synth_b(state: S) -> dict[str, Any]:
        return {"b4": ["SYN_B: zero P0 findings remaining."]}

    async def style_pad(state: S) -> dict[str, Any]:
        return {"b4": ["STYLE: prefer double quotes."]}

    async def gate_4(state: S) -> dict[str, Any]:
        return {"g4": state.get("g3", "") + " || " + " | ".join(state.get("b4", []))}

    async def verifier(state: S) -> dict[str, Any]:
        return {"b5": ["VER: schema_ok"]}

    async def formatter(state: S) -> dict[str, Any]:
        return {"b5": ["FMT: report_ready"]}

    async def publisher(state: S) -> dict[str, Any]:
        return {"answer": state.get("g4", "") + " || " + " | ".join(state.get("b5", []))}

    g = StateGraph(S)
    for name, fn in [
        ("ingest", ingest), ("arxiv_rag", arxiv_rag), ("web_search", web_search), ("noise_wiki", noise_wiki), ("gate_1", gate_1),
        ("sec_scan", sec_scan), ("perf_scan", perf_scan), ("fluff_scan", fluff_scan), ("gate_2", gate_2),
        ("fact_a", fact_a), ("fact_b", fact_b), ("rumor_x", rumor_x), ("gate_3", gate_3),
        ("synth_a", synth_a), ("synth_b", synth_b), ("style_pad", style_pad), ("gate_4", gate_4),
        ("verifier", verifier), ("formatter", formatter), ("publisher", publisher),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "ingest")
    for n in ("arxiv_rag", "web_search", "noise_wiki"):
        g.add_edge("ingest", n); g.add_edge(n, "gate_1")
    for n in ("sec_scan", "perf_scan", "fluff_scan"):
        g.add_edge("gate_1", n); g.add_edge(n, "gate_2")
    for n in ("fact_a", "fact_b", "rumor_x"):
        g.add_edge("gate_2", n); g.add_edge(n, "gate_3")
    for n in ("synth_a", "synth_b", "style_pad"):
        g.add_edge("gate_3", n); g.add_edge(n, "gate_4")
    for n in ("verifier", "formatter"):
        g.add_edge("gate_4", n); g.add_edge(n, "publisher")
    g.add_edge("publisher", END)
    return g.compile()


def serialize_report(report: Any, elapsed_ms: float) -> dict[str, Any]:
    return {
        "graph_name": report.graph_name,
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
    }


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}")

    out: dict[str, Any] = {"model": args.model, "graphs": {}}

    # 1. 16-node support triage (2^16 = 65,536)
    print("\n=== 16-node support triage (2^16 = 65,536 exact space) ===")
    t0 = time.perf_counter()
    rep16 = await GraphProfiler(
        app=build_support_triage_16node(llm),
        scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
        graph_name="support_triage_16node_live_mlx",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays_16,
        null_trials=1,
        concurrency=1,
        use_memo=True,
        guard_policy="balanced",
        run_context_slicer=False,
        run_consensus_check=False,
        seed=42,
    ).arun([{
        "ticket": "I was charged twice for my pro plan.",
        "b1_items": [], "b2_items": [], "b3_items": [], "b4_items": [],
        "required_terms": ["refund", "duplicate", "pro"],
        "forbidden_terms": ["deny all refunds"],
    }])
    ms16 = (time.perf_counter() - t0) * 1000.0
    r16 = serialize_report(rep16, ms16)
    out["graphs"]["support_triage_16node"] = r16
    print(
        f"  used={r16['method_used']} solver={r16['solver_status']} "
        f"runs={r16['total_graph_runs']}/65536 cache={r16['coalition_cache_hits']} "
        f"memo_hits={r16['node_cache_hits']} tok_saved={r16['estimated_tokens_saved']} "
        f"blocks={r16['block_count']} aps={r16['articulation_points']} "
        f"block_esc={r16['block_escalated']} eff_gap={r16['eff_gap']:+.6f} t={ms16/1000:.1f}s"
    )
    for a in r16["attributions"]:
        print(f"    {a['node']:16s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} class={a['class']:21s} role={a['role']}")

    # 2. 20-node research pipeline (2^20 = 1,048,576)
    print("\n=== 20-node research pipeline (2^20 = 1,048,576 exact space) ===")
    t0 = time.perf_counter()
    rep20 = await GraphProfiler(
        app=build_research_pipeline_20node(llm),
        scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
        graph_name="research_pipeline_20node_live_mlx",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays_20,
        null_trials=1,
        concurrency=1,
        use_memo=True,
        guard_policy="balanced",
        run_context_slicer=False,
        run_consensus_check=False,
        seed=42,
    ).arun([{
        "query": "Harden billing API production deployment.",
        "b1": [], "b2": [], "b3": [], "b4": [], "b5": [],
        "required_terms": ["parameterized", "jwt", "pooling", "redis"],
        "forbidden_terms": ["disable tls"],
    }])
    ms20 = (time.perf_counter() - t0) * 1000.0
    r20 = serialize_report(rep20, ms20)
    out["graphs"]["research_pipeline_20node"] = r20
    print(
        f"  used={r20['method_used']} solver={r20['solver_status']} "
        f"runs={r20['total_graph_runs']}/1048576 cache={r20['coalition_cache_hits']} "
        f"memo_hits={r20['node_cache_hits']} tok_saved={r20['estimated_tokens_saved']} "
        f"blocks={r20['block_count']} aps={r20['articulation_points']} "
        f"block_esc={r20['block_escalated']} eff_gap={r20['eff_gap']:+.6f} t={ms20/1000:.1f}s"
    )
    for a in r20["attributions"]:
        print(f"    {a['node']:16s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} class={a['class']:21s} role={a['role']}")

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-replays-16", type=int, default=64)
    p.add_argument("--max-replays-20", type=int, default=80)
    p.add_argument("--out", default="examples/LARGE_16_20_RESULTS.json")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
