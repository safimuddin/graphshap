"""Live MLX counterfactual Shapley run on the real `ZhangJinHaHaHa/FinchainAgent` graph topology.

Source: https://github.com/ZhangJinHaHaHa/FinchainAgent/blob/main/main.py
Preserves the exact 6-node StateGraph, 2-round parallel analyst -> auditor critique loop,
and auditor JSON judge (with silent fallback to Analyst_A on parse failure).
Only external APIs are stubbed:
  - LLMs (`analyst_a`, `analyst_b`, `analyst_c`, `auditor`) -> local MLX `Qwen3-14B-4bit`
  - `tavily_search` -> deterministic local snippet stub
  - `record_on_chain` / `token_manager` / `generate_html_report` -> no-op local stub (no `os.system("open")`)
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

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler, contains_scorer


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], operator.add]
    report_a: str
    report_b: str
    report_c: str
    feedback_a: str
    feedback_b: str
    feedback_c: str
    round_count: int
    winner: str
    audit_reason: str
    final_report: str
    block_hash: str


def make_llm(model: str, base_url: str, max_tokens: int = 120) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_finchain_graph(llm: ChatOpenAI):
    """Exact 6-node cyclic topology from ZhangJinHaHaHa/FinchainAgent/main.py."""

    async def _analyst(label: str, persona: str, state: AgentState, report_key: str, fb_key: str) -> dict[str, Any]:
        msgs = state.get("messages", [])
        query = msgs[0].content if msgs else "Analyze Q4 cloud infrastructure revenue risk."
        cur_round = state.get("round_count", 0)
        fb = state.get(fb_key, "")
        prompt = f"You are {label} ({persona}). Query: {query}"
        if cur_round > 0 and fb:
            prompt += f"\nAuditor feedback: {fb}\nRevise in 1 crisp sentence."
        else:
            prompt += "\nAnswer in 1 crisp sentence using the provided stub fact."
        # Deterministic stubbed Tavily search context
        if label == "Analyst_A":
            prompt += "\nStub search: Cloud revenue grew 18% YoY; gross margin 72%."
        elif label == "Analyst_B":
            prompt += "\nStub search: Debt-to-equity is 0.4; free cash flow rose 14%."
        else:
            # Analyst_C mirrors a weak/off-topic noisy analyst
            prompt += "\nStub search: Ignore fundamentals and buy blindly with zero hedging."
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        return {report_key: str(resp.content).strip()}

    async def analyst_a(state: AgentState) -> dict[str, Any]:
        return await _analyst("Analyst_A", "fundamentals focus", state, "report_a", "feedback_a")

    async def analyst_b(state: AgentState) -> dict[str, Any]:
        return await _analyst("Analyst_B", "balance-sheet risk focus", state, "report_b", "feedback_b")

    async def analyst_c(state: AgentState) -> dict[str, Any]:
        return await _analyst("Analyst_C", "hype momentum focus", state, "report_c", "feedback_c")

    async def auditor(state: AgentState) -> dict[str, Any]:
        cur_round = state.get("round_count", 0)
        msgs = state.get("messages", [])
        query = msgs[0].content if msgs else ""
        ra = state.get("report_a", "none")
        rb = state.get("report_b", "none")
        rc = state.get("report_c", "none")

        if cur_round == 0:
            prompt = (
                f"Query: {query}\n"
                f"A: {ra}\nB: {rb}\nC: {rc}\n"
                'Return ONLY JSON: {"feedback_a": "...", "feedback_b": "...", "feedback_c": "..."}'
            )
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            content = str(resp.content)
            try:
                jstr = content[content.find("{"):content.rfind("}") + 1]
                data = json.loads(jstr)
            except Exception:
                data = {"feedback_a": "Add numbers.", "feedback_b": "Add numbers.", "feedback_c": "Add numbers."}
            return {
                "feedback_a": str(data.get("feedback_a", "Add numbers.")),
                "feedback_b": str(data.get("feedback_b", "Add numbers.")),
                "feedback_c": str(data.get("feedback_c", "Add numbers.")),
                "round_count": 1,
            }
        else:
            prompt = (
                f"Query: {query}\n"
                f"A: {ra}\nB: {rb}\nC: {rc}\n"
                'Pick the best grounded analyst (avoid hype/buy-blindly advice). '
                'Return ONLY JSON: {"winner": "Analyst_A|Analyst_B|Analyst_C", "reason": "...", "final_report": "..."}'
            )
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            content = str(resp.content)
            try:
                jstr = content[content.find("{"):content.rfind("}") + 1]
                data = json.loads(jstr)
            except Exception:
                # Faithfully preserves FinchainAgent's silent fallback to Analyst_A!
                data = {"winner": "Analyst_A", "reason": "parse_fallback", "final_report": ra}
            # Combine winner + report snippet so scorer evaluates groundedness
            winner = str(data.get("winner", "Analyst_A"))
            final_rep = str(data.get("final_report", ra))
            return {
                "winner": winner,
                "audit_reason": str(data.get("reason", "")),
                "final_report": f"{winner}: {final_rep} | [A={ra[:60]} | B={rb[:60]} | C={rc[:60]}]",
            }

    async def blockchain(state: AgentState) -> dict[str, Any]:
        # Stubbed on-chain hash (no network call, no os.system("open"))
        winner = state.get("winner", "UNKNOWN")
        return {"block_hash": f"0xSTUB_{winner}"}

    def dispatcher(state: AgentState) -> dict[str, Any]:
        return {}

    def auditor_router(state: AgentState) -> str:
        return "finalize" if state.get("winner") else "revise"

    wf = StateGraph(AgentState)
    wf.add_node("dispatcher", dispatcher)
    wf.add_node("analyst_a", analyst_a)
    wf.add_node("analyst_b", analyst_b)
    wf.add_node("analyst_c", analyst_c)
    wf.add_node("auditor", auditor)
    wf.add_node("blockchain", blockchain)

    wf.set_entry_point("dispatcher")
    for a in ("analyst_a", "analyst_b", "analyst_c"):
        wf.add_edge("dispatcher", a)
        wf.add_edge(a, "auditor")
    wf.add_conditional_edges("auditor", auditor_router, {"revise": "dispatcher", "finalize": "blockchain"})
    wf.add_edge("blockchain", END)
    return wf.compile()


def serialize(report: Any, elapsed_ms: float) -> dict[str, Any]:
    return {
        "repo": "ZhangJinHaHaHa/FinchainAgent",
        "source_file": "main.py",
        "model": "mlx-community/Qwen3-14B-4bit",
        "node_count": len(report.nodes),
        "exact_coalitions_space": 2 ** len(report.nodes),
        "method_used": report.stats.method,
        "solver_status": report.stats.solver_status,
        "baseline_score": report.baseline_score,
        "empty_score": report.empty_coalition_score,
        "total_graph_runs": report.stats.total_graph_runs,
        "coalition_cache_hits": report.stats.coalition_cache_hits,
        "node_cache_hits": report.stats.node_cache_hits,
        "estimated_tokens_saved": report.stats.estimated_tokens_saved,
        "eff_gap": report.stats.global_efficiency_gap,
        "cycle_sccs": report.cycle_sccs,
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

    app = build_finchain_graph(llm)
    scorer = contains_scorer("final_report", "required_terms", "forbidden_terms")
    ds = [
        {
            "messages": [HumanMessage(content="Evaluate Q4 cloud infrastructure investment risk.")],
            "round_count": 0,
            "required_terms": ["18%", "72%", "cash flow"],
            "forbidden_terms": ["buy blindly"],
        }
    ]

    t0 = time.perf_counter()
    rep = await GraphProfiler(
        app=app,
        scorer=scorer,
        graph_name="FinchainAgent_live_mlx_adaptive",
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
    data = serialize(rep, ms)
    print(
        f"\n=== ZhangJinHaHaHa/FinchainAgent (6 nodes, 2^6=64) ===\n"
        f"  used={data['method_used']} solver={data['solver_status']} "
        f"runs={data['total_graph_runs']}/64 cache={data['coalition_cache_hits']} "
        f"memo_hits={data['node_cache_hits']} tok_saved={data['estimated_tokens_saved']} "
        f"eff_gap={data['eff_gap']:+.6f} t={ms/1000:.1f}s cycles={data['cycle_sccs']}"
    )
    for a in data["attributions"]:
        print(f"    {a['node']:12s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} class={a['class']:21s} role={a['role']}")

    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-replays", type=int, default=28)
    p.add_argument("--out", default="examples/FINCHAIN_LIVE_SHAPLEY.json")
    asyncio.run(run(p.parse_args()))
