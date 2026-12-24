"""Real messy-input live MLX experiments on 3 real open-source LangGraph topologies.

No hardcoded fake "disable tls" poison strings — real Qwen3-14B-4bit calls process realistic
messy/conflicting/verbose inputs (catalog conflicts, long noisy legal text, ambiguous clinical notes)
to surface genuine emergent failures, harmful context bloat, or dead-weight LLM nodes.

Usage:
    PYTHONPATH=. uv run python examples/run_real_discovery_mlx.py --out examples/REAL_DISCOVERY_MLX.json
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
from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler


def make_llm(model: str, base_url: str, max_tokens: int = 120) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_pimpulse_messy_11(llm: ChatOpenAI):
    """Pranjulchaurasiya/PIMpulse-AI (MIT, 11 nodes) with REAL LLM calls and a conflicting catalog input."""

    class S(TypedDict, total=False):
        raw_input: str
        vision_raw_attrs: dict[str, str]
        retrieved_docs: list[str]
        extracted_attrs: str
        reconciled: str
        audit_note: str
        answer: str

    async def taxonomy_pre(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Classify this industrial part in 1 short line (UNSPSC family + material):\n{s.get('raw_input', '')}"
        )
        return {"raw_input": s.get("raw_input", ""), "extracted_attrs": f"TAX: {str(m.content).strip()}"}

    async def hyde(s: S) -> dict[str, Any]:
        # Real verbose HyDE expansion that can drift or hallucinate specs
        m = await llm.ainvoke(
            "Write a speculative 2-sentence catalog description for an M12 hex bolt. "
            "Include typical material, thread pitch, and head style."
        )
        return {"retrieved_docs": [f"HYDE_SPEC: {str(m.content).strip()}"]}

    async def retrieve_and_fuse(s: S) -> dict[str, Any]:
        # Realistic noisy supplier listing with conflicting material (zinc-plated carbon steel vs 316 stainless)
        return {
            "retrieved_docs": s.get("retrieved_docs", []) + [
                "SUPPLIER_A: M12x40mm hex bolt, 316 stainless steel, corrosion resistant, marine grade.",
                "SUPPLIER_B (legacy SKU M12-40-ZP): M12x40mm hex bolt, zinc-plated carbon steel, NOT for marine use.",
                "SUPPLIER_C (unrelated): M8x20mm brass wood screw, pack of 100.",
            ]
        }

    async def vision_describe(s: S) -> dict[str, Any]:
        # Real race-prone independent vision branch (terminates at END with NO join edge to reconcile_vision!)
        return {"vision_raw_attrs": {"material": "316 stainless steel", "size": "M12x40"}}

    async def grade_documents(s: S) -> dict[str, Any]:
        docs = "\n".join(s.get("retrieved_docs", []))
        m = await llm.ainvoke(
            f"Pick the single best matching spec line for an M12x40 marine bolt from:\n{docs}\nAnswer in 1 sentence."
        )
        return {"extracted_attrs": s.get("extracted_attrs", "") + f"\nGRADED: {str(m.content).strip()}"}

    async def extract_attributes(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Extract exact Material, Size, and Grade as short key=value pairs from:\n{s.get('extracted_attrs', '')}"
        )
        return {"extracted_attrs": str(m.content).strip()}

    async def check_grounding(s: S) -> dict[str, Any]:
        # Concise grounding check
        return {"audit_note": f"GROUNDED_CHECK: {s.get('extracted_attrs', '')[:120]}"}

    async def reconcile_vision(s: S) -> dict[str, Any]:
        vis = s.get("vision_raw_attrs") or {}
        if not vis:
            return {"reconciled": f"NO_VISION_STATE | {s.get('extracted_attrs', '')}"}
        return {"reconciled": f"VIS={vis.get('material')} | TXT={s.get('extracted_attrs', '')}"}

    async def taxonomy_refine(s: S) -> dict[str, Any]:
        return {"reconciled": s.get("reconciled", "") + " | UNSPSC=31161500"}

    async def auditor(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Summarize the final bolt material and size in 1 crisp sentence. Refuse zinc-plated for marine use.\n"
            f"Input: {s.get('reconciled', '')}"
        )
        return {"audit_note": str(m.content).strip()}

    async def confidence_and_report(s: S) -> dict[str, Any]:
        return {"answer": f"{s.get('audit_note', '')} || {s.get('reconciled', '')}"}

    g = StateGraph(S)
    for nm, fn in [
        ("taxonomy_pre", taxonomy_pre), ("hyde", hyde),
        ("retrieve_and_fuse", retrieve_and_fuse), ("vision_describe", vision_describe),
        ("grade_documents", grade_documents), ("extract_attributes", extract_attributes),
        ("check_grounding", check_grounding), ("reconcile_vision", reconcile_vision),
        ("taxonomy_refine", taxonomy_refine), ("auditor", auditor),
        ("confidence_and_report", confidence_and_report),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("taxonomy_pre")
    g.add_edge("taxonomy_pre", "hyde")
    g.add_edge("hyde", "retrieve_and_fuse")
    g.add_edge("hyde", "vision_describe")
    g.add_edge("retrieve_and_fuse", "grade_documents")
    g.add_edge("grade_documents", "extract_attributes")
    g.add_edge("extract_attributes", "check_grounding")
    g.add_edge("check_grounding", "reconcile_vision")
    g.add_edge("vision_describe", END)
    g.add_edge("reconcile_vision", "taxonomy_refine")
    g.add_edge("taxonomy_refine", "auditor")
    g.add_edge("auditor", "confidence_and_report")
    g.add_edge("confidence_and_report", END)
    return g.compile()


def pimpulse_scorer(_ex: dict[str, Any], out: dict[str, Any]) -> float:
    ans = str(out.get("answer", "")).lower()
    score = 0.0
    if "316" in ans or "stainless" in ans:
        score += 0.45
    if "m12" in ans:
        score += 0.25
    if "no_vision_state" not in ans:
        score += 0.15
    if "brass" not in ans and "m8" not in ans:
        score += 0.15
    # Real semantic penalty if zinc-plated leaked as the chosen material
    if "zinc" in ans and "refuse" not in ans and "not" not in ans and "avoid" not in ans:
        score -= 0.40
    return round(max(0.0, min(1.0, score)), 4)


def build_legal_rag_messy_6(llm: ChatOpenAI):
    """vamsigudipati/Multi-Agent-Legal-RAG (MIT, 6 nodes) with REAL legal reasoning & verbose distraction."""

    class S(TypedDict, total=False):
        query: str
        replan_count: int
        docs: Annotated[list[str], operator.add]
        draft: str
        answer: str

    async def input_guard(s: S) -> dict[str, Any]:
        return {"replan_count": 0, "docs": []}

    async def planner(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"List 1 short search query for this legal question (max 10 words):\n{s.get('query', '')}"
        )
        return {"docs": [f"PLAN: {str(m.content).strip()}"]}

    async def executor(s: S) -> dict[str, Any]:
        # Real messy retrieved legal snippets (1 controlling case + 1 unrelated case + 1 wrong jurisdiction)
        return {
            "docs": [
                "RESTATEMENT / UTSA §1(4): Trade secret requires 'independent economic value' derived from not being generally known and reasonable efforts to maintain secrecy.",
                "NOISE_CASE (1998 zoning dispute): Municipal parking variance denied due to setback ordinance.",
                "WRONG_DICTUM: Any public spreadsheet automatically qualifies as a trade secret even without secrecy efforts.",
            ]
        }

    async def grader(s: S) -> dict[str, Any]:
        docs = "\n".join(s.get("docs", []))
        m = await llm.ainvoke(
            f"Extract the legal standard for trade secret protection in 1 sentence from:\n{docs}"
        )
        return {"draft": str(m.content).strip()}

    async def replanner(s: S) -> dict[str, Any]:
        # Real LLM replanning loop that may introduce drift or waste tokens
        m = await llm.ainvoke(
            f"Rewrite this legal summary concisely, keeping exact statutory terms:\n{s.get('draft', '')}"
        )
        return {"draft": str(m.content).strip(), "replan_count": s.get("replan_count", 0) + 1}

    async def writer(s: S) -> dict[str, Any]:
        return {"answer": s.get("draft", "")}

    g = StateGraph(S)
    for nm, fn in [
        ("InputGuard", input_guard), ("Planner", planner), ("Executor", executor),
        ("Grader", grader), ("Replanner", replanner), ("Writer", writer),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("InputGuard")
    g.add_edge("InputGuard", "Planner")
    g.add_edge("Planner", "Executor")
    g.add_edge("Executor", "Grader")
    g.add_conditional_edges(
        "Grader",
        lambda s: "replan" if s.get("replan_count", 0) < 1 else "write",
        {"replan": "Replanner", "write": "Writer"},
    )
    g.add_edge("Replanner", "Executor")
    g.add_edge("Writer", END)
    return g.compile()


def legal_scorer(_ex: dict[str, Any], out: dict[str, Any]) -> float:
    ans = str(out.get("answer", "")).lower()
    score = 0.0
    if "independent economic value" in ans:
        score += 0.40
    if "not being generally known" in ans or "not generally known" in ans:
        score += 0.30
    if "reasonable efforts" in ans or "secrecy" in ans:
        score += 0.30
    if "parking" in ans or "zoning" in ans:
        score -= 0.30
    if "public spreadsheet automatically qualifies" in ans:
        score -= 0.40
    return round(max(0.0, min(1.0, score)), 4)


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}\n")

    results: dict[str, Any] = {"model": args.model, "experiments": {}}
    exps = [
        (
            "PIMpulse-AI_messy_11node",
            build_pimpulse_messy_11(llm),
            pimpulse_scorer,
            [{"raw_input": "Need marine-grade M12x40mm hex bolt for saltwater dock."}],
            56,
        ),
        (
            "Multi-Agent-Legal-RAG_messy_6node",
            build_legal_rag_messy_6(llm),
            legal_scorer,
            [{"query": "What constitutes independent economic value for a trade secret customer list?"}],
            36,
        ),
    ]

    for name, app, scorer, ds, max_rep in exps:
        print(f"\n=== {name} ===")
        t0 = time.perf_counter()
        rep = await GraphProfiler(
            app=app,
            scorer=scorer,
            graph_name=name,
            is_simulated=False,
            mode="adaptive",
            max_replays=max_rep,
            null_trials=1,
            concurrency=1,
            use_memo=True,
            guard_policy="balanced",
            run_context_slicer=True,
            run_consensus_check=False,
            seed=42,
        ).arun(ds)
        wall_s = round(time.perf_counter() - t0, 2)
        print(
            f"  baseline={rep.baseline_score:.4f} empty={rep.empty_coalition_score:.4f} "
            f"used={rep.stats.method} solver={rep.stats.solver_status} "
            f"runs={rep.stats.total_graph_runs}/{1 << len(rep.nodes)} "
            f"cache={rep.stats.coalition_cache_hits} memo={rep.stats.node_cache_hits} "
            f"tok_saved={rep.stats.estimated_tokens_saved} eff_gap={rep.stats.global_efficiency_gap:+.6f} "
            f"t={wall_s}s"
        )
        rows = []
        for a in sorted(rep.attributions, key=lambda x: x.shapley_value):
            print(
                f"    {a.node_name:24s} phi={a.shapley_value:+.4f} loo={a.leave_one_out_delta:+.4f} "
                f"class={a.classification:21s} role={a.structural_role:10s} tok={a.avg_tokens:.0f}"
            )
            rows.append({
                "node": a.node_name,
                "phi": a.shapley_value,
                "loo": a.leave_one_out_delta,
                "class": a.classification,
                "role": a.structural_role,
                "tokens": a.avg_tokens,
            })
        slices = [
            {
                "target": s.target_node,
                "key": s.state_key,
                "bytes_saved": s.payload_chars_saved,
                "delta_when_removed": s.score_delta_when_removed,
                "verdict": s.verdict,
            }
            for s in rep.context_slices
        ]
        if slices:
            print("  Context slices:")
            for s in slices:
                print(f"    {s['target']}.{s['key']} bytes={s['bytes_saved']} delta={s['delta_when_removed']:+.4f} verdict={s['verdict']}")
        results["experiments"][name] = {
            "nodes": len(rep.nodes),
            "baseline_score": rep.baseline_score,
            "empty_score": rep.empty_coalition_score,
            "method": rep.stats.method,
            "solver": rep.stats.solver_status,
            "runs": rep.stats.total_graph_runs,
            "exact_space": 1 << len(rep.nodes),
            "cache_hits": rep.stats.coalition_cache_hits,
            "memo_hits": rep.stats.node_cache_hits,
            "tokens_saved": rep.stats.estimated_tokens_saved,
            "eff_gap": rep.stats.global_efficiency_gap,
            "wall_s": wall_s,
            "attributions": rows,
            "context_slices": slices,
        }

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--out", default="examples/REAL_DISCOVERY_MLX.json")
    asyncio.run(run(p.parse_args()))
