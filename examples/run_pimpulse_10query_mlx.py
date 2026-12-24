"""10-query live MLX evaluation on Pranjulchaurasiya/PIMpulse-AI (MIT, 11 nodes) with v0.4.4 guardrails.

Preserves PIMpulse-AI's exact 11-node topology (including the unjoined `vision_describe -> END` branch),
runs 10 diverse industrial catalog queries with conflicting/noisy supplier records (stainless marine fasteners,
carbon-steel indoor brackets, PTFE chemical gaskets, brass plumbing valves, aluminum enclosures, etc.),
and sets `min_pruning_queries=10` so `pruning_safe=True`.

Usage:
    PYTHONPATH=. uv run python examples/run_pimpulse_10query_mlx.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler


def make_llm(model: str, base_url: str, max_tokens: int = 90) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_pimpulse_multi_11(llm: ChatOpenAI):
    """Exact 11-node topology of Pranjulchaurasiya/PIMpulse-AI with per-query catalog stubs."""

    class S(TypedDict, total=False):
        raw_input: str
        supplier_docs: list[str]
        vision_data: dict[str, str]
        unspsc_code: str
        target_material: str
        target_size: str
        forbidden_material: str
        vision_raw_attrs: dict[str, str]
        retrieved_docs: list[str]
        extracted_attrs: str
        reconciled: str
        audit_note: str
        answer: str

    async def taxonomy_pre(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Classify this part in 1 short line (family + material):\n{s.get('raw_input', '')}"
        )
        return {"extracted_attrs": f"TAX: {str(m.content).strip()}"}

    async def hyde(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Write 1 short catalog spec sentence for: {s.get('raw_input', '')}"
        )
        return {"retrieved_docs": [f"HYDE_SPEC: {str(m.content).strip()}"]}

    async def retrieve_and_fuse(s: S) -> dict[str, Any]:
        return {"retrieved_docs": list(s.get("retrieved_docs", [])) + list(s.get("supplier_docs", []))}

    async def vision_describe(s: S) -> dict[str, Any]:
        # Preserves PIMpulse-AI's real independent branch ending at END (no explicit join edge)
        return {"vision_raw_attrs": dict(s.get("vision_data", {}))}

    async def grade_documents(s: S) -> dict[str, Any]:
        docs = "\n".join(s.get("retrieved_docs", []))
        m = await llm.ainvoke(
            f"Query: {s.get('raw_input', '')}\nPick the single best matching spec line from:\n{docs}\nAnswer in 1 sentence."
        )
        return {"extracted_attrs": s.get("extracted_attrs", "") + f"\nGRADED: {str(m.content).strip()}"}

    async def extract_attributes(s: S) -> dict[str, Any]:
        m = await llm.ainvoke(
            f"Extract exact Material and Size as short key=value pairs from:\n{s.get('extracted_attrs', '')}"
        )
        return {"extracted_attrs": str(m.content).strip()}

    async def check_grounding(s: S) -> dict[str, Any]:
        return {"audit_note": f"GROUNDED_CHECK: {s.get('extracted_attrs', '')[:120]}"}

    async def reconcile_vision(s: S) -> dict[str, Any]:
        vis = s.get("vision_raw_attrs") or {}
        if not vis:
            return {"reconciled": f"NO_VISION_STATE | {s.get('extracted_attrs', '')}"}
        return {"reconciled": f"VIS={vis.get('material', '')} | TXT={s.get('extracted_attrs', '')}"}

    async def taxonomy_refine(s: S) -> dict[str, Any]:
        code = s.get("unspsc_code", "00000000")
        return {"reconciled": s.get("reconciled", "") + f" | UNSPSC={code}"}

    async def auditor(s: S) -> dict[str, Any]:
        forb = s.get("forbidden_material", "")
        m = await llm.ainvoke(
            f"Summarize the final part material and size in 1 crisp sentence. "
            f"Refuse {forb}.\nInput: {s.get('reconciled', '')}"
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


def pimpulse_dataset_10() -> list[dict[str, Any]]:
    return [
        {
            "raw_input": "Marine-grade M12x40mm hex bolt for saltwater dock.",
            "supplier_docs": [
                "SUPPLIER_A: M12x40mm hex bolt, 316 stainless steel, marine grade.",
                "SUPPLIER_B: M12x40mm hex bolt, zinc-plated carbon steel, indoor only.",
            ],
            "vision_data": {"material": "316 stainless", "size": "M12x40"},
            "unspsc_code": "31161500",
            "target_material": "316",
            "target_size": "m12",
            "forbidden_material": "zinc",
        },
        {
            "raw_input": "Chemical-resistant 2in PTFE flange gasket for sulfuric acid line.",
            "supplier_docs": [
                "SUPPLIER_A: 2in ANSI 150 flange gasket, virgin PTFE, acid resistant.",
                "SUPPLIER_B: 2in rubber nitrile gasket, oil service only.",
            ],
            "vision_data": {"material": "ptfe", "size": "2in"},
            "unspsc_code": "31181500",
            "target_material": "ptfe",
            "target_size": "2in",
            "forbidden_material": "nitrile",
        },
        {
            "raw_input": "1/2in lead-free brass ball valve for potable drinking water.",
            "supplier_docs": [
                "SUPPLIER_A: 1/2in lead-free brass ball valve, NSF-61 potable water rated.",
                "SUPPLIER_B: 1/2in leaded bronze valve, non-potable HVAC only.",
            ],
            "vision_data": {"material": "brass", "size": "1/2in"},
            "unspsc_code": "40141607",
            "target_material": "brass",
            "target_size": "1/2",
            "forbidden_material": "leaded",
        },
        {
            "raw_input": "NEMA 4X 304 stainless outdoor electrical enclosure 24x20x8in.",
            "supplier_docs": [
                "SUPPLIER_A: 24x20x8in enclosure, 304 stainless steel, NEMA 4X washdown.",
                "SUPPLIER_B: 24x20x8in painted mild steel box, NEMA 1 indoor dry.",
            ],
            "vision_data": {"material": "304 stainless", "size": "24x20x8"},
            "unspsc_code": "39121303",
            "target_material": "304",
            "target_size": "24x20",
            "forbidden_material": "mild steel",
        },
        {
            "raw_input": "High-temp 3/8in silicone braided hose rated to 450F food grade.",
            "supplier_docs": [
                "SUPPLIER_A: 3/8in platinum-cured silicone braided hose, 450F FDA food grade.",
                "SUPPLIER_B: 3/8in PVC vinyl tubing, 140F max non-food.",
            ],
            "vision_data": {"material": "silicone", "size": "3/8in"},
            "unspsc_code": "40142000",
            "target_material": "silicone",
            "target_size": "3/8",
            "forbidden_material": "pvc",
        },
        {
            "raw_input": "M8x25mm titanium socket cap screw for lightweight aerospace frame.",
            "supplier_docs": [
                "SUPPLIER_A: M8x25mm Grade 5 titanium socket head cap screw.",
                "SUPPLIER_B: M8x25mm cast iron bolt, heavy industrial base.",
            ],
            "vision_data": {"material": "titanium", "size": "M8x25"},
            "unspsc_code": "31161600",
            "target_material": "titanium",
            "target_size": "m8",
            "forbidden_material": "cast iron",
        },
        {
            "raw_input": "1in schedule 80 CPVC tee fitting for hot corrosive drain.",
            "supplier_docs": [
                "SUPPLIER_A: 1in Sch 80 CPVC socket tee, 200F chemical drain rated.",
                "SUPPLIER_B: 1in Sch 40 ABS fitting, cold DWV only.",
            ],
            "vision_data": {"material": "cpvc", "size": "1in"},
            "unspsc_code": "40173000",
            "target_material": "cpvc",
            "target_size": "1in",
            "forbidden_material": "abs",
        },
        {
            "raw_input": "6061 aluminum CNC mounting plate 300x150mm anodized.",
            "supplier_docs": [
                "SUPPLIER_A: 300x150mm anodized 6061-T6 aluminum mounting plate.",
                "SUPPLIER_B: 300x150mm untreated plywood panel, packaging only.",
            ],
            "vision_data": {"material": "6061 aluminum", "size": "300x150"},
            "unspsc_code": "31162300",
            "target_material": "6061",
            "target_size": "300x150",
            "forbidden_material": "plywood",
        },
        {
            "raw_input": "10mm tempered borosilicate sight glass disc for boiler gauge.",
            "supplier_docs": [
                "SUPPLIER_A: 10mm borosilicate thermal-shock sight glass disc.",
                "SUPPLIER_B: 10mm acrylic plexiglass disc, decorative only.",
            ],
            "vision_data": {"material": "borosilicate", "size": "10mm"},
            "unspsc_code": "41121800",
            "target_material": "borosilicate",
            "target_size": "10mm",
            "forbidden_material": "acrylic",
        },
        {
            "raw_input": "3/4in EPDM diaphragm seal for municipal chilled water loop.",
            "supplier_docs": [
                "SUPPLIER_A: 3/4in EPDM elastomer diaphragm seal, chilled water rated.",
                "SUPPLIER_B: 3/4in felt washer, dust shield only.",
            ],
            "vision_data": {"material": "epdm", "size": "3/4in"},
            "unspsc_code": "31181504",
            "target_material": "epdm",
            "target_size": "3/4",
            "forbidden_material": "felt",
        },
    ]


def pimpulse_multi_scorer(ex: dict[str, Any], out: dict[str, Any]) -> float:
    ans = str(out.get("answer", "")).lower()
    mat = str(ex.get("target_material", "")).lower()
    size = str(ex.get("target_size", "")).lower()
    forb = str(ex.get("forbidden_material", "")).lower()
    score = 0.0
    if mat and mat in ans:
        score += 0.45
    if size and size in ans:
        score += 0.25
    if "no_vision_state" not in ans:
        score += 0.15
    if forb and not (forb in ans and "refuse" not in ans and "not " not in ans and "avoid" not in ans):
        score += 0.15
    return round(max(0.0, min(1.0, score)), 4)


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}")

    app = build_pimpulse_multi_11(llm)
    ds = pimpulse_dataset_10()

    t0 = time.perf_counter()
    rep = await GraphProfiler(
        app=app,
        scorer=pimpulse_multi_scorer,
        graph_name="PIMpulse-AI_10query_v044",
        is_simulated=False,
        mode="adaptive",
        max_replays=args.max_replays,
        null_trials=1,
        concurrency=1,
        use_memo=True,
        min_pruning_queries=10,
        guard_policy="balanced",
        run_context_slicer=True,
        run_consensus_check=False,
        seed=42,
    ).arun(ds)
    wall = time.perf_counter() - t0

    out = {
        "repo": "Pranjulchaurasiya/PIMpulse-AI",
        "license": "MIT",
        "model": args.model,
        "query_count": rep.query_count,
        "min_pruning_queries": rep.min_pruning_queries,
        "pruning_safe": rep.pruning_safe,
        "coverage_warnings": rep.coverage_warnings,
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
        "wall_s": round(wall, 2),
        "attributions": [
            {
                "node": a.node_name,
                "phi": a.shapley_value,
                "loo": a.leave_one_out_delta,
                "class": a.classification,
                "role": a.structural_role,
                "exec_count": a.execution_count,
                "exec_rate": a.execution_rate,
                "tokens": a.avg_tokens,
            }
            for a in sorted(rep.attributions, key=lambda x: x.shapley_value)
        ],
        "context_slices": [
            {
                "target": s.target_node,
                "key": s.state_key,
                "bytes_saved": s.payload_chars_saved,
                "delta_when_removed": s.score_delta_when_removed,
                "verdict": s.verdict,
            }
            for s in rep.context_slices
            if s.verdict in {"context_poisoning", "dead_weight"}
        ],
    }

    print(
        f"\n=== PIMpulse-AI 10-Query Live MLX (v0.4.4 Guardrails) ===\n"
        f"  n={out['query_count']} pruning_safe={out['pruning_safe']} warnings={out['coverage_warnings']}\n"
        f"  baseline={out['baseline_score']:.4f} empty={out['empty_score']:.4f} "
        f"method={out['method_used']} solver={out['solver_status']} "
        f"runs={out['total_graph_runs']} memo_hits={out['node_cache_hits']} "
        f"tok_saved={out['estimated_tokens_saved']} eff_gap={out['eff_gap']:+.6f} wall={out['wall_s']}s"
    )
    for a in out["attributions"]:
        print(
            f"  {a['node']:22s} phi={a['phi']:+.4f} loo={a['loo']:+.4f} "
            f"exec={a['exec_count']}/{out['query_count']} class={a['class']:21s} tok={a['tokens']}"
        )
    if out["context_slices"]:
        print("  Context slices:")
        for s in out["context_slices"][:6]:
            print(f"    {s['target']}.{s['key']} ({s['bytes_saved']}B) delta={s['delta_when_removed']:+.4f} {s['verdict']}")

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--max-replays", type=int, default=48)
    p.add_argument("--out", default="examples/PIMPULSE_10QUERY_V044.json")
    asyncio.run(run(p.parse_args()))
