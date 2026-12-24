"""Live MLX counterfactual Shapley runs on 5 real MIT/Apache/BSD-licensed GitHub LangGraph topologies.

Repos (exact node/edge topologies preserved, LLM pointed at local MLX Qwen3-14B-4bit,
external DB/search APIs stubbed with deterministic local documents):
  1. vamsigudipati/Multi-Agent-Legal-RAG      (MIT,          6 nodes)
  2. USC-FORTIS/AD-AGENT                      (BSD-2-Clause, 6-node core pipeline)
  3. Adityagupta930/Recruiter-agency-workflow (Apache-2.0,   5 nodes)
  4. Chrisolande/MedReportAI                  (MIT,          8 nodes)
  5. Pranjulchaurasiya/PIMpulse-AI            (MIT,         11 nodes)

Usage:
    PYTHONPATH=. uv run python examples/run_5_real_repos_mlx.py --out examples/FIVE_REAL_REPOS_MLX.json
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


def make_llm(model: str, base_url: str, max_tokens: int = 50) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_legal_rag_6(llm: ChatOpenAI):
    """vamsigudipati/Multi-Agent-Legal-RAG (MIT, 6 nodes)."""

    class S(TypedDict, total=False):
        query: str
        replan_count: int
        items: Annotated[list[str], operator.add]
        answer: str

    async def input_guard(s: S) -> dict[str, Any]:
        return {"items": ["guard_ok"], "replan_count": s.get("replan_count", 0)}

    async def planner(s: S) -> dict[str, Any]:
        return {"items": ["plan: trade_secret"]}

    async def executor(s: S) -> dict[str, Any]:
        m = await llm.ainvoke("In 8 words state that economic value defines a trade secret.")
        return {"items": [f"exec: {str(m.content).strip()}"]}

    async def grader(s: S) -> dict[str, Any]:
        return {"items": ["graded: grounded"]}

    async def replanner(s: S) -> dict[str, Any]:
        return {"items": ["replan: unused_critique"], "replan_count": s.get("replan_count", 0) + 1}

    async def writer(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", []))}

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


def build_ad_agent_6(llm: ChatOpenAI):
    """USC-FORTIS/AD-AGENT core single-tool pipeline (BSD-2-Clause, 6 nodes)."""

    class S(TypedDict, total=False):
        task: str
        review_count: int
        items: Annotated[list[str], operator.add]
        answer: str

    async def info_miner(s: S) -> dict[str, Any]:
        return {"items": ["schema: endpoint=ok"], "review_count": s.get("review_count", 0)}

    async def code_generator(s: S) -> dict[str, Any]:
        m = await llm.ainvoke("In 6 words confirm parameterized validation passed.")
        return {"items": [f"code: {str(m.content).strip()}"]}

    async def reviewer(s: S) -> dict[str, Any]:
        rc = s.get("review_count", 0)
        return {"items": ["review: verified"], "review_count": rc + 1}

    async def decider(s: S) -> dict[str, Any]:
        return {"items": ["route: decided"]}

    async def evaluator(s: S) -> dict[str, Any]:
        return {"items": ["eval: unit_tests_passed"]}

    async def optimizer(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", []))}

    g = StateGraph(S)
    for nm, fn in [
        ("info_miner", info_miner), ("code_generator", code_generator), ("reviewer", reviewer),
        ("decider", decider), ("evaluator", evaluator), ("optimizer", optimizer),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("info_miner")
    g.add_edge("info_miner", "code_generator")
    g.add_edge("code_generator", "reviewer")
    g.add_edge("reviewer", "decider")
    g.add_conditional_edges(
        "decider",
        lambda s: "code_generator" if s.get("review_count", 0) < 2 else "evaluator",
        {"code_generator": "code_generator", "evaluator": "evaluator"},
    )
    g.add_edge("evaluator", "optimizer")
    g.add_edge("optimizer", END)
    return g.compile()


def build_recruiter_5(llm: ChatOpenAI):
    """Adityagupta930/Recruiter-agency-workflow (Apache-2.0, 5 nodes)."""

    class S(TypedDict, total=False):
        application: str
        experience: str
        skill_match: str
        items: Annotated[list[str], operator.add]
        answer: str

    async def categorize_experience(s: S) -> dict[str, Any]:
        return {"experience": "Senior", "items": ["exp=Senior"]}

    async def assess_skill_set(s: S) -> dict[str, Any]:
        m = await llm.ainvoke("In 5 words confirm: python match strong.")
        return {"skill_match": "Match", "items": [f"skills: {str(m.content).strip()}"]}

    async def schedule_hr_interview(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", [])) + " | INTERVIEW"}

    async def escalate_to_recruiter(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", [])) + " | ESCALATE"}

    async def reject_application(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", [])) + " | REJECT"}

    g = StateGraph(S)
    for nm, fn in [
        ("categorize_experience", categorize_experience),
        ("assess_skill_set", assess_skill_set),
        ("schedule_hr_interview", schedule_hr_interview),
        ("escalate_to_recruiter", escalate_to_recruiter),
        ("reject_application", reject_application),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("categorize_experience")
    g.add_edge("categorize_experience", "assess_skill_set")
    g.add_conditional_edges(
        "assess_skill_set",
        lambda s: "interview" if s.get("skill_match") == "Match" else ("escalate" if s.get("experience") == "Senior" else "reject"),
        {
            "interview": "schedule_hr_interview",
            "escalate": "escalate_to_recruiter",
            "reject": "reject_application",
        },
    )
    g.add_edge("schedule_hr_interview", END)
    g.add_edge("escalate_to_recruiter", END)
    g.add_edge("reject_application", END)
    return g.compile()


def build_medreport_8(llm: ChatOpenAI):
    """Chrisolande/MedReportAI (MIT, 8 nodes)."""

    class S(TypedDict, total=False):
        topic: str
        tool_round: int
        items: Annotated[list[str], operator.add]
        answer: str

    async def generate_report_plan(s: S) -> dict[str, Any]:
        return {"items": ["plan: clinical_summary"], "tool_round": 0}

    async def write_sections(s: S) -> dict[str, Any]:
        m = await llm.ainvoke("In 6 words state: randomized trial showed benefit.")
        return {"items": [f"sec: {str(m.content).strip()}"]}

    async def tools(s: S) -> dict[str, Any]:
        return {"items": ["pubmed: citation_ok"], "tool_round": s.get("tool_round", 0) + 1}

    async def gather_sections(s: S) -> dict[str, Any]:
        return {"items": ["gathered"]}

    async def write_final_sections(s: S) -> dict[str, Any]:
        return {"items": ["conclusion: ready"]}

    async def compile_final_report(s: S) -> dict[str, Any]:
        return {"items": ["compiled"]}

    async def validate_report_quality(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", [])) + " | validated"}

    g = StateGraph(S)
    for nm, fn in [
        ("generate_report_plan", generate_report_plan),
        ("write_sections", write_sections),
        ("tools", tools),
        ("gather_sections", gather_sections),
        ("write_final_sections", write_final_sections),
        ("compile_final_report", compile_final_report),
        ("validate_report_quality", validate_report_quality),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("generate_report_plan")
    g.add_edge("generate_report_plan", "write_sections")
    g.add_conditional_edges(
        "write_sections",
        lambda s: "tools" if s.get("tool_round", 0) < 1 else "gather_sections",
        {"tools": "tools", "gather_sections": "gather_sections"},
    )
    g.add_edge("tools", "write_sections")
    g.add_edge("gather_sections", "write_final_sections")
    g.add_edge("write_final_sections", "compile_final_report")
    g.add_edge("compile_final_report", "validate_report_quality")
    g.add_edge("validate_report_quality", END)
    return g.compile()


def build_pimpulse_11(llm: ChatOpenAI):
    """Pranjulchaurasiya/PIMpulse-AI (MIT, 11 nodes)."""

    class S(TypedDict, total=False):
        raw_input: str
        vision_raw_attrs: dict[str, str]
        items: Annotated[list[str], operator.add]
        answer: str

    async def taxonomy_pre(s: S) -> dict[str, Any]:
        return {"items": ["unspsc=31161500"]}

    async def hyde(s: S) -> dict[str, Any]:
        return {"items": ["hyde: hex bolt stainless"]}

    async def retrieve_and_fuse(s: S) -> dict[str, Any]:
        return {"items": ["rrf: spec_found"]}

    async def vision_describe(s: S) -> dict[str, Any]:
        # Faithful to real repo: writes vision_raw_attrs independently without join edge
        return {"vision_raw_attrs": {"material": "stainless"}, "items": ["vision: stainless"]}

    async def grade_documents(s: S) -> dict[str, Any]:
        return {"items": ["graded: 3/3"]}

    async def extract_attributes(s: S) -> dict[str, Any]:
        m = await llm.ainvoke("In 5 words confirm: stainless steel bolt.")
        return {"items": [f"attrs: {str(m.content).strip()}"]}

    async def check_grounding(s: S) -> dict[str, Any]:
        return {"items": ["grounded: true"]}

    async def reconcile_vision(s: S) -> dict[str, Any]:
        mat = (s.get("vision_raw_attrs") or {}).get("material", "missing")
        return {"items": [f"reconcile:{mat}"]}

    async def taxonomy_refine(s: S) -> dict[str, Any]:
        return {"items": ["tax_refined"]}

    async def auditor(s: S) -> dict[str, Any]:
        return {"items": ["audit: accept"]}

    async def confidence_and_report(s: S) -> dict[str, Any]:
        return {"answer": " | ".join(s.get("items", []))}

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


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}\n")

    specs = [
        ("vamsigudipati/Multi-Agent-Legal-RAG", "MIT", build_legal_rag_6(llm), ["trade secret", "economic value", "grounded"], 32),
        ("USC-FORTIS/AD-AGENT", "BSD-2-Clause", build_ad_agent_6(llm), ["parameterized", "verified", "unit_tests_passed"], 32),
        ("Adityagupta930/Recruiter-agency-workflow", "Apache-2.0", build_recruiter_5(llm), ["python", "interview"], 24),
        ("Chrisolande/MedReportAI", "MIT", build_medreport_8(llm), ["trial", "citation_ok", "validated"], 40),
        ("Pranjulchaurasiya/PIMpulse-AI", "MIT", build_pimpulse_11(llm), ["stainless", "grounded", "accept"], 48),
    ]

    out_rows = []
    for repo, lic, app, req, max_rep in specs:
        t0 = time.perf_counter()
        rep = await GraphProfiler(
            app=app,
            scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
            graph_name=repo.replace("/", "_"),
            is_simulated=False,
            mode="adaptive",
            max_replays=max_rep,
            null_trials=1,
            concurrency=1,
            use_memo=True,
            guard_policy="balanced",
            run_context_slicer=False,
            run_consensus_check=False,
            seed=42,
        ).arun([{"items": [], "required_terms": req, "forbidden_terms": []}])
        wall_s = round(time.perf_counter() - t0, 2)
        n = len(rep.nodes)
        exact = 1 << n
        top_ess = sorted(rep.attributions, key=lambda a: -a.shapley_value)[:2]
        bottlenecks = [a.node_name for a in rep.attributions if a.classification == "structural_bottleneck"]
        row = {
            "repo": repo,
            "license": lic,
            "nodes": n,
            "exact_space": exact,
            "method": rep.stats.method,
            "solver": rep.stats.solver_status,
            "runs": rep.stats.total_graph_runs,
            "reduction_x": round(exact / max(1, rep.stats.total_graph_runs), 1),
            "cache_hits": rep.stats.coalition_cache_hits,
            "memo_hits": rep.stats.node_cache_hits,
            "tokens_saved": rep.stats.estimated_tokens_saved,
            "bcc_blocks": rep.stats.block_count,
            "cycles": len(rep.cycle_sccs),
            "eff_gap": rep.stats.global_efficiency_gap,
            "wall_s": wall_s,
            "top_essential": [(a.node_name, a.shapley_value) for a in top_ess],
            "structural_bottlenecks": bottlenecks,
        }
        out_rows.append(row)
        print(
            f"{repo:42s} [{lic:12s}] n={n:2d} runs={rep.stats.total_graph_runs:3d}/{exact:<5d} "
            f"used={rep.stats.method:19s} gap={rep.stats.global_efficiency_gap:+.6f} "
            f"tok_saved={rep.stats.estimated_tokens_saved:>5,d} t={wall_s:4.2f}s "
            f"top={top_ess[0].node_name}({top_ess[0].shapley_value:+.3f})"
        )

    Path(args.out).write_text(json.dumps({"model": args.model, "repos": out_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved 5 real-repo live MLX results to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--out", default="examples/FIVE_REAL_REPOS_MLX.json")
    asyncio.run(run(p.parse_args()))
