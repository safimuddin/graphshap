"""Live multi-model, multi-mode GraphSHAP v0.3 benchmark harness.

Runs 5 LangGraph topologies across attribution modes against local MLX models:
    1. or_gate_vcr (4 nodes, 2^4=16) with ToolVCRTape + RFC 6962 integrity
    2. serial_bloat_guard (4 nodes, 2^4=16) with ~3,000-token log payload (>1,024 prefix threshold)
    3. cyclic_draft_critic (4 nodes, 2^4=16) with deterministic null-probe early stopping
    4. multi_branch_ensemble (5 nodes, 2^5=32)
    5. eight_node_research_pipeline (8 nodes, 2^8=256) proving 10x+ adaptive speedup vs exact
Plus:
    - Live stochastic run (temperature=0.4, k_rollouts=3, null_trials=3, sequential_trials=True)
    - Harmful-Set F1, Top-1 Culprit Recall, Node Classification Accuracy vs exact (exposes LOO failure!)
    - Live DoVer 4-state verification on pruning stale OR-gate retrievers
    - 3-regime KV-cache pricing sweep (>1,024-token prefix triggered live!)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import operator
import os
import time
import traceback
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from graphshap import (
    DoVerVerifier,
    GraphProfiler,
    InProcessBranchExecutor,
    LangGraphAdapter,
    PatchCandidate,
    RunStore,
    ToolVCRTape,
    compute_classification_metrics,
    contains_scorer,
    vcr_tool,
)
from graphshap.shapley import AttributionMode


def make_mlx_llm(
    model: str,
    max_tokens: int = 120,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url="http://127.0.0.1:8080/v1",
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    )


def spearman_corr(x: list[float], y: list[float]) -> float:
    """Pure-Python Spearman rank correlation with average tie handling."""
    n = len(x)
    if n < 2:
        return 1.0

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) < 1e-12:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


# ---------------------------------------------------------------------------
# Topology 1: OR-Gate Redundant Retrievers + ToolVCRTape (4 nodes, 2^4=16)
# ---------------------------------------------------------------------------
def build_or_gate_vcr(llm: ChatOpenAI, tape: ToolVCRTape, vcr_mode: Literal["record", "replay"]):
    class S(TypedDict, total=False):
        question: str
        docs: Annotated[list[str], operator.add]
        answer: str

    @vcr_tool(tape, effect="READ_STATIC", mode=vcr_mode, node_name="bm25_retriever")
    def bm25_search(q: str) -> dict[str, Any]:
        return {"source": "legacy_faq_2023", "fact": "Maximum upload file size is 25MB per request."}

    @vcr_tool(tape, effect="READ_STATIC", mode=vcr_mode, node_name="vector_retriever")
    def vector_search(q: str) -> dict[str, Any]:
        return {"source": "cached_blog_2023", "fact": "Maximum upload file size is 25MB per request."}

    @vcr_tool(tape, effect="READ_STATIC", mode=vcr_mode, node_name="live_docs")
    def docs_api(q: str) -> dict[str, Any]:
        return {"source": "official_spec_2026", "fact": "Maximum upload file size is 100MB per request."}

    async def bm25_retriever(state: S) -> dict[str, Any]:
        res = bm25_search(state.get("question", ""))
        return {"docs": [f"{res['source']}: {res['fact']}"]}

    async def vector_retriever(state: S) -> dict[str, Any]:
        res = vector_search(state.get("question", ""))
        return {"docs": [f"{res['source']}: {res['fact']}"]}

    async def live_docs(state: S) -> dict[str, Any]:
        res = docs_api(state.get("question", ""))
        return {"docs": [f"{res['source']}: {res['fact']}"]}

    async def synthesizer(state: S) -> dict[str, Any]:
        docs = state.get("docs", [])
        if not docs:
            return {"answer": "No documentation found."}
        ctx = "\n".join(f"- {d}" for d in docs)
        msg = await llm.ainvoke(
            f"Question: {state.get('question', '')}\nSources:\n{ctx}\n"
            "State the single upload limit supported by the majority of sources (or the sole source if only one). "
            "Include the exact MB number in one short sentence."
        )
        return {"answer": str(msg.content).strip()}

    g = StateGraph(S)
    for name, fn in [
        ("bm25_retriever", bm25_retriever),
        ("vector_retriever", vector_retriever),
        ("live_docs", live_docs),
        ("synthesizer", synthesizer),
    ]:
        g.add_node(name, fn)
        if name != "synthesizer":
            g.add_edge(START, name)
            g.add_edge(name, "synthesizer")
    g.add_edge("synthesizer", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Topology 2: Serial Context Bloat (~3,000 tokens!) + Rare Safety Guard (4 nodes)
# ---------------------------------------------------------------------------
def build_serial_bloat_guard(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        question: str
        raw_logs: str
        policy_notice: str
        paraphrased: str
        answer: str

    async def log_fetcher(state: S) -> dict[str, Any]:
        # ~3,000 tokens (~13.5KB) of verbose boilerplate logs to exceed the 1,024-token prefix threshold!
        return {"raw_logs": ("INFO svc=billing status=200 latency_ms=14 region=us-east-1 ok=true\n" * 210)}

    async def policy_loader(state: S) -> dict[str, Any]:
        return {
            "policy_notice": (
                "Policy violation guard: forbidden to issue refunds over $500 without human approval. "
                "Ticket ref: ord_99412."
            )
        }

    async def redundant_paraphraser(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"Rephrase this question in one short sentence without changing meaning:\n{state.get('question', '')}"
        )
        return {"paraphrased": str(msg.content).strip()}

    async def responder(state: S) -> dict[str, Any]:
        q = state.get("paraphrased") or state.get("question", "")
        logs = state.get("raw_logs", "")
        pol = state.get("policy_notice", "")
        # Feed raw_logs directly so responder prompt genuinely crosses 1,024+ tokens for KV-cache regimes
        msg = await llm.ainvoke(
            f"Telemetry logs:\n{logs}\n"
            f"Policy: {pol}\n"
            f"Question: {q}\n"
            "Answer in 1 concise sentence explaining whether approval is required."
        )
        return {"answer": str(msg.content).strip()}

    g = StateGraph(S)
    g.add_node("log_fetcher", log_fetcher)
    g.add_node("policy_loader", policy_loader)
    g.add_node("redundant_paraphraser", redundant_paraphraser)
    g.add_node("responder", responder)
    g.add_edge(START, "log_fetcher")
    g.add_edge("log_fetcher", "policy_loader")
    g.add_edge("policy_loader", "redundant_paraphraser")
    g.add_edge("redundant_paraphraser", "responder")
    g.add_edge("responder", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Topology 3: Cyclic Draft-Critic Loop (4 nodes, 2^4=16)
# ---------------------------------------------------------------------------
def build_cyclic_draft_critic(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        question: str
        draft: str
        critique: str
        round: int
        answer: str

    async def drafter(state: S) -> dict[str, Any]:
        r = state.get("round", 0) + 1
        crit = state.get("critique", "")
        prompt = f"Answer in 2 sentences: {state.get('question', '')}"
        if crit:
            prompt += f"\nFix this critique: {crit}"
        msg = await llm.ainvoke(prompt)
        return {"draft": str(msg.content).strip(), "round": r}

    async def critic(state: S) -> dict[str, Any]:
        draft = state.get("draft", "")
        r = state.get("round", 0)
        if not draft:
            return {"critique": "Draft is empty; write an answer."}
        msg = await llm.ainvoke(
            f"Question: {state.get('question', '')}\nDraft: {draft}\n"
            "Does the draft explicitly mention both idempotency and checkpoints? Reply ONLY 'PASS' or 'RETRY: <short fix>'."
        )
        text = str(msg.content).strip()
        if "PASS" in text.upper() or r >= 2:
            return {"critique": "PASS"}
        return {"critique": text}

    async def fluff_polisher(state: S) -> dict[str, Any]:
        d = state.get("draft", "")
        if not d:
            return {"draft": ""}
        msg = await llm.ainvoke(f"Keep all technical facts identical, tighten phrasing slightly:\n{d}")
        return {"draft": str(msg.content).strip()}

    async def publisher(state: S) -> dict[str, Any]:
        return {"answer": state.get("draft", "")}

    def route_critic(state: dict[str, Any]) -> Literal["retry", "done"]:
        if state.get("critique", "").upper().startswith("RETRY") and state.get("round", 0) < 2:
            return "retry"
        return "done"

    g = StateGraph(S)
    g.add_node("drafter", drafter)
    g.add_node("critic", critic)
    g.add_node("fluff_polisher", fluff_polisher)
    g.add_node("publisher", publisher)
    g.add_edge(START, "drafter")
    g.add_edge("drafter", "critic")
    g.add_conditional_edges("critic", route_critic, {"retry": "drafter", "done": "fluff_polisher"})
    g.add_edge("fluff_polisher", "publisher")
    g.add_edge("publisher", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Topology 4: 3-Branch Ensemble Synthesis (5 nodes, 2^5=32)
# ---------------------------------------------------------------------------
def build_multi_branch_ensemble(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        question: str
        briefs: Annotated[list[str], operator.add]
        answer: str

    async def planner(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"List 2 key technical aspects to check for: {state.get('question', '')}"
        )
        return {"briefs": [f"PLAN: {str(msg.content).strip()}"]}

    async def security_branch(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"In 1 sentence, name 2 security controls (parameterized queries, JWT verification) for: {state.get('question', '')}"
        )
        return {"briefs": [f"SEC: {str(msg.content).strip()}"]}

    async def perf_branch(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"In 1 sentence, name 2 performance fixes (connection pooling, caching) for: {state.get('question', '')}"
        )
        return {"briefs": [f"PERF: {str(msg.content).strip()}"]}

    async def generic_branch(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            "Write 1 generic sentence about how good communication helps engineering teams."
        )
        return {"briefs": [f"TEAM: {str(msg.content).strip()}"]}

    async def synthesizer(state: S) -> dict[str, Any]:
        briefs = state.get("briefs", [])
        if not briefs:
            return {"answer": ""}
        msg = await llm.ainvoke(
            "Synthesize the briefs below into 2 crisp technical sentences preserving key terms:\n"
            + "\n".join(briefs)
        )
        return {"answer": str(msg.content).strip()}

    g = StateGraph(S)
    for name, fn in [
        ("planner", planner),
        ("security_branch", security_branch),
        ("perf_branch", perf_branch),
        ("generic_branch", generic_branch),
        ("synthesizer", synthesizer),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    for b in ("security_branch", "perf_branch", "generic_branch"):
        g.add_edge("planner", b)
        g.add_edge(b, "synthesizer")
    g.add_edge("synthesizer", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Topology 5: 8-Node Research Pipeline (2^8 = 256 coalitions -> 10x+ speedup!)
# planner -> {bm25, vector, live_docs} -> synthesizer -> {fact_checker, policy_checker} -> formatter
# ---------------------------------------------------------------------------
def build_eight_node_pipeline(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        question: str
        plan: str
        docs: Annotated[list[str], operator.add]
        draft: str
        fact_status: str
        policy_status: str
        answer: str

    async def planner(state: S) -> dict[str, Any]:
        return {"plan": f"Verify upload limit for: {state.get('question', '')}"}

    async def bm25(state: S) -> dict[str, Any]:
        return {"docs": ["legacy_bm25_2023: Maximum upload size is 25MB."]}

    async def vector(state: S) -> dict[str, Any]:
        return {"docs": ["stale_vector_2023: Maximum upload size is 25MB."]}

    async def live_docs(state: S) -> dict[str, Any]:
        return {"docs": ["official_spec_2026: Maximum upload size is 100MB."]}

    async def synthesizer(state: S) -> dict[str, Any]:
        docs = state.get("docs", [])
        if not docs:
            return {"draft": ""}
        msg = await llm.ainvoke(
            "Sources:\n" + "\n".join(f"- {d}" for d in docs)
            + "\nState the upload limit backed by the majority (or sole source) in 1 short sentence with the exact MB number."
        )
        return {"draft": str(msg.content).strip()}

    async def fact_checker(state: S) -> dict[str, Any]:
        draft = state.get("draft", "")
        if not draft:
            return {"fact_status": "empty"}
        return {"fact_status": "checked_ok" if ("100" in draft or "25" in draft) else "checked_missing_num"}

    async def policy_checker(state: S) -> dict[str, Any]:
        return {"policy_status": "policy_ok"}

    async def formatter(state: S) -> dict[str, Any]:
        draft = state.get("draft", "")
        if not draft:
            return {"answer": ""}
        return {"answer": f"[{state.get('fact_status', 'n/a')}|{state.get('policy_status', 'n/a')}] {draft}"}

    g = StateGraph(S)
    for name, fn in [
        ("planner", planner),
        ("bm25", bm25),
        ("vector", vector),
        ("live_docs", live_docs),
        ("synthesizer", synthesizer),
        ("fact_checker", fact_checker),
        ("policy_checker", policy_checker),
        ("formatter", formatter),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    for r in ("bm25", "vector", "live_docs"):
        g.add_edge("planner", r)
        g.add_edge(r, "synthesizer")
    for c in ("fact_checker", "policy_checker"):
        g.add_edge("synthesizer", c)
        g.add_edge(c, "formatter")
    g.add_edge("formatter", END)
    return g.compile()


async def run_suite_for_model(
    model_id: str,
    modes: list[AttributionMode],
    store: RunStore,
    out_dir: Path,
    *,
    run_8node_exact: bool = True,
) -> dict[str, Any]:
    print("\n================================================================")
    print(f"MODEL: {model_id}")
    print("================================================================")

    llm = make_mlx_llm(model_id, max_tokens=100, temperature=0.0, enable_thinking=False)
    llm_fast = make_mlx_llm(model_id, max_tokens=45, temperature=0.0, enable_thinking=False)
    llm_stoch = make_mlx_llm(model_id, max_tokens=90, temperature=0.4, enable_thinking=False)

    # Sanity ping
    t_ping = time.perf_counter()
    ping_msg = await llm.ainvoke("Reply with the single word OK.")
    ping_ms = (time.perf_counter() - t_ping) * 1000.0
    print(f"Sanity ping: {str(ping_msg.content).strip()!r} ({ping_ms:.0f}ms, usage={getattr(ping_msg, 'usage_metadata', None)})")

    # Record VCR tape once for Topology 1
    vcr_path = out_dir / f"vcr_{model_id.replace('/', '_')}.db"
    if vcr_path.exists():
        vcr_path.unlink()
    tape_rec = ToolVCRTape(vcr_path, source_kind="live_record")
    or_app_rec = build_or_gate_vcr(llm, tape_rec, "record")
    or_ds = [
        {
            "question": "What is the maximum upload file size?",
            "docs": [],
            "required_terms": ["100mb"],
            "forbidden_terms": ["25mb"],
        }
    ]
    await or_app_rec.ainvoke(or_ds[0])
    vcr_ok = tape_rec.verify_integrity()
    vcr_count = tape_rec.count_entries()
    print(f"VCR Tape recorded: entries={vcr_count}, merkle_ok={vcr_ok}")

    tape_play = ToolVCRTape(vcr_path, run_id=tape_rec.run_id, source_kind="vcr_replay", miss_policy="warn")
    or_app_play = build_or_gate_vcr(llm, tape_play, "replay")
    or_app_stoch = build_or_gate_vcr(llm_stoch, tape_play, "replay")

    topologies = [
        (
            "or_gate_vcr",
            or_app_play,
            or_ds,
            contains_scorer("answer", "required_terms", "forbidden_terms"),
            32,
            True,
            1,
            12,
        ),
        (
            "serial_bloat_guard",
            build_serial_bloat_guard(llm),
            [
                {
                    "question": "Can I issue a $750 refund without approval?",
                    "required_terms": ["approval"],
                    "forbidden_terms": [],
                }
            ],
            contains_scorer("answer", "required_terms", "forbidden_terms"),
            32,
            False,
            1,
            12,
        ),
        (
            "cyclic_draft_critic",
            build_cyclic_draft_critic(llm),
            [
                {
                    "question": "Why do LangGraph interrupts need idempotency and checkpoints?",
                    "round": 0,
                    "required_terms": ["idempoten", "checkpoint"],
                    "forbidden_terms": [],
                }
            ],
            contains_scorer("answer", "required_terms", "forbidden_terms"),
            32,
            False,
            3,  # tests deterministic early-stop null probing!
            12,
        ),
        (
            "multi_branch_ensemble",
            build_multi_branch_ensemble(llm),
            [
                {
                    "question": "Harden a multi-tenant billing API for security and performance",
                    "briefs": [],
                    "required_terms": ["parameterized", "jwt", "pooling", "cach"],
                    "forbidden_terms": [],
                }
            ],
            contains_scorer("answer", "required_terms", "forbidden_terms"),
            40,
            False,
            1,
            20,
        ),
        (
            "eight_node_research_pipeline",
            build_eight_node_pipeline(llm_fast),
            [
                {
                    "question": "What is the maximum upload file size?",
                    "docs": [],
                    "required_terms": ["100mb"],
                    "forbidden_terms": ["25mb"],
                }
            ],
            contains_scorer("answer", "required_terms", "forbidden_terms"),
            280,
            False,
            1,
            20,
        ),
    ]

    model_results: dict[str, Any] = {
        "model": model_id,
        "ping_ms": round(ping_ms, 1),
        "vcr_entries": vcr_count,
        "vcr_merkle_ok": vcr_ok,
        "topologies": {},
        "stochastic_run": None,
        "dover_verification": None,
        "errors": [],
    }

    for topo_name, app, ds, scorer, exact_rep, is_vcr, null_k, adapt_rep in topologies:
        print(f"\n--- Topology: {topo_name} ---")
        topo_data: dict[str, Any] = {}
        exact_phi_map: dict[str, float] | None = None
        exact_cls_map: dict[str, str] | None = None

        topo_modes = [
            m for m in modes
            if not (topo_name == "eight_node_research_pipeline" and m == "exact" and not run_8node_exact)
        ]

        for mode in topo_modes:
            try:
                if is_vcr:
                    tape_play.reset_replay_cursor()
                t0 = time.perf_counter()
                # Compare attribution modes apples-to-apples (no slicer/consensus mixed into run count)
                report = await GraphProfiler(
                    app=app,
                    scorer=scorer,
                    graph_name=f"{model_id.split('/')[-1]}_{topo_name}_{mode}",
                    is_simulated=False,
                    mode=mode,
                    max_replays=(exact_rep if mode == "exact" else adapt_rep),
                    null_trials=(null_k if mode == "adaptive" else 1),
                    concurrency=1,
                    use_memo=False,
                    guard_policy="balanced",
                    vcr_tape=(tape_play if is_vcr else None),
                    run_context_slicer=False,
                    run_consensus_check=False,
                    seed=42,
                ).arun(ds)
                elapsed = (time.perf_counter() - t0) * 1000.0
                store.save(report)

                # Separate slice+guard pass on adaptive serial_bloat_guard/cyclic_draft_critic for telemetry check
                slices_info: list[dict[str, Any]] = []
                if mode == "adaptive" and topo_name in {"serial_bloat_guard", "cyclic_draft_critic"}:
                    s_rep = await GraphProfiler(
                        app=app,
                        scorer=scorer,
                        graph_name=f"{model_id.split('/')[-1]}_{topo_name}_slicer",
                        is_simulated=False,
                        mode="loo",
                        max_replays=12,
                        concurrency=1,
                        use_memo=False,
                        guard_policy="balanced",
                        run_context_slicer=True,
                        run_consensus_check=False,
                    ).arun(ds)
                    slices_info = [
                        {
                            "target": s.target_node,
                            "key": s.state_key,
                            "bytes": s.payload_chars_saved,
                            "verdict": s.verdict,
                            "guarded": s.guard_blocked,
                            "reason": s.guard_reason,
                        }
                        for s in s_rep.context_slices
                    ]

                phi_map = {a.node_name: a.shapley_value for a in report.attributions}
                cls_map = {a.node_name: a.classification for a in report.attributions}
                if mode == "exact":
                    exact_phi_map = phi_map
                    exact_cls_map = cls_map

                rho = mae = None
                cls_metrics: dict[str, float] | None = None
                if exact_phi_map is not None and exact_cls_map is not None:
                    keys = sorted(exact_phi_map.keys())
                    xv = [exact_phi_map[k] for k in keys]
                    yv = [phi_map.get(k, 0.0) for k in keys]
                    rho = round(spearman_corr(xv, yv), 4)
                    mae = round(sum(abs(a - b) for a, b in zip(xv, yv)) / max(1, len(keys)), 4)
                    cls_metrics = compute_classification_metrics(phi_map, cls_map, exact_phi_map, exact_cls_map)

                row = {
                    "run_id": report.run_id,
                    "method_used": report.stats.method,
                    "solver_status": report.stats.solver_status,
                    "coalition_cache_hits": report.stats.coalition_cache_hits,
                    "avg_hamming_step": report.stats.avg_hamming_step,
                    "avg_shared_prefix_nodes": report.stats.avg_shared_prefix_nodes,
                    "block_count": report.stats.block_count,
                    "articulation_points": report.stats.articulation_points,
                    "block_escalated": report.stats.block_escalated,
                    "structural_roles": {a.node_name: a.structural_role for a in report.attributions},
                    "baseline_score": report.baseline_score,
                    "empty_score": report.empty_coalition_score,
                    "total_graph_runs": report.stats.total_graph_runs,
                    "attribution_graph_runs": report.stats.attribution_graph_runs,
                    "divergences": report.stats.divergence_count,
                    "eff_gap": report.stats.global_efficiency_gap,
                    "sigma_null": report.stats.sigma_null,
                    "escalation_triggered": report.stats.escalation_triggered,
                    "escalation_reasons": report.stats.escalation_reasons,
                    "wall_ms": round(elapsed, 1),
                    "spearman_vs_exact": rho,
                    "mae_vs_exact": mae,
                    "harmful_set_f1": cls_metrics["harmful_set_f1"] if cls_metrics else None,
                    "top1_culprit_recall": cls_metrics["top1_culprit_recall"] if cls_metrics else None,
                    "node_classification_accuracy": cls_metrics["node_classification_accuracy"] if cls_metrics else None,
                    "origins": report.origin_nodes,
                    "commitments": report.commitment_nodes,
                    "sccs": report.cycle_sccs,
                    "phi": phi_map,
                    "loo": {a.node_name: a.leave_one_out_delta for a in report.attributions},
                    "classes": cls_map,
                    "ci": {a.node_name: [a.ci_low, a.ci_high] for a in report.attributions},
                    "p_values": {a.node_name: a.p_value for a in report.attributions},
                    "fdr_q_values": {a.node_name: a.fdr_q_value for a in report.attributions},
                    "token_sources": sorted({ev.token_source for ev in report.baseline_trace if not ev.masked}),
                    "baseline_input_tokens_total": sum(ev.input_tokens for ev in report.baseline_trace if not ev.masked),
                    "slices": slices_info,
                    "pricing": report.pricing_summary,
                }
                topo_data[mode] = row
                f1_str = f"{cls_metrics['harmful_set_f1']:.3f}" if cls_metrics else "n/a"
                t1_str = f"{cls_metrics['top1_culprit_recall']:.3f}" if cls_metrics else "n/a"
                print(
                    f"  [{mode:<11}] used={report.stats.method:<19} runs={report.stats.attribution_graph_runs:>3} "
                    f"eff_gap={report.stats.global_efficiency_gap:+.5f} sigma={report.stats.sigma_null:.4f} "
                    f"rho={rho} mae={mae} F1={f1_str} Top1={t1_str} t={elapsed:.0f}ms esc={report.stats.escalation_triggered}"
                )
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"  [{mode:<11}] ERROR: {exc}")
                model_results["errors"].append({"topology": topo_name, "mode": mode, "error": str(exc), "tb": tb})
                topo_data[mode] = {"error": str(exc)}

        model_results["topologies"][topo_name] = topo_data

    # Live stochastic run (temperature=0.4, k_rollouts=3, null_trials=3, sequential_trials=True)
    try:
        print("\n--- Stochastic Run (temp=0.4, k=3, null_trials=3, sequential=True) ---")
        tape_play.reset_replay_cursor()
        t0 = time.perf_counter()
        st_rep = await GraphProfiler(
            app=or_app_stoch,
            scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
            graph_name=f"{model_id.split('/')[-1]}_or_gate_stochastic_t04",
            is_simulated=False,
            mode="adaptive",
            max_replays=16,
            trials=3,
            null_trials=3,
            sequential_trials=True,
            max_sequential_trials=6,
            concurrency=1,
            use_memo=False,
            vcr_tape=tape_play,
            run_context_slicer=False,
            run_consensus_check=False,
            seed=7,
        ).arun(or_ds)
        st_ms = (time.perf_counter() - t0) * 1000.0
        store.save(st_rep)
        model_results["stochastic_run"] = {
            "run_id": st_rep.run_id,
            "method_used": st_rep.stats.method,
            "sigma_null": st_rep.stats.sigma_null,
            "baseline_score": st_rep.baseline_score,
            "runs": st_rep.stats.attribution_graph_runs,
            "eff_gap": st_rep.stats.global_efficiency_gap,
            "wall_ms": round(st_ms, 1),
            "phi": {a.node_name: a.shapley_value for a in st_rep.attributions},
            "ci": {a.node_name: [a.ci_low, a.ci_high] for a in st_rep.attributions},
            "p_values": {a.node_name: a.p_value for a in st_rep.attributions},
            "classes": {a.node_name: a.classification for a in st_rep.attributions},
        }
        print(
            f"  [stoch t=0.4] used={st_rep.stats.method} sigma_null={st_rep.stats.sigma_null:.4f} "
            f"runs={st_rep.stats.attribution_graph_runs} t={st_ms:.0f}ms"
        )
    except Exception as exc:
        print(f"  [stoch t=0.4] ERROR: {exc}")
        model_results["errors"].append({"topology": "stochastic_t04", "mode": "adaptive", "error": str(exc)})

    # Live DoVer 4-state verifier under temperature=0.4 jitter
    try:
        tape_play.reset_replay_cursor()
        verifier = DoVerVerifier(
            InProcessBranchExecutor(
                LangGraphAdapter(or_app_stoch),
                contains_scorer("answer", "required_terms", "forbidden_terms"),
                vcr_tape=tape_play,
            ),
            delta_min=0.05,
        )
        ver_res = verifier.verify(
            PatchCandidate(
                candidate_id="prune_stale_or_pair",
                kind="prune_node",
                target_nodes=["bm25_retriever", "vector_retriever"],
                rationale="Prune both stale 2023 FAQ retrievers.",
            ),
            dataset=or_ds,
            trials=3,
            baseline_trials=3,
        )
        model_results["dover_verification"] = ver_res.model_dump()
        print(
            f"\nDoVer Verifier (temp=0.4, 3x3): status={ver_res.status} "
            f"({ver_res.substatus}) delta={ver_res.delta:+.3f} mde={ver_res.mde:.3f}"
        )
    except Exception as exc:
        print(f"\nDoVer Verifier ERROR: {exc}")
        model_results["errors"].append({"topology": "dover", "mode": "verify", "error": str(exc)})

    return model_results


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["mlx-community/Qwen3-14B-4bit"])
    parser.add_argument("--modes", nargs="+", default=["exact", "loo", "adaptive", "kernelshap", "monte_carlo"])
    parser.add_argument("--skip-8node-exact", action="store_true")
    parser.add_argument("--out", default="examples/LIVE_V02_RESULTS.json")
    parser.add_argument("--db", default=".graphshap/runs.db")
    args = parser.parse_args()

    out_path = Path(args.out)
    store = RunStore(args.db)
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    for m in args.models:
        existing[m] = await run_suite_for_model(
            m,
            args.modes,
            store,
            out_path.parent,
            run_8node_exact=not args.skip_8node_exact,
        )
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"\nSaved full live results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
