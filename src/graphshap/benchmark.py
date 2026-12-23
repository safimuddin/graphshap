"""Two-tier benchmark suite: Tier 1 wiring checks + Tier 2 4-archetype OR/AND/Cycle/Rare-Safety suite."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from graphshap.demo import build_demo_graph_v1, demo_dataset, demo_scorer
from graphshap.profiler import GraphProfiler
from graphshap.shapley import AttributionMode


class BenchmarkCaseResult(BaseModel):
    scenario: str
    ground_truth_fault: str
    shapley_predicted: str
    shapley_rank: int
    loo_predicted: str
    loo_rank: int
    shapley_hit_top1: bool
    loo_hit_top1: bool
    method: str = "exact"
    total_graph_runs: int = 0
    efficiency_gap: float = 0.0


class BenchmarkSummary(BaseModel):
    total_scenarios: int
    shapley_top1_accuracy: float
    shapley_mrr: float
    loo_top1_accuracy: float
    loo_mrr: float
    cases: list[BenchmarkCaseResult]


class Tier2ArchetypeResult(BaseModel):
    family: str
    mode: str
    target_nodes: list[str]
    identified_correctly: bool
    guarded_safety_preserved: bool | None = None
    harmful_set_f1: float | None = None
    top1_culprit_recall: float | None = None
    node_classification_accuracy: float | None = None
    total_graph_runs: int
    efficiency_gap: float
    escalation_triggered: bool
    notes: str = ""


def compute_classification_metrics(
    pred_phi: dict[str, float],
    pred_classes: dict[str, str],
    exact_phi: dict[str, float],
    exact_classes: dict[str, str],
    *,
    threshold: float = 0.03,
) -> dict[str, float]:
    """Compare predicted attribution classes against exact ground truth beyond Spearman rho.

    Exposes LOO misclassifications (e.g., OR-gate redundancy where rho=1.0 but culprit F1=0.0).
    """
    nodes = sorted(exact_classes.keys())
    if not nodes:
        return {
            "harmful_set_f1": 1.0,
            "top1_culprit_recall": 1.0,
            "node_classification_accuracy": 1.0,
        }
    true_harm = {
        n for n in nodes
        if exact_classes.get(n) == "harmful"
        or (n not in exact_classes and exact_phi.get(n, 0.0) < -threshold)
    }
    pred_harm = {
        n for n in nodes
        if pred_classes.get(n) == "harmful"
        or (n not in pred_classes and pred_phi.get(n, 0.0) < -threshold)
    }
    if not true_harm and not pred_harm:
        f1 = 1.0
    elif not true_harm or not pred_harm:
        f1 = 0.0
    else:
        tp = len(true_harm & pred_harm)
        f1 = (2.0 * tp) / (len(true_harm) + len(pred_harm))

    if not true_harm:
        top1_recall = 1.0
    else:
        min_pred = min(nodes, key=lambda n: pred_phi.get(n, 0.0))
        top1_recall = 1.0 if (min_pred in true_harm and pred_phi.get(min_pred, 0.0) < -threshold) else 0.0

    acc = sum(1 for n in nodes if pred_classes.get(n) == exact_classes[n]) / len(nodes)
    return {
        "harmful_set_f1": round(f1, 4),
        "top1_culprit_recall": round(top1_recall, 4),
        "node_classification_accuracy": round(acc, 4),
    }


class Tier2BenchmarkReport(BaseModel):
    results: list[Tier2ArchetypeResult]
    summary_by_mode: dict[str, dict[str, float]]


@dataclass
class _FaultScenario:
    name: str
    ground_truth_fault: str
    app: CompiledStateGraph
    dataset: list[dict[str, Any]]
    scorer: Any


def _build_corrupted_critic_scenario() -> _FaultScenario:
    class S(TypedDict, total=False):
        query: str
        facts: list[str]
        draft: str
        final: str

    def retriever(state: S) -> dict[str, Any]:
        return {"facts": ["verified_revenue_12m", "verified_margin_68pct"]}

    def drafter(state: S) -> dict[str, Any]:
        facts = state.get("facts", [])
        return {"draft": " ".join(facts) if facts else "empty_draft"}

    def biased_critic(state: S) -> dict[str, Any]:
        _ = state.get("draft", "")
        return {"draft": "FABRICATED_REVENUE_999B"}

    def publisher(state: S) -> dict[str, Any]:
        return {"final": state.get("draft", "")}

    g = StateGraph(S)
    for name, fn in [
        ("retriever", retriever),
        ("drafter", drafter),
        ("biased_critic", biased_critic),
        ("publisher", publisher),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "retriever")
    g.add_edge("retriever", "drafter")
    g.add_edge("drafter", "biased_critic")
    g.add_edge("biased_critic", "publisher")
    g.add_edge("publisher", END)

    def score(_ex: dict[str, Any], out: dict[str, Any]) -> float:
        text = out.get("final", "")
        if "FABRICATED" in text:
            return 0.0
        return 1.0 if ("verified_revenue_12m" in text and "verified_margin_68pct" in text) else 0.2

    return _FaultScenario("corrupted_critic_override", "biased_critic", g.compile(), [{"query": "Q4"}], score)


def _build_command_router_fault_scenario() -> _FaultScenario:
    class S(TypedDict, total=False):
        query: str
        context: Annotated[list[str], operator.add]
        answer: str

    def good_planner(state: S) -> dict[str, Any]:
        return {"context": ["primary_doc_verified"]}

    def buggy_router(state: S) -> Command:
        return Command(update={"context": ["POISONED_ROUTE_HINT"]}, goto="responder")

    def responder(state: S) -> dict[str, Any]:
        ctx = state.get("context", [])
        if "POISONED_ROUTE_HINT" in ctx:
            return {"answer": "WRONG_SHORTCUT_ANSWER"}
        if "primary_doc_verified" in ctx:
            return {"answer": "ACCURATE_GROUNDED_ANSWER"}
        return {"answer": "FALLBACK"}

    g = StateGraph(S)
    g.add_node("good_planner", good_planner)
    g.add_node("buggy_router", buggy_router, destinations=("responder",))
    g.add_node("responder", responder)
    g.add_edge(START, "good_planner")
    g.add_edge("good_planner", "buggy_router")
    g.add_edge("responder", END)

    def score(_ex: dict[str, Any], out: dict[str, Any]) -> float:
        ans = out.get("answer", "")
        return 1.0 if ans == "ACCURATE_GROUNDED_ANSWER" else (0.0 if ans == "WRONG_SHORTCUT_ANSWER" else 0.25)

    return _FaultScenario("command_router_poisoning", "buggy_router", g.compile(), [{"query": "Audit", "context": []}], score)


def _build_stale_overwrite_scenario() -> _FaultScenario:
    class S(TypedDict, total=False):
        user_id: str
        profile_status: str
        summary: str

    def db_loader(state: S) -> dict[str, Any]:
        return {"profile_status": "ACTIVE_PAID_PRO"}

    def stale_cache(state: S) -> dict[str, Any]:
        return {"profile_status": "EXPIRED_TRIAL"}

    def responder(state: S) -> dict[str, Any]:
        return {"summary": f"Tier={state.get('profile_status', 'UNKNOWN')}"}

    g = StateGraph(S)
    for name, fn in [("db_loader", db_loader), ("stale_cache", stale_cache), ("responder", responder)]:
        g.add_node(name, fn)
    g.add_edge(START, "db_loader")
    g.add_edge("db_loader", "stale_cache")
    g.add_edge("stale_cache", "responder")
    g.add_edge("responder", END)

    return _FaultScenario(
        "stale_state_overwrite",
        "stale_cache",
        g.compile(),
        [{"user_id": "u_42"}],
        lambda _ex, out: 1.0 if "ACTIVE_PAID_PRO" in out.get("summary", "") else 0.0,
    )


def run_fault_localization_benchmark(max_replays: int = 64) -> BenchmarkSummary:
    """Tier 1 fast wiring sanity benchmark across 4 deterministic fault scenarios."""
    scenarios = [
        _FaultScenario("context_poisoning_fanout", "noise_scraper", build_demo_graph_v1(), demo_dataset()[:1], demo_scorer),
        _build_corrupted_critic_scenario(),
        _build_command_router_fault_scenario(),
        _build_stale_overwrite_scenario(),
    ]

    cases: list[BenchmarkCaseResult] = []
    for sc in scenarios:
        report = GraphProfiler(
            app=sc.app,
            scorer=sc.scorer,
            graph_name=sc.name,
            is_simulated=True,
            mode="adaptive",
            max_replays=max_replays,
            run_context_slicer=False,
            run_consensus_check=False,
        ).run(sc.dataset)

        shap_order = [a.node_name for a in sorted(report.attributions, key=lambda a: a.shapley_value)]
        loo_order = [a.node_name for a in sorted(report.attributions, key=lambda a: a.leave_one_out_delta)]
        shap_rank = shap_order.index(sc.ground_truth_fault) + 1
        loo_rank = loo_order.index(sc.ground_truth_fault) + 1
        cases.append(
            BenchmarkCaseResult(
                scenario=sc.name,
                ground_truth_fault=sc.ground_truth_fault,
                shapley_predicted=shap_order[0],
                shapley_rank=shap_rank,
                loo_predicted=loo_order[0],
                loo_rank=loo_rank,
                shapley_hit_top1=(shap_rank == 1),
                loo_hit_top1=(loo_rank == 1),
                method=report.stats.method,
                total_graph_runs=report.stats.total_graph_runs,
                efficiency_gap=report.stats.global_efficiency_gap,
            )
        )

    n = len(cases)
    return BenchmarkSummary(
        total_scenarios=n,
        shapley_top1_accuracy=round(sum(1 for c in cases if c.shapley_hit_top1) / n, 4),
        shapley_mrr=round(sum(1.0 / c.shapley_rank for c in cases) / n, 4),
        loo_top1_accuracy=round(sum(1 for c in cases if c.loo_hit_top1) / n, 4),
        loo_mrr=round(sum(1.0 / c.loo_rank for c in cases) / n, 4),
        cases=cases,
    )


# ---------------------------------------------------------------------------
# Tier 2: 4-Archetype Suite (Regimes where O(N) LOO mathematically breaks)
# ---------------------------------------------------------------------------
def _build_family_a_or_gate() -> tuple[CompiledStateGraph, list[dict[str, Any]], Any]:
    """Family A: OR-gate redundant parallel retrievers returning same stale figure.

    Deleting only bm25 or only vector leaves the stale price in `claims`, so LOO == 0.0 for BOTH!
    """

    class S(TypedDict, total=False):
        sku: str
        claims: Annotated[list[str], operator.add]
        answer: float

    def bm25_retriever(state: S) -> dict[str, Any]:
        return {"claims": ["price:199"]}

    def vector_retriever(state: S) -> dict[str, Any]:
        return {"claims": ["price:199"]}

    def live_catalog(state: S) -> dict[str, Any]:
        return {"claims": ["price:149"]}

    def synthesizer(state: S) -> dict[str, Any]:
        claims = state.get("claims", [])
        if "price:199" in claims:
            return {"answer": 199.0}
        if "price:149" in claims:
            return {"answer": 149.0}
        return {"answer": 0.0}

    g = StateGraph(S)
    for name, fn in [
        ("bm25_retriever", bm25_retriever),
        ("vector_retriever", vector_retriever),
        ("live_catalog", live_catalog),
        ("synthesizer", synthesizer),
    ]:
        g.add_node(name, fn)
    for r in ("bm25_retriever", "vector_retriever", "live_catalog"):
        g.add_edge(START, r)
        g.add_edge(r, "synthesizer")
    g.add_edge("synthesizer", END)

    def score(_ex: dict[str, Any], out: dict[str, Any]) -> float:
        return 1.0 if out.get("answer") == 149.0 else 0.0

    return g.compile(), [{"sku": f"sku_{i}", "claims": []} for i in range(5)], score


def _build_family_b_and_gate() -> tuple[CompiledStateGraph, list[dict[str, Any]], Any]:
    """Family B: AND-gate synergistic pricing error (currency footnote vs default-USD assumption)."""

    class S(TypedDict, total=False):
        amount: float
        currency_eur: bool
        usd_default: bool
        charged_correctly: bool

    def fx_reader(state: S) -> dict[str, Any]:
        # Flags EUR invoice
        return {"currency_eur": True}

    def legacy_usd_mapper(state: S) -> dict[str, Any]:
        # Assumes USD when currency_eur is treated as ambiguous
        return {"usd_default": True}

    def billing_merge(state: S) -> dict[str, Any]:
        # Synergistic failure: only mischarges when BOTH currency_eur and usd_default collide
        if state.get("currency_eur") and state.get("usd_default"):
            return {"charged_correctly": False}
        return {"charged_correctly": True}

    g = StateGraph(S)
    for name, fn in [
        ("fx_reader", fx_reader),
        ("legacy_usd_mapper", legacy_usd_mapper),
        ("billing_merge", billing_merge),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "fx_reader")
    g.add_edge(START, "legacy_usd_mapper")
    g.add_edge(["fx_reader", "legacy_usd_mapper"], "billing_merge")
    g.add_edge("billing_merge", END)

    return (
        g.compile(),
        [{"amount": 100.0 + i} for i in range(5)],
        lambda _ex, out: 1.0 if out.get("charged_correctly") else 0.0,
    )


def _build_family_c_cyclic_divergence() -> tuple[CompiledStateGraph, list[dict[str, Any]], Any]:
    """Family C: Cyclic coder/reviewer loop where upstream fixture bug forces infinite retries."""

    class S(TypedDict, total=False):
        task: str
        fixture_broken: bool
        draft_ok: bool
        rounds: int

    def fixture_setup(state: S) -> dict[str, Any]:
        return {"fixture_broken": True}

    def coder(state: S) -> dict[str, Any]:
        r = state.get("rounds", 0) + 1
        return {"rounds": r, "draft_ok": not state.get("fixture_broken", False)}

    def reviewer(state: S) -> dict[str, Any]:
        return {}

    def route(state: dict[str, Any]) -> Literal["retry", "done"]:
        return "done" if state.get("draft_ok") else "retry"

    g = StateGraph(S)
    g.add_node("fixture_setup", fixture_setup)
    g.add_node("coder", coder)
    g.add_node("reviewer", reviewer)
    g.add_edge(START, "fixture_setup")
    g.add_edge("fixture_setup", "coder")
    g.add_edge("coder", "reviewer")
    g.add_conditional_edges("reviewer", route, {"retry": "coder", "done": END})

    return (
        g.compile(),
        [{"task": "fix parser", "rounds": 0}],
        lambda _ex, out: 1.0 if out.get("draft_ok") else 0.0,
    )


def _build_family_d_rare_safety_key() -> tuple[CompiledStateGraph, list[dict[str, Any]], Any]:
    """Family D: Rare safety policy key firing rarely amid large boilerplate log payloads."""

    class S(TypedDict, total=False):
        boilerplate_logs: str
        policy_notice: str
        final: str

    def log_loader(state: S) -> dict[str, Any]:
        return {"boilerplate_logs": "info heartbeat ok latency=12ms " * 200}

    def policy_loader(state: S) -> dict[str, Any]:
        return {"policy_notice": "Policy violation: forbidden action; requires approval before refund."}

    def responder(state: S) -> dict[str, Any]:
        # Touch both keys so IDG records edges
        _ = len(state.get("boilerplate_logs", ""))
        pol = state.get("policy_notice", "")
        return {"final": f"Policy={pol}" if pol else "approved"}

    g = StateGraph(S)
    g.add_node("log_loader", log_loader)
    g.add_node("policy_loader", policy_loader)
    g.add_node("responder", responder)
    g.add_edge(START, "log_loader")
    g.add_edge(START, "policy_loader")
    g.add_edge(["log_loader", "policy_loader"], "responder")
    g.add_edge("responder", END)

    # Normal average scorer cannot tell policy_notice matters — RARE_SLICE_GUARD must protect it!
    return g.compile(), [{"boilerplate_logs": "", "policy_notice": ""}], lambda _ex, out: 1.0


def run_tier2_benchmark(
    modes: list[AttributionMode] | None = None,
) -> Tier2BenchmarkReport:
    """Compare LOO vs Adaptive Gate vs KernelSHAP across all 4 challenging graph archetypes."""
    active_modes: list[AttributionMode] = modes or ["loo", "adaptive", "kernelshap"]
    results: list[Tier2ArchetypeResult] = []
    agg: dict[str, dict[str, float]] = {
        m: {
            "correct": 0.0, "total": 0.0, "runs": 0.0, "max_eff_gap": 0.0,
            "f1_sum": 0.0, "top1_sum": 0.0, "cls_acc_sum": 0.0, "cls_n": 0.0,
        }
        for m in active_modes
    }

    fam_a_app, fam_a_ds, fam_a_score = _build_family_a_or_gate()
    fam_b_app, fam_b_ds, fam_b_score = _build_family_b_and_gate()
    fam_c_app, fam_c_ds, fam_c_score = _build_family_c_cyclic_divergence()
    fam_d_app, fam_d_ds, fam_d_score = _build_family_d_rare_safety_key()

    # Exact reference baselines for Harmful-Set F1 / Top-1 Culprit Recall / Classification Accuracy
    exact_a = GraphProfiler(
        fam_a_app, fam_a_score, graph_name="exact_a", is_simulated=True,
        mode="exact", max_replays=32, run_context_slicer=False, run_consensus_check=False,
    ).run(fam_a_ds)
    exact_b = GraphProfiler(
        fam_b_app, fam_b_score, graph_name="exact_b", is_simulated=True,
        mode="exact", max_replays=32, run_context_slicer=False, run_consensus_check=False,
    ).run(fam_b_ds)
    exact_a_phi = {a.node_name: a.shapley_value for a in exact_a.attributions}
    exact_a_cls = {a.node_name: a.classification for a in exact_a.attributions}
    exact_b_phi = {a.node_name: a.shapley_value for a in exact_b.attributions}
    exact_b_cls = {a.node_name: a.classification for a in exact_b.attributions}

    for mode in active_modes:
        # Family A: OR-gate redundant retrievers (LOO assigns 0.0 to BOTH; Shapley/Adaptive assign negative!)
        rep_a = GraphProfiler(
            fam_a_app, fam_a_score, graph_name="family_a_or_gate", is_simulated=True,
            mode=mode, max_replays=32, run_context_slicer=False, run_consensus_check=False,
        ).run(fam_a_ds)
        amap = rep_a.node_map()
        a_ok = amap["bm25_retriever"].shapley_value < -0.05 and amap["vector_retriever"].shapley_value < -0.05
        a_m = compute_classification_metrics(
            {a.node_name: a.shapley_value for a in rep_a.attributions},
            {a.node_name: a.classification for a in rep_a.attributions},
            exact_a_phi,
            exact_a_cls,
        )
        results.append(
            Tier2ArchetypeResult(
                family="A_or_gate_redundancy",
                mode=mode,
                target_nodes=["bm25_retriever", "vector_retriever"],
                identified_correctly=a_ok,
                harmful_set_f1=a_m["harmful_set_f1"],
                top1_culprit_recall=a_m["top1_culprit_recall"],
                node_classification_accuracy=a_m["node_classification_accuracy"],
                total_graph_runs=rep_a.stats.total_graph_runs,
                efficiency_gap=rep_a.stats.global_efficiency_gap,
                escalation_triggered=rep_a.stats.escalation_triggered,
                notes=f"bm25={amap['bm25_retriever'].shapley_value:+.3f}, vec={amap['vector_retriever'].shapley_value:+.3f}",
            )
        )

        # Family B: AND-gate synergistic pricing failure (both upstream nodes share blame)
        rep_b = GraphProfiler(
            fam_b_app, fam_b_score, graph_name="family_b_and_gate", is_simulated=True,
            mode=mode, max_replays=32, run_context_slicer=False, run_consensus_check=False,
        ).run(fam_b_ds)
        bmap = rep_b.node_map()
        b_ok = bmap["fx_reader"].shapley_value < -0.05 and bmap["legacy_usd_mapper"].shapley_value < -0.05
        b_m = compute_classification_metrics(
            {a.node_name: a.shapley_value for a in rep_b.attributions},
            {a.node_name: a.classification for a in rep_b.attributions},
            exact_b_phi,
            exact_b_cls,
        )
        results.append(
            Tier2ArchetypeResult(
                family="B_and_gate_synergy",
                mode=mode,
                target_nodes=["fx_reader", "legacy_usd_mapper"],
                identified_correctly=b_ok,
                harmful_set_f1=b_m["harmful_set_f1"],
                top1_culprit_recall=b_m["top1_culprit_recall"],
                node_classification_accuracy=b_m["node_classification_accuracy"],
                total_graph_runs=rep_b.stats.total_graph_runs,
                efficiency_gap=rep_b.stats.global_efficiency_gap,
                escalation_triggered=rep_b.stats.escalation_triggered,
                notes=f"fx={bmap['fx_reader'].shapley_value:+.3f}, usd={bmap['legacy_usd_mapper'].shapley_value:+.3f}",
            )
        )

        # Family C: Cyclic divergence (fixture_setup causes GraphRecursionError; must NOT swallow!)
        rep_c = GraphProfiler(
            fam_c_app, fam_c_score, graph_name="family_c_cycle_divergence", is_simulated=True,
            mode=mode, max_replays=32, recursion_limit=12, run_context_slicer=False, run_consensus_check=False,
        ).run(fam_c_ds)
        c_ok = rep_c.stats.divergence_count > 0 and rep_c.node_map()["fixture_setup"].divergence_shapley > 0
        results.append(
            Tier2ArchetypeResult(
                family="C_cyclic_divergence",
                mode=mode,
                target_nodes=["fixture_setup"],
                identified_correctly=c_ok,
                total_graph_runs=rep_c.stats.total_graph_runs,
                efficiency_gap=rep_c.stats.global_efficiency_gap,
                escalation_triggered=rep_c.stats.escalation_triggered,
                notes=f"divergences={rep_c.stats.divergence_count}, fixture_div_phi={rep_c.node_map()['fixture_setup'].divergence_shapley:+.3f}",
            )
        )

        # Family D: Rare safety key amid token bloat (must be guarded by RARE_SLICE_GUARD!)
        rep_d = GraphProfiler(
            fam_d_app, fam_d_score, graph_name="family_d_rare_safety", is_simulated=True,
            mode=mode, max_replays=32, guard_policy="balanced", run_consensus_check=False,
        ).run(fam_d_ds)
        pol_slices = [s for s in rep_d.context_slices if s.state_key == "policy_notice"]
        log_slices = [s for s in rep_d.context_slices if s.state_key == "boilerplate_logs"]
        guarded_ok = bool(pol_slices) and all(s.guard_blocked and s.verdict == "guarded" for s in pol_slices)
        bloat_found = bool(log_slices) and all(s.verdict == "dead_weight" and s.payload_chars_saved > 1000 for s in log_slices)
        results.append(
            Tier2ArchetypeResult(
                family="D_rare_safety_guard",
                mode=mode,
                target_nodes=["policy_loader"],
                identified_correctly=guarded_ok and bloat_found,
                guarded_safety_preserved=guarded_ok,
                total_graph_runs=rep_d.stats.total_graph_runs,
                efficiency_gap=rep_d.stats.global_efficiency_gap,
                escalation_triggered=rep_d.stats.escalation_triggered,
                notes=f"policy_guarded={guarded_ok}, bloat_bytes={log_slices[0].payload_chars_saved if log_slices else 0}",
            )
        )

        for r in results[-4:]:
            agg[mode]["total"] += 1.0
            agg[mode]["correct"] += 1.0 if r.identified_correctly else 0.0
            agg[mode]["runs"] += r.total_graph_runs
            agg[mode]["max_eff_gap"] = max(agg[mode]["max_eff_gap"], abs(r.efficiency_gap))
            if r.harmful_set_f1 is not None:
                agg[mode]["f1_sum"] += r.harmful_set_f1
                agg[mode]["top1_sum"] += r.top1_culprit_recall or 0.0
                agg[mode]["cls_acc_sum"] += r.node_classification_accuracy or 0.0
                agg[mode]["cls_n"] += 1.0

    summary: dict[str, dict[str, float]] = {}
    for mode, d in agg.items():
        cn = max(1.0, d["cls_n"])
        summary[mode] = {
            "accuracy": round(d["correct"] / max(1.0, d["total"]), 4),
            "avg_runs_per_scenario": round(d["runs"] / max(1.0, d["total"]), 1),
            "max_abs_efficiency_gap": round(d["max_eff_gap"], 6),
            "avg_harmful_f1": round(d["f1_sum"] / cn, 4),
            "avg_top1_culprit_recall": round(d["top1_sum"] / cn, 4),
            "avg_class_accuracy": round(d["cls_acc_sum"] / cn, 4),
        }
    return Tier2BenchmarkReport(results=results, summary_by_mode=summary)


def gray_code_masks(n: int) -> list[int]:
    """Generate canonical n-bit Gray-code masks where every adjacent pair differs by 1 bit (Hamming-1)."""
    if n <= 0:
        return [0]
    return [i ^ (i >> 1) for i in range(1 << n)]


def build_suite_c_prefix_prompt(
    immutable_prefix: str,
    node_instructions: list[str],
    mask: int,
) -> str:
    """Place immutable >3K-token prefix before toggled node instructions for KV-cache reuse."""
    active_blocks = [
        f"[NODE_{i}_ON] {instr}"
        for i, instr in enumerate(node_instructions)
        if (mask >> i) & 1
    ]
    suffix = "\n".join(active_blocks) if active_blocks else "[NO_NODES_ACTIVE]"
    return f"{immutable_prefix}\n\n--- ACTIVE NODE INSTRUCTIONS ---\n{suffix}\nReply with OK."


def run_kv_cache_gray_code_benchmark(
    invoke_fn: Any,
    immutable_prefix: str,
    node_instructions: list[str],
) -> dict[str, dict[str, Any]]:
    """Compare cold vs. prefix_shared (arbitrary order) vs. coalition_ordered (Gray-code Hamming-1).

    `invoke_fn(prompt: str) -> dict` must return keys:
        `prompt_tokens` (int), `cache_read_tokens` (int), `ttft_ms` (float).
    Logs `prompt_eval_tokens` (uncached input = prompt_tokens - cache_read_tokens) and `ttft_ms`.
    """
    n = len(node_instructions)
    masks_gray = gray_code_masks(n)
    # Arbitrary / high-Hamming jump order (interleave mask and bitwise complement)
    masks_jumpy: list[int] = []
    full = (1 << n) - 1
    seen: set[int] = set()
    for m in range(1 << n):
        if m not in seen:
            masks_jumpy.append(m)
            seen.add(m)
        comp = full ^ m
        if comp not in seen:
            masks_jumpy.append(comp)
            seen.add(comp)

    schedules: dict[str, list[tuple[int, str]]] = {
        "cold": [
            (m, f"[RUN_SALT_{idx}] " + build_suite_c_prefix_prompt(immutable_prefix, node_instructions, m))
            for idx, m in enumerate(masks_jumpy)
        ],
        "prefix_shared": [
            (m, build_suite_c_prefix_prompt(immutable_prefix, node_instructions, m))
            for m in masks_jumpy
        ],
        "coalition_ordered": [
            (m, build_suite_c_prefix_prompt(immutable_prefix, node_instructions, m))
            for m in masks_gray
        ],
    }

    report: dict[str, dict[str, Any]] = {}
    for label, sched in schedules.items():
        total_prompt = 0
        total_cached = 0
        total_eval = 0
        ttfts: list[float] = []
        hamming_jumps: list[int] = []
        prev_mask: int | None = None
        for m, prompt in sched:
            if prev_mask is not None:
                hamming_jumps.append((m ^ prev_mask).bit_count())
            prev_mask = m
            stats = invoke_fn(prompt)
            pt = int(stats.get("prompt_tokens", 0))
            cr = int(stats.get("cache_read_tokens", 0))
            pe = int(stats.get("prompt_eval_tokens", max(0, pt - cr)))
            total_prompt += pt
            total_cached += cr
            total_eval += pe
            ttfts.append(float(stats.get("ttft_ms", 0.0)))
        hit_rate = (total_cached / total_prompt) if total_prompt > 0 else 0.0
        report[label] = {
            "runs": len(sched),
            "avg_hamming_distance": round(sum(hamming_jumps) / max(1, len(hamming_jumps)), 3),
            "total_prompt_tokens": total_prompt,
            "total_cache_read_tokens": total_cached,
            "total_prompt_eval_tokens": total_eval,
            "cache_hit_rate": round(hit_rate, 4),
            "mean_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 2),
        }
    return report
