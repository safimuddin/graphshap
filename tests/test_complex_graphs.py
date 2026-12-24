"""Stress tests for complex multi-layer, cyclic, diamond, and fan-out/fan-in LangGraphs."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

# Allow importing from examples/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.complex_enterprise_graph import (  # noqa: E402
    ENTERPRISE_DATASET,
    build_complex_enterprise_graph,
)
from graphshap import GraphProfiler, contains_scorer  # noqa: E402


def test_11node_cyclic_diamond_graph_monte_carlo_and_slicer() -> None:
    app = build_complex_enterprise_graph(llm=None)
    scorer = contains_scorer(
        output_key="final_report",
        required_key="required_terms",
        forbidden_key="forbidden_terms",
    )

    report = asyncio.run(
        GraphProfiler(
            app=app,
            scorer=scorer,
            graph_name="enterprise_11node_test",
            is_simulated=True,
            mode="monte_carlo",
            use_memo=True,
            max_replays=120,
            concurrency=2,
            seed=42,
        ).arun(ENTERPRISE_DATASET)
    )

    # 11 nodes -> 2^11 = 2048 > 40 -> must run Monte Carlo
    assert len(report.nodes) == 11
    assert report.stats.method == "monte_carlo"
    assert report.stats.node_cache_hits > 0
    assert len(report.idg_edges) >= 6

    by_node = report.node_map()
    # Core essential contributors
    assert by_node["security_auditor"].shapley_value > 0
    assert by_node["perf_profiler"].shapley_value > 0
    assert by_node["risk_scorer"].shapley_value > 0
    # Dead-weight node (n < min_pruning_queries -> safely marked prunable_on_sample)
    assert by_node["style_nitpicker"].classification == "prunable_on_sample"
    assert report.pruning_safe is False
    assert any("LOW_QUERY_COVERAGE" in w for w in report.coverage_warnings)
    assert abs(by_node["style_nitpicker"].shapley_value) < 0.02
    # Harmful context-poisoning node
    assert by_node["rumor_aggregator"].classification == "harmful"
    assert by_node["rumor_aggregator"].shapley_value < 0

    # Context slicer must pinpoint unverified_rumors entering risk_scorer
    risk_slices = {
        s.state_key: s for s in report.context_slices if s.target_node == "risk_scorer"
    }
    assert "unverified_rumors" in risk_slices
    assert risk_slices["unverified_rumors"].verdict == "context_poisoning"
    assert risk_slices["unverified_rumors"].score_delta_when_removed > 0.2

    # CAGE-Cal must detect zero/negative synergy at risk_scorer due to rumor contamination
    risk_consensus = [c for c in report.consensus_findings if c.convergent_node == "risk_scorer"]
    assert len(risk_consensus) == 1
    assert risk_consensus[0].synergy_score <= 0.0


def test_conditional_router_records_tokens_across_all_branches() -> None:
    from langgraph.graph import END, START, StateGraph

    class S(TypedDict, total=False):
        q: str
        route: str
        out: str

    def router(state: S) -> dict[str, Any]:
        return {"route": "a" if "alpha" in state.get("q", "") else "b"}

    def branch_a(state: S) -> dict[str, Any]:
        return {"out": "result_alpha_verified"}

    def branch_b(state: S) -> dict[str, Any]:
        return {"out": "result_beta_verified"}

    def pick(state: dict[str, Any]) -> Literal["a", "b"]:
        return "a" if state.get("route") == "a" else "b"

    g = StateGraph(S)
    g.add_node("router", router)
    g.add_node("branch_a", branch_a)
    g.add_node("branch_b", branch_b)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", pick, {"a": "branch_a", "b": "branch_b"})
    g.add_edge("branch_a", END)
    g.add_edge("branch_b", END)

    def score(ex: dict[str, Any], out: dict[str, Any]) -> float:
        return 1.0 if ex["want"] in out.get("out", "") else 0.0

    report = GraphProfiler(app=g.compile(), scorer=score, max_replays=16).run(
        [
            {"q": "alpha query", "want": "alpha"},
            {"q": "beta query", "want": "beta"},
        ]
    )
    by_node = report.node_map()
    assert by_node["branch_a"].avg_tokens > 0
    assert by_node["branch_b"].avg_tokens > 0
    assert by_node["branch_a"].classification == "essential"
    assert by_node["branch_b"].classification == "essential"
