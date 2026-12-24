"""Offline unit tests for GraphSHAP v0.4.4 query-coverage and pruning-safety guardrails."""

from __future__ import annotations

from graphshap.idg import compute_dominator_analysis
from graphshap.models import TopologyEdge, TraceEvent
from graphshap.shapley import _classify_node, _finalize_attributions


def test_single_query_downgrades_prunable_to_prunable_on_sample() -> None:
    edges = [
        TopologyEdge(source="entry", target="useful"),
        TopologyEdge(source="entry", target="spare"),
        TopologyEdge(source="useful", target="merge"),
        TopologyEdge(source="spare", target="merge"),
    ]
    dom = compute_dominator_analysis(
        ["entry", "useful", "spare", "merge"],
        [(e.source, e.target) for e in edges],
    )
    trace = [
        TraceEvent(step_index=0, example_index=0, node_name="entry", input_tokens=5),
        TraceEvent(step_index=1, example_index=0, node_name="useful", input_tokens=10),
        TraceEvent(step_index=2, example_index=0, node_name="spare", input_tokens=10),
        TraceEvent(step_index=3, example_index=0, node_name="merge", input_tokens=5),
    ]
    attrs, warnings = _finalize_attributions(
        ["entry", "useful", "spare", "merge"],
        phi_qual={"entry": 0.2, "useful": 0.6, "spare": 0.0, "merge": 0.2},
        phi_div={"entry": 0.0, "useful": 0.0, "spare": 0.0, "merge": 0.0},
        std_err={"entry": 0.0, "useful": 0.0, "spare": 0.0, "merge": 0.0},
        loo_deltas={"entry": 0.2, "useful": 0.6, "spare": 0.0, "merge": 0.2},
        div_rates={"entry": 0.0, "useful": 0.0, "spare": 0.0, "merge": 0.0},
        baseline_trace=trace,
        threshold=0.03,
        method="exact",
        df=1.0,
        score_bounds=(0.0, 1.0),
        dom=dom,
        query_count=1,
        min_pruning_queries=10,
        static_edges=edges,
    )
    by_name = {a.node_name: a for a in attrs}
    assert by_name["spare"].classification == "prunable_on_sample"
    assert by_name["spare"].classification != "prunable"
    assert any("LOW_QUERY_COVERAGE" in w and "DoVerVerifier" in w for w in warnings)


def test_unexercised_branch_never_prunable() -> None:
    edges = [
        TopologyEdge(source="entry", target="main"),
        TopologyEdge(source="entry", target="rare"),
    ]
    dom = compute_dominator_analysis(["entry", "main", "rare"], [(e.source, e.target) for e in edges])
    trace = [
        TraceEvent(step_index=i * 2, example_index=i, node_name="entry", input_tokens=5)
        for i in range(12)
    ] + [
        TraceEvent(step_index=i * 2 + 1, example_index=i, node_name="main", input_tokens=10)
        for i in range(12)
    ]
    attrs, warnings = _finalize_attributions(
        ["entry", "main", "rare"],
        phi_qual={"entry": 0.3, "main": 0.5, "rare": 0.0},
        phi_div={"entry": 0.0, "main": 0.0, "rare": 0.0},
        std_err={"entry": 0.0, "main": 0.0, "rare": 0.0},
        loo_deltas={"entry": 0.3, "main": 0.5, "rare": 0.0},
        div_rates={"entry": 0.0, "main": 0.0, "rare": 0.0},
        baseline_trace=trace,
        threshold=0.03,
        method="exact",
        df=1.0,
        score_bounds=(0.0, 1.0),
        dom=dom,
        query_count=12,
        min_pruning_queries=10,
        static_edges=edges,
    )
    by_name = {a.node_name: a for a in attrs}
    assert by_name["rare"].classification == "unexercised"
    assert by_name["rare"].execution_count == 0
    assert by_name["rare"].execution_rate == 0.0
    assert any("UNEXERCISED_BRANCH" in w and "rare" in w for w in warnings)


def test_leaf_dominator_is_required_sink_not_bottleneck() -> None:
    edges = [
        TopologyEdge(source="dispatcher", target="worker"),
        TopologyEdge(source="worker", target="blockchain"),
    ]
    dom = compute_dominator_analysis(
        ["dispatcher", "worker", "blockchain"],
        [(e.source, e.target) for e in edges],
    )
    trace = [
        TraceEvent(step_index=0, example_index=i, node_name="dispatcher", input_tokens=5)
        for i in range(10)
    ] + [
        TraceEvent(step_index=1, example_index=i, node_name="worker", input_tokens=10)
        for i in range(10)
    ] + [
        TraceEvent(step_index=2, example_index=i, node_name="blockchain", input_tokens=5)
        for i in range(10)
    ]
    attrs, warnings = _finalize_attributions(
        ["dispatcher", "worker", "blockchain"],
        phi_qual={"dispatcher": 0.0, "worker": 0.5, "blockchain": -0.01},
        phi_div={"dispatcher": 0.0, "worker": 0.0, "blockchain": 0.0},
        std_err={"dispatcher": 0.0, "worker": 0.0, "blockchain": 0.0},
        loo_deltas={"dispatcher": 0.0, "worker": 0.5, "blockchain": 0.0},
        div_rates={"dispatcher": 0.0, "worker": 0.0, "blockchain": 0.0},
        baseline_trace=trace,
        threshold=0.03,
        method="exact",
        df=1.0,
        score_bounds=(0.0, 1.0),
        dom=dom,
        query_count=10,
        min_pruning_queries=10,
        static_edges=edges,
    )
    by_name = {a.node_name: a for a in attrs}
    assert by_name["dispatcher"].classification == "structural_bottleneck"
    assert by_name["blockchain"].classification == "required_sink"
    assert not any("LOW_QUERY_COVERAGE" in w for w in warnings)


def test_ten_plus_queries_enables_pruning_safe() -> None:
    cls, _ = _classify_node(
        phi=0.0,
        loo=0.0,
        avg_tokens=100.0,
        avg_latency_ms=5.0,
        threshold=0.03,
        method="adaptive_kernelshap",
        is_structural_bottleneck=False,
        execution_count=10,
        query_count=10,
        min_pruning_queries=10,
    )
    assert cls == "prunable"


def test_classify_state_key_tiers_splits_dead_vs_unexercised() -> None:
    from graphshap.slicer import classify_state_key_tiers

    res = classify_state_key_tiers(
        all_keys={"orphan_tag", "retry_flag", "user_query"},
        trace_reads={"user_query": {"planner"}},
        static_key_readers={
            "retry_flag": {"error_handler", "__router__"},
            "user_query": {"planner"},
        },
    )
    assert res["statically_dead"] == {"orphan_tag": []}
    assert res["unexercised_in_replay"] == {"retry_flag": ["__router__", "error_handler"]}
    assert res["exercised"] == {"user_query": ["planner"]}


def test_slicer_separates_statically_dead_from_unexercised_in_replay() -> None:
    from typing import Any, TypedDict
    from langgraph.graph import END, StateGraph
    from graphshap import GraphProfiler

    class S(TypedDict, total=False):
        answer: str
        orphan_key: str
        retry_hint: str

    def writer(s: S) -> dict[str, Any]:
        return {"answer": "ok", "orphan_key": "x", "retry_hint": "y"}

    def reader(s: S) -> dict[str, Any]:
        # Carries keys forward in state without affecting the scored answer
        _ = (s.get("orphan_key"), s.get("retry_hint"))
        return {"answer": s.get("answer", "")}

    g = StateGraph(S)
    g.add_node("writer", writer)
    g.add_node("reader", reader)
    g.set_entry_point("writer")
    g.add_edge("writer", "reader")
    g.add_edge("reader", END)
    app = g.compile()

    rep = GraphProfiler(
        app=app,
        scorer=lambda _ex, out: 1.0 if out.get("answer") == "ok" else 0.0,
        mode="exact",
        run_context_slicer=True,
        run_consensus_check=False,
        static_key_readers={
            "answer": {"reader"},
            "retry_hint": {"error_handler"},
            # orphan_key intentionally absent -> never read anywhere statically
        },
    ).run([{"answer": ""}])

    by_key = {s.state_key: s for s in rep.context_slices if s.target_node == "reader"}
    assert by_key["orphan_key"].coverage_tier == "statically_dead"
    assert by_key["orphan_key"].verdict == "dead_weight"
    assert by_key["retry_hint"].coverage_tier == "unexercised_in_replay"
    assert by_key["retry_hint"].verdict == "unexercised_in_replay"
    assert by_key["retry_hint"].static_readers == ["error_handler"]
