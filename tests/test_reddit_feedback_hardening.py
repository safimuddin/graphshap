"""Unit tests for Reddit feedback hardening: protected nodes/keys & non-additive reconciliation."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler


def test_protected_refusal_node_and_audit_trail_key_never_pruned() -> None:
    """Protected refusal node and audit-trail key must be labeled PROTECTED and excluded from prune candidates."""

    class S(TypedDict, total=False):
        answer: str
        audit_trail: str
        junk_note: str

    def main_worker(s: S) -> dict[str, Any]:
        return {"answer": "ok", "audit_trail": "approved_by_policy_v1", "junk_note": "unused"}

    def refusal_guard(s: S) -> dict[str, Any]:
        # Does not alter happy-path answer, so naive attribution would look flat/prunable
        return {}

    def finalizer(s: S) -> dict[str, Any]:
        _ = (s.get("audit_trail"), s.get("junk_note"))
        return {"answer": s.get("answer", "")}

    g = StateGraph(S)
    g.add_node("main_worker", main_worker)
    g.add_node("refusal_guard", refusal_guard)
    g.add_node("finalizer", finalizer)
    g.set_entry_point("main_worker")
    g.add_edge("main_worker", "refusal_guard")
    g.add_edge("main_worker", "finalizer")
    g.add_edge("refusal_guard", END)
    g.add_edge("finalizer", END)
    app = g.compile()

    rep = GraphProfiler(
        app=app,
        scorer=lambda _ex, out: 1.0 if out.get("answer") == "ok" else 0.0,
        mode="exact",
        protected_nodes={"refusal_guard"},
        protected_keys={"audit_trail"},
        run_context_slicer=True,
        run_consensus_check=False,
        min_pruning_queries=1,
    ).run([{"answer": ""}])

    by_node = rep.node_map()
    assert by_node["refusal_guard"].classification == "PROTECTED"
    assert "PROTECTED" in by_node["refusal_guard"].recommendation

    non_protected_recs = [r for r in rep.pruning_recommendations() if not r.startswith("[PROTECTED]")]
    assert not any("refusal_guard" in r for r in non_protected_recs)
    assert not any("audit_trail" in r for r in non_protected_recs)

    by_key = {s.state_key: s for s in rep.context_slices if s.target_node == "finalizer"}
    assert by_key["audit_trail"].verdict == "PROTECTED"
    assert "PROTECTED" in by_key["audit_trail"].recommendation
    assert by_key["junk_note"].verdict == "dead_weight"

    md = rep.to_markdown()
    assert "PROTECTED" in md


def test_reconciliation_additive_graph_no_warning() -> None:
    """Purely additive graph should satisfy efficiency with non_additive_warning=False."""

    class S(TypedDict, total=False):
        a_ok: bool
        b_ok: bool

    def node_a(s: S) -> dict[str, Any]:
        return {"a_ok": True}

    def node_b(s: S) -> dict[str, Any]:
        return {"b_ok": True}

    g = StateGraph(S)
    g.add_node("node_a", node_a)
    g.add_node("node_b", node_b)
    g.set_entry_point("node_a")
    g.add_edge("node_a", "node_b")
    g.add_edge("node_b", END)
    app = g.compile()

    rep = GraphProfiler(
        app=app,
        scorer=lambda _ex, out: (0.5 if out.get("a_ok") else 0.0) + (0.5 if out.get("b_ok") else 0.0),
        mode="loo",
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])

    assert rep.reconciliation_gap <= 1e-6
    assert rep.reconciliation_ratio <= 0.15
    assert rep.non_additive_warning is False


def test_reconciliation_synergistic_pair_triggers_warning() -> None:
    """Strongly synergistic pair where value appears only when both nodes run triggers non_additive_warning."""

    class S(TypedDict, total=False):
        has_a: bool
        has_b: bool

    def node_a(s: S) -> dict[str, Any]:
        return {"has_a": True}

    def node_b(s: S) -> dict[str, Any]:
        return {"has_b": True}

    g = StateGraph(S)
    g.add_node("node_a", node_a)
    g.add_node("node_b", node_b)
    g.set_entry_point("node_a")
    g.add_edge("node_a", "node_b")
    g.add_edge("node_b", END)
    app = g.compile()

    # In LOO mode, removing either node drops score from 1.0 -> 0.0 so sum(LOO) = 2.0 vs full_run_delta = 1.0 (gap=1.0, ratio=1.0 > 0.15)
    rep = GraphProfiler(
        app=app,
        scorer=lambda _ex, out: 1.0 if (out.get("has_a") and out.get("has_b")) else 0.0,
        mode="loo",
        additivity_warn_threshold=0.15,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])

    assert rep.reconciliation_gap > 0.15
    assert rep.reconciliation_ratio > 0.15
    assert rep.non_additive_warning is True
    assert any("non-additive" in w.lower() or "interaction" in w.lower() for w in rep.coverage_warnings)
    assert "non-additive" in rep.to_markdown().lower() or "interaction" in rep.to_markdown().lower()
