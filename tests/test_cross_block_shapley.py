"""Cross-block Tarjan BCC vs. full-graph 4-mask Shapley attribution tests."""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler
from graphshap.adapters import resolve_adapter
from graphshap.idg import compute_biconnected_components
from graphshap.masking import ExecutionContext
from graphshap.shapley import CoalitionRunner, _run_block_exact


class _AndState(TypedDict, total=False):
    needs_review: bool
    reviewed: bool
    done: bool


class _OrState(TypedDict, total=False):
    a_ok: bool
    b_ok: bool
    done: bool


def _exact_4mask_shapley(
    adapter: Any,
    scorer: Any,
    node_a: str,
    node_b: str,
) -> tuple[dict[tuple[int, int], float], float, float]:
    vals: dict[tuple[int, int], float] = {}
    for a_on in (0, 1):
        for b_on in (0, 1):
            masked: set[str] = set()
            if not a_on:
                masked.add(node_a)
            if not b_on:
                masked.add(node_b)
            out = adapter.run_once({}, ExecutionContext(masked_nodes=frozenset(masked)))
            vals[(a_on, b_on)] = float(scorer({}, out))
    phi_a = 0.5 * (vals[(1, 0)] - vals[(0, 0)]) + 0.5 * (vals[(1, 1)] - vals[(0, 1)])
    phi_b = 0.5 * (vals[(0, 1)] - vals[(0, 0)]) + 0.5 * (vals[(1, 1)] - vals[(1, 0)])
    return vals, phi_a, phi_b


def _build_and_gate_graph():
    def start_prep(s: _AndState) -> dict[str, Any]:
        return {}

    def node_a(s: _AndState) -> dict[str, Any]:
        return {"needs_review": True}

    def cut_c(s: _AndState) -> dict[str, Any]:
        return {}

    def node_b(s: _AndState) -> dict[str, Any]:
        return {"reviewed": True}

    def skip_b(s: _AndState) -> dict[str, Any]:
        return {"reviewed": False}

    def final_out(s: _AndState) -> dict[str, Any]:
        return {"done": True}

    def route(s: _AndState) -> str:
        return "B" if s.get("needs_review") else "skip_b"

    g = StateGraph(_AndState)
    for nm, fn in [
        ("start_prep", start_prep),
        ("A", node_a),
        ("C", cut_c),
        ("B", node_b),
        ("skip_b", skip_b),
        ("final_out", final_out),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("start_prep")
    g.add_edge("start_prep", "A")
    g.add_edge("A", "C")
    g.add_edge("start_prep", "C")
    g.add_conditional_edges("C", route, {"B": "B", "skip_b": "skip_b"})
    g.add_edge("B", "final_out")
    g.add_edge("skip_b", "final_out")
    g.add_edge("final_out", END)
    return g.compile()


def _build_or_gate_graph():
    def start_prep(s: _OrState) -> dict[str, Any]:
        return {}

    def node_a(s: _OrState) -> dict[str, Any]:
        return {"a_ok": True}

    def cut_c(s: _OrState) -> dict[str, Any]:
        return {}

    def node_b(s: _OrState) -> dict[str, Any]:
        return {"b_ok": True}

    def final_out(s: _OrState) -> dict[str, Any]:
        return {"done": True}

    g = StateGraph(_OrState)
    for nm, fn in [
        ("start_prep", start_prep),
        ("A", node_a),
        ("C", cut_c),
        ("B", node_b),
        ("final_out", final_out),
    ]:
        g.add_node(nm, fn)
    g.set_entry_point("start_prep")
    g.add_edge("start_prep", "A")
    g.add_edge("A", "C")
    g.add_edge("start_prep", "C")
    g.add_edge("C", "B")
    g.add_edge("B", "final_out")
    g.add_edge("C", "final_out")
    g.add_edge("final_out", END)
    return g.compile()


def test_cross_block_and_gate_tarjan_vs_full_4mask() -> None:
    app = _build_and_gate_graph()
    scorer = lambda _ex, out: 1.0 if out.get("reviewed") else 0.0
    adapter = resolve_adapter(app)
    nodes, edges = adapter.extract_topology()
    edge_pairs = [(e.source, e.target) for e in edges if e.source in nodes and e.target in nodes and e.source != e.target]
    blocks, aps = compute_biconnected_components(nodes, edge_pairs)
    assert "C" in aps
    assert len(blocks) >= 2

    vals, phi_a_4, phi_b_4 = _exact_4mask_shapley(adapter, scorer, "A", "B")
    assert vals == {(0, 0): 0.0, (1, 0): 0.0, (0, 1): 0.0, (1, 1): 1.0}
    assert phi_a_4 == 0.5
    assert phi_b_4 == 0.5

    # Raw block-local Tarjan attribution (before cross-block escalation guard)
    runner = CoalitionRunner(
        adapter=adapter,
        dataset=[{}],
        scorer=scorer,
        profiled_nodes=list(nodes),
    )
    bl_phi_q, _, _, _ = asyncio.run(
        _run_block_exact(runner, blocks, list(nodes), frozenset(nodes), edge_pairs)
    )
    bl_sum = sum(bl_phi_q.values())
    full_delta = 1.0 - 0.0
    raw_gap = abs(bl_sum - full_delta)
    raw_ratio = raw_gap / max(abs(full_delta), 1e-9)

    # Full GraphSHAP mode="block_exact" (with cross-block escalation guard enabled)
    rep = GraphProfiler(
        app=app,
        scorer=scorer,
        mode="block_exact",
        max_replays=64,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])
    by_n = rep.node_map()

    print("\n=== CROSS-BLOCK AND-GATE ===")
    print(f"  blocks               : {blocks}")
    print(f"  articulation points  : {sorted(aps)}")
    print(f"  4-mask vals          : {vals}")
    print(f"  exact 4-mask Shapley : A={phi_a_4:+.4f}, B={phi_b_4:+.4f}")
    print(f"  raw block-local      : A={bl_phi_q['A']:+.4f}, B={bl_phi_q['B']:+.4f}, sum={bl_sum:+.4f}, gap={raw_gap:.4f}, ratio={raw_ratio:.4f}")
    print(f"  GraphSHAP block_exact: method={rep.stats.method}, block_esc={rep.stats.block_escalated}, A={by_n['A'].shapley_value:+.4f} ({by_n['A'].classification}), B={by_n['B'].shapley_value:+.4f} ({by_n['B'].classification}), sum={sum(a.shapley_value for a in rep.attributions):+.4f}, gap={rep.reconciliation_gap:.6f}, ratio={rep.reconciliation_ratio:.6f}, non_additive_warning={rep.non_additive_warning}")

    assert raw_ratio > 0.15
    assert rep.stats.block_escalated is True
    assert by_n["A"].classification == "essential"
    assert by_n["B"].classification == "essential"


def test_cross_block_or_gate_tarjan_vs_full_4mask() -> None:
    app = _build_or_gate_graph()
    scorer = lambda _ex, out: 1.0 if (out.get("a_ok") or out.get("b_ok")) else 0.0
    adapter = resolve_adapter(app)
    nodes, edges = adapter.extract_topology()
    edge_pairs = [(e.source, e.target) for e in edges if e.source in nodes and e.target in nodes and e.source != e.target]
    blocks, aps = compute_biconnected_components(nodes, edge_pairs)
    assert "C" in aps
    assert len(blocks) >= 2

    vals, phi_a_4, phi_b_4 = _exact_4mask_shapley(adapter, scorer, "A", "B")
    assert vals == {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 1.0, (1, 1): 1.0}
    assert phi_a_4 == 0.5
    assert phi_b_4 == 0.5

    # Raw block-local Tarjan attribution (before cross-block escalation guard)
    runner = CoalitionRunner(
        adapter=adapter,
        dataset=[{}],
        scorer=scorer,
        profiled_nodes=list(nodes),
    )
    bl_phi_q, _, _, _ = asyncio.run(
        _run_block_exact(runner, blocks, list(nodes), frozenset(nodes), edge_pairs)
    )
    bl_sum = sum(bl_phi_q.values())
    full_delta = 1.0 - 0.0
    raw_gap = abs(bl_sum - full_delta)
    raw_ratio = raw_gap / max(abs(full_delta), 1e-9)

    # Full GraphSHAP mode="block_exact"
    rep = GraphProfiler(
        app=app,
        scorer=scorer,
        mode="block_exact",
        max_replays=64,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])
    by_n = rep.node_map()

    # Final trimmed-graph replay check: pruning both A and B collapses score from 1.0 -> 0.0
    out_full = adapter.run_once({}, ExecutionContext(masked_nodes=frozenset()))
    out_pruned_both = adapter.run_once({}, ExecutionContext(masked_nodes=frozenset({"A", "B"})))
    score_full = float(scorer({}, out_full))
    score_pruned_both = float(scorer({}, out_pruned_both))

    print("\n=== CROSS-BLOCK OR-GATE ===")
    print(f"  blocks               : {blocks}")
    print(f"  articulation points  : {sorted(aps)}")
    print(f"  4-mask vals          : {vals}")
    print(f"  exact 4-mask Shapley : A={phi_a_4:+.4f}, B={phi_b_4:+.4f}")
    print(f"  raw block-local      : A={bl_phi_q['A']:+.4f}, B={bl_phi_q['B']:+.4f}, sum={bl_sum:+.4f}, gap={raw_gap:.4f}, ratio={raw_ratio:.4f}")
    print(f"  GraphSHAP block_exact: method={rep.stats.method}, block_esc={rep.stats.block_escalated}, A={by_n['A'].shapley_value:+.4f} ({by_n['A'].classification}), B={by_n['B'].shapley_value:+.4f} ({by_n['B'].classification}), sum={sum(a.shapley_value for a in rep.attributions):+.4f}, gap={rep.reconciliation_gap:.6f}, ratio={rep.reconciliation_ratio:.6f}, non_additive_warning={rep.non_additive_warning}")
    print(f"  trimmed replay check : full={score_full:.4f} vs prune(A,B)={score_pruned_both:.4f} (regression={score_pruned_both - score_full:+.4f})")

    assert raw_ratio > 0.15
    assert rep.stats.block_escalated is True
    assert score_pruned_both < score_full
    # After escalation, GraphSHAP refuses to mark both A and B prunable
    assert not (
        by_n["A"].classification in {"prunable", "prunable_on_sample"}
        and by_n["B"].classification in {"prunable", "prunable_on_sample"}
    )
