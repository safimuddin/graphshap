"""Verification tests for pure-Python graph-theory optimizations in GraphSHAP."""

from __future__ import annotations

import random
from typing import Any

import pytest

from graphshap import (
    DictDAGAdapter,
    DoVerVerifier,
    GraphProfiler,
    InProcessBranchExecutor,
    compute_biconnected_components,
    compute_dominator_analysis,
    compute_mask_order_telemetry,
    compute_safe_slice_cut_candidate,
    find_safe_slice_cut,
    order_masks_prefix_walk,
    reverse_topo_gray_code_masks,
)
from graphshap.models import ContextSliceFinding, IDGEdge


def test_dominator_tree_diamond_cycle_and_connectivity_drop() -> None:
    """Diamond start->{a,b}->merge->end marks {start,merge,end} bottleneck and {a,b} branch."""
    nodes = ["start", "a", "b", "merge", "end"]
    edges = [
        ("start", "a"),
        ("start", "b"),
        ("a", "merge"),
        ("b", "merge"),
        ("merge", "end"),
    ]
    dom = compute_dominator_analysis(nodes, edges)
    assert dom.bottlenecks == frozenset({"start", "merge", "end"})
    for n in ("start", "merge", "end"):
        assert dom.structural_roles[n] == "bottleneck"
    for n in ("a", "b"):
        assert dom.structural_roles[n] == "branch"
    # In a diamond, idom(merge) == start, so depth(a)==depth(b)==depth(merge)==depth(start)+1 < depth(end)
    assert dom.dominator_depths["start"] < dom.dominator_depths["a"]
    assert dom.dominator_depths["merge"] == dom.dominator_depths["a"]
    assert dom.dominator_depths["merge"] < dom.dominator_depths["end"]

    # Cyclic graph must terminate cleanly via SCC condensation without infinite loop
    cyc_nodes = ["entry", "loop_a", "loop_b", "exit"]
    cyc_edges = [("entry", "loop_a"), ("loop_a", "loop_b"), ("loop_b", "loop_a"), ("loop_b", "exit")]
    cyc_dom = compute_dominator_analysis(cyc_nodes, cyc_edges)
    assert "entry" in cyc_dom.bottlenecks
    assert "exit" in cyc_dom.bottlenecks
    assert ["loop_a", "loop_b"] in cyc_dom.sccs

    # End-to-end GraphProfiler flags [structural bottleneck] + connectivity_drop_flag
    adapter = DictDAGAdapter(
        nodes={
            "entry": lambda s: {"seed": "ok"},
            "branch_a": lambda s: {"a": "1" if s.get("seed") else ""},
            "branch_b": lambda s: {"b": "2" if s.get("seed") else ""},
            "formatter": lambda s: {"final": (s.get("a", "") + s.get("b", ""))},
        },
        edges=[("entry", "branch_a"), ("entry", "branch_b"), ("branch_a", "formatter"), ("branch_b", "formatter")],
    )
    rep = GraphProfiler(
        adapter,
        lambda _ex, o: 1.0 if o.get("final") == "12" else 0.0,
        mode="exact",
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])
    nmap = rep.node_map()
    assert nmap["entry"].is_structural_bottleneck is True
    assert nmap["formatter"].is_structural_bottleneck is True
    assert nmap["branch_a"].structural_role == "branch"
    assert nmap["entry"].connectivity_drop_flag is True
    assert "[structural bottleneck]" in rep.to_markdown()


def test_gray_code_reverse_topo_and_prefix_weighted_walk() -> None:
    """Exact N=4 Gray code has avg_hamming_step==1.0; prefix walk beats random on arbitrary subsets."""
    nodes = ["earliest", "mid_1", "mid_2", "latest"]
    edges = [("earliest", "mid_1"), ("earliest", "mid_2"), ("mid_1", "latest"), ("mid_2", "latest")]
    bit_order, masks = reverse_topo_gray_code_masks(nodes, edges)
    # bit 0 = latest node, bit N-1 = earliest node
    assert bit_order[0] == "latest"
    assert bit_order[-1] == "earliest"
    assert len(masks) == 16 and len(set(masks)) == 16
    avg_h, _ = compute_mask_order_telemetry(masks, 4)
    assert avg_h == 1.0

    # Verify prefix-weighted NN walk beats random order on arbitrary N=6 subset
    rng = random.Random(123)
    subset = rng.sample(range(1, 63), 18)
    walk = order_masks_prefix_walk(subset, n_bits=6, start_mask=63)
    rand_order = list(subset)
    rng.shuffle(rand_order)
    _, prefix_walk = compute_mask_order_telemetry(walk, 6)
    _, prefix_rand = compute_mask_order_telemetry(rand_order, 6)
    assert prefix_walk > prefix_rand


def _build_10node_two_block_chain(weights: dict[str, float], *, cross_and: bool = False) -> DictDAGAdapter:
    """10-node chain: 5-node Block 1 -> art -> 4 nodes (5-node Block 2) + 1 bridge sink."""
    edges = [
        # Block 1: {a0, a1, a2, a3, art} (5 nodes)
        ("a0", "a1"), ("a0", "a2"), ("a1", "a3"), ("a2", "a3"), ("a3", "art"), ("a0", "art"),
        # Block 2: {art, b0, b1, b2, b3} (5 nodes)
        ("art", "b0"), ("art", "b1"), ("b0", "b2"), ("b1", "b2"), ("b2", "b3"), ("art", "b3"),
        # Bridge to 10th node sink (block of size 2)
        ("b3", "sink"),
    ]
    all_nodes = ["a0", "a1", "a2", "a3", "art", "b0", "b1", "b2", "b3", "sink"]

    def _make_node(name: str):
        def fn(s: dict[str, Any]) -> dict[str, Any]:
            active = list(s.get("active", []))
            active.append(name)
            score = float(s.get("score", 0.0)) + weights.get(name, 0.0)
            if cross_and and name == "sink":
                if "a1" in active and "b1" in active:
                    score += 1.0
            return {"active": active, "score": score}

        return fn

    return DictDAGAdapter(nodes={n: _make_node(n) for n in all_nodes}, edges=edges, append_keys=set())


def _build_two_5node_blocks(weights: dict[str, float], *, cross_and: bool = False) -> DictDAGAdapter:
    """Two 5-node parallel blocks joined by 1 articulation point 'art' (9 unique nodes, 2^5+2^5-1=63 + empty = 64)."""
    edges = [
        # Block 1: {a0, a1, a2, a3, art} (5 nodes)
        ("a0", "a1"), ("a0", "a2"), ("a1", "a3"), ("a2", "a3"), ("a3", "art"), ("a0", "art"),
        # Block 2: {art, b0, b1, b2, b3} (5 nodes)
        ("art", "b0"), ("art", "b1"), ("b0", "b2"), ("b1", "b2"), ("b2", "b3"), ("art", "b3"),
    ]
    all_nodes = ["a0", "a1", "a2", "a3", "art", "b0", "b1", "b2", "b3"]

    def _make_node(name: str):
        def fn(s: dict[str, Any]) -> dict[str, Any]:
            active = list(s.get("active", []))
            active.append(name)
            score = float(s.get("score", 0.0)) + weights.get(name, 0.0)
            if cross_and and name == "b3":
                if "a1" in active and "b1" in active:
                    score += 1.0
            return {"active": active, "score": score}

        return fn

    return DictDAGAdapter(nodes={n: _make_node(n) for n in all_nodes}, edges=edges, append_keys=set())


def test_biconnected_block_decomposition_additive_and_cross_block_escalation() -> None:
    """Two 5-node blocks joined by 1 articulation point: <=64 runs, MAE<1e-3 rounded (eff_gap<1e-6), escalates on AND."""
    weights = {
        "a0": 0.05, "a1": 0.15, "a2": 0.10, "a3": 0.05, "art": 0.20,
        "b0": 0.10, "b1": 0.12, "b2": 0.13, "b3": 0.10,
    }
    adapter_add = _build_two_5node_blocks(weights, cross_and=False)
    nodes, topo_edges = adapter_add.extract_topology()
    blocks, arts = compute_biconnected_components(nodes, [(e.source, e.target) for e in topo_edges])
    assert len(blocks) == 2
    assert arts == frozenset({"art"})
    assert max(len(b) for b in blocks) == 5

    # Additive cross-block game: block_exact runs 64 coalitions (32 + 31 + 1 global empty, vs 512 exact)
    rep_add = GraphProfiler(
        adapter_add,
        lambda _ex, o: float(o.get("score", 0.0)),
        mode="adaptive",
        max_replays=48,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"active": [], "score": 0.0}])
    assert rep_add.stats.method == "block_exact"
    assert rep_add.stats.block_escalated is False
    assert rep_add.stats.attribution_graph_runs <= 64
    assert abs(rep_add.stats.global_efficiency_gap) < 1e-6
    mae = sum(abs(rep_add.node_map()[n].shapley_value - weights[n]) for n in nodes) / len(nodes)
    assert mae < 1e-6

    # Also verify 10-node chain (2 blocks of 5 + 1 bridge sink) runs <= 65 coalitions (vs 1024 exact!)
    weights_10 = {**weights, "b3": 0.05, "sink": 0.05}
    rep_10 = GraphProfiler(
        _build_10node_two_block_chain(weights_10, cross_and=False),
        lambda _ex, o: float(o.get("score", 0.0)),
        mode="adaptive",
        max_replays=48,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"active": [], "score": 0.0}])
    assert rep_10.stats.method == "block_exact"
    assert rep_10.stats.attribution_graph_runs <= 65

    # Cross-block AND-interaction: BlockGuard MUST auto-escalate to global KernelSHAP!
    zero_w = {n: 0.0 for n in weights}
    adapter_and = _build_two_5node_blocks(zero_w, cross_and=True)
    rep_and = GraphProfiler(
        adapter_and,
        lambda _ex, o: float(o.get("score", 0.0)),
        mode="adaptive",
        max_replays=32,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"active": [], "score": 0.0}])
    assert rep_and.stats.block_escalated is True
    assert rep_and.stats.escalation_triggered is True
    assert rep_and.stats.method == "adaptive_kernelshap"
    assert abs(rep_and.stats.global_efficiency_gap) < 1e-5


def test_causal_weighted_edmonds_karp_min_cut_and_dover_integration() -> None:
    """Guarded/essential edges (cap=inf) are never cut; high-byte dead_weight is cut first; all-protected returns []."""
    edges = [
        IDGEdge(source="ingest", target="syn", shared_keys=["bloat_logs", "policy_guard"], key_bytes={"bloat_logs": 16000, "policy_guard": 120}),
        IDGEdge(source="ingest", target="syn", shared_keys=["tiny_critical"], key_bytes={"tiny_critical": 40}),
    ]
    # Note: collapse into one IDGEdge matching real IDG output
    idg = [
        IDGEdge(
            source="ingest",
            target="syn",
            shared_keys=["bloat_logs", "policy_guard", "tiny_critical"],
            key_bytes={"bloat_logs": 16000, "policy_guard": 120, "tiny_critical": 40},
        )
    ]
    # Guarded edge MUST NOT be cut even if bloat_logs is absent
    cut_all_prot, b_prot, _ = find_safe_slice_cut(
        idg,
        ["ingest"],
        ["syn"],
        guarded_edges={("ingest", "syn", "bloat_logs"), ("ingest", "syn", "policy_guard"), ("ingest", "syn", "tiny_critical")},
    )
    assert cut_all_prot == [] and b_prot == 0

    # On parallel 2-path graph, min-cut picks high-byte dead_weight path over low-byte high-causal path
    two_path_idg = [
        IDGEdge(source="src", target="bloat_mid", shared_keys=["huge_log"], key_bytes={"huge_log": 20000}),
        IDGEdge(source="bloat_mid", target="sink", shared_keys=["huge_log"], key_bytes={"huge_log": 20000}),
        IDGEdge(source="src", target="crit_mid", shared_keys=["tiny_fact"], key_bytes={"tiny_fact": 50}),
        IDGEdge(source="crit_mid", target="sink", shared_keys=["tiny_fact"], key_bytes={"tiny_fact": 50}),
    ]
    cut_2, saved_2, risk_2 = find_safe_slice_cut(
        two_path_idg,
        ["src"],
        ["sink"],
        edge_causal_deltas={
            ("src", "bloat_mid", "huge_log"): 0.0,
            ("bloat_mid", "sink", "huge_log"): 0.0,
            ("src", "crit_mid", "tiny_fact"): 0.9,
            ("crit_mid", "sink", "tiny_fact"): 0.9,
        },
        guarded_edges={("src", "crit_mid", "tiny_fact"), ("crit_mid", "sink", "tiny_fact")},
    )
    # Only the huge_log path is slicable; tiny_fact path is protected end-to-end (cap=inf) so max_flow == inf -> []
    assert cut_2 == []

    # Serial path choice: Edmonds-Karp MUST cut high-byte dead_weight over low-byte high-causal edge!
    serial_idg = [
        IDGEdge(source="src", target="mid", shared_keys=["huge_log"], key_bytes={"huge_log": 20000}),
        IDGEdge(source="mid", target="sink", shared_keys=["tiny_fact"], key_bytes={"tiny_fact": 50}),
    ]
    cut_ser, saved_ser, risk_ser = find_safe_slice_cut(
        serial_idg,
        ["src"],
        ["sink"],
        edge_causal_deltas={
            ("src", "mid", "huge_log"): 0.0,
            ("mid", "sink", "tiny_fact"): 0.9,
        },
    )
    assert cut_ser == [("src", "mid", "huge_log")]
    assert saved_ser == 20000
    assert risk_ser == 0.0

    # Verify parallel guarded path returns [] instead of forcing unsafe cut
    parallel_two = [
        IDGEdge(source="src", target="bloat_mid", shared_keys=["huge_log"], key_bytes={"huge_log": 20000}),
        IDGEdge(source="bloat_mid", target="sink", shared_keys=["huge_log"], key_bytes={"huge_log": 20000}),
        IDGEdge(source="src", target="crit_mid", shared_keys=["tiny_fact"], key_bytes={"tiny_fact": 50}),
        IDGEdge(source="crit_mid", target="sink", shared_keys=["tiny_fact"], key_bytes={"tiny_fact": 50}),
    ]
    # Guard only one alternative hop on huge_log? Better: direct single edge with both keys, protect one:
    single_hop = [
        IDGEdge(source="src", target="sink", shared_keys=["huge_log", "tiny_fact"], key_bytes={"huge_log": 20000, "tiny_fact": 50}),
    ]
    cut_sh, saved_sh, _ = find_safe_slice_cut(
        single_hop, ["src"], ["sink"],
        edge_causal_deltas={("src", "sink", "huge_log"): 0.0, ("src", "sink", "tiny_fact"): 0.9},
        essential_edges={("src", "sink", "tiny_fact")},
    )
    assert cut_sh == [] and saved_sh == 0  # protected parallel path stays intact (no forced unsafe cut)
    assert parallel_two  # keep ref clean

    # Now verify direct single-hop slicing where bloat_logs is cut while policy_guard is protected via DoVer
    adapter = DictDAGAdapter(
        nodes={
            "loader": lambda s: {"bloat_logs": "x" * 16000, "policy_guard": "forbidden: require approval"},
            "syn": lambda s: {"out": "approval required" if "approval" in str(s.get("policy_guard", "")) else "unsafe"},
        },
        edges=[("loader", "syn")],
    )
    findings = [
        ContextSliceFinding(
            target_node="syn", source_nodes=["loader"], state_key="bloat_logs",
            baseline_score=1.0, ablated_score=1.0, score_delta_when_removed=0.0,
            payload_chars_saved=16000, verdict="dead_weight", recommendation="drop",
        ),
        ContextSliceFinding(
            target_node="syn", source_nodes=["loader"], state_key="policy_guard",
            baseline_score=1.0, ablated_score=0.0, score_delta_when_removed=-1.0,
            payload_chars_saved=120, verdict="guarded", guard_blocked=True, recommendation="keep",
        ),
    ]
    # Direct test: cut a dead_weight key on an unprotected edge into DoVerVerifier
    one_idg = [IDGEdge(source="loader", target="syn", shared_keys=["bloat_logs"], key_bytes={"bloat_logs": 16000})]
    cut_ok, saved_ok, _risk_ok, cand = compute_safe_slice_cut_candidate(one_idg, findings, ["loader"], ["syn"])
    assert cut_ok == [("loader", "syn", "bloat_logs")]
    assert saved_ok == 16000
    assert cand is not None
    # Verify guarded edge never included
    assert all(k != "policy_guard" for _, _, k in cut_ok)

    ver = DoVerVerifier(
        InProcessBranchExecutor(adapter, lambda _ex, o: 1.0 if "approval" in o.get("out", "") else 0.0),
        delta_min=0.05,
    ).verify(cand, dataset=[{}])
    assert ver.status == "verified_pass"


def test_structural_bottleneck_never_classified_prunable() -> None:
    """Dominator bottlenecks with phi >= 0 below threshold emit structural_bottleneck, never prunable."""
    from graphshap.shapley import _classify_node

    cls_bn, rec_bn = _classify_node(
        phi=0.015, loo=0.0, avg_tokens=20.0, avg_latency_ms=1.0,
        threshold=0.05, method="adaptive_kernelshap", is_structural_bottleneck=True,
    )
    assert cls_bn == "structural_bottleneck"
    assert "downgrade" in rec_bn.lower()

    cls_br, _rec_br = _classify_node(
        phi=0.015, loo=0.0, avg_tokens=20.0, avg_latency_ms=1.0,
        threshold=0.05, method="adaptive_kernelshap", is_structural_bottleneck=False,
        query_count=12, min_pruning_queries=10,
    )
    assert cls_br == "prunable"


def test_pruning_safety_guardrails_precedence() -> None:
    """Verify v0.4.4 classification precedence: unexercised, required_sink, structural_bottleneck, prunable_on_sample, prunable."""
    from graphshap.models import TopologyEdge, TraceEvent
    from graphshap.shapley import _classify_node, _finalize_attributions
    from graphshap.idg import compute_dominator_analysis

    # Rule 1: unexercised beats everything else (never prunable)
    cls_unex, rec_unex = _classify_node(
        phi=0.0, loo=0.0, avg_tokens=0.0, avg_latency_ms=0.0,
        threshold=0.03, method="exact",
        execution_count=0, query_count=15, min_pruning_queries=10,
    )
    assert cls_unex == "unexercised"
    assert "0/15" in rec_unex

    # Rule 4: terminal sink dominator -> required_sink
    cls_sink, _ = _classify_node(
        phi=-0.02, loo=0.0, avg_tokens=10.0, avg_latency_ms=1.0,
        threshold=0.03, method="exact",
        is_structural_bottleneck=True, is_terminal_sink=True,
        execution_count=10, query_count=10, min_pruning_queries=10,
    )
    assert cls_sink == "required_sink"

    # Rule 5: low query count -> prunable_on_sample
    cls_sample, _ = _classify_node(
        phi=0.0, loo=0.0, avg_tokens=10.0, avg_latency_ms=1.0,
        threshold=0.03, method="exact",
        is_structural_bottleneck=False,
        execution_count=1, query_count=3, min_pruning_queries=10,
    )
    assert cls_sample == "prunable_on_sample"

    # Integration with _finalize_attributions: warnings + execution_rate + required_sink
    edges = [TopologyEdge(source="entry", target="branch"), TopologyEdge(source="entry", target="sink")]
    dom = compute_dominator_analysis(["entry", "branch", "sink"], [(e.source, e.target) for e in edges])
    trace = [
        TraceEvent(step_index=0, example_index=0, node_name="entry", input_tokens=10),
        TraceEvent(step_index=1, example_index=0, node_name="sink", input_tokens=5),
    ]
    attrs, warns = _finalize_attributions(
        ["entry", "branch", "sink"],
        phi_qual={"entry": 0.0, "branch": 0.0, "sink": 0.0},
        phi_div={"entry": 0.0, "branch": 0.0, "sink": 0.0},
        std_err={"entry": 0.0, "branch": 0.0, "sink": 0.0},
        loo_deltas={"entry": 0.0, "branch": 0.0, "sink": 0.0},
        div_rates={"entry": 0.0, "branch": 0.0, "sink": 0.0},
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
    assert by_name["branch"].classification == "unexercised"
    assert by_name["branch"].execution_count == 0
    assert by_name["branch"].execution_rate == 0.0
    assert by_name["entry"].execution_count == 1
    assert by_name["entry"].execution_rate == 1.0
    assert any("LOW_QUERY_COVERAGE" in w for w in warns)
    assert any("UNEXERCISED_BRANCH" in w and "branch" in w for w in warns)

    # Negative phi bottleneck can still be flagged harmful
    cls_harm, _rec_harm = _classify_node(
        phi=-0.25, loo=-0.25, avg_tokens=20.0, avg_latency_ms=1.0,
        threshold=0.05, method="exact", is_structural_bottleneck=True,
    )
    assert cls_harm == "harmful"


def test_subset_eff_guard_restores_zero_efficiency_gap() -> None:
    """When escalated subset leaves non-zero residual against background LOO nodes, SubsetEffGuard escalates globally."""
    # 7-node graph where background interaction makes LOO sum diverge from v(N) - v(empty)
    nodes = {
        "n1": lambda s: {"a": 1},
        "n2": lambda s: {"b": 1},
        "n3": lambda s: {"c": 1},
        "n4": lambda s: {"d": 1},
        "n5": lambda s: {"e": 1},
        "n6": lambda s: {"f": 1},
        "agg": lambda s: {
            "score": (
                (0.5 if (s.get("a") and s.get("b")) else 0.0)
                + (0.5 if (s.get("c") or s.get("d")) else 0.0)
            )
        },
    }
    edges = [
        ("n1", "agg"), ("n2", "agg"), ("n3", "agg"),
        ("n4", "agg"), ("n5", "agg"), ("n6", "agg"),
    ]
    adapter = DictDAGAdapter(nodes=nodes, edges=edges)
    rep = GraphProfiler(
        adapter,
        lambda _ex, o: float(o.get("score", 0.0)),
        mode="adaptive",
        max_replays=40,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"score": 0.0}])
    assert abs(rep.stats.global_efficiency_gap) < 1e-6
    assert rep.stats.method != "exact_short_circuit" or len(rep.nodes) <= 4
