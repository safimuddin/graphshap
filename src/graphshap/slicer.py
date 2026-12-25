"""Boundary-safe back-to-front Context Slicer with ddmin, pairwise interaction checks, and RARE_SLICE_GUARD."""

from __future__ import annotations

from typing import Any

from graphshap.models import ContextSliceFinding, IDGEdge
from graphshap.sanitize import GuardPolicy, check_rare_slice_guard, extract_causal_ids
from graphshap.shapley import CoalitionRunner


def _collect_protected_ids(dataset: list[dict[str, Any]], baseline_trace: list[Any]) -> set[str]:
    """Gather causal identifiers referenced across dataset/WRITE steps to protect from slicing."""
    ids: set[str] = set()
    for ex in dataset:
        for k, v in ex.items():
            if any(w in k.lower() for w in ("write", "order", "ticket", "invoice", "refund", "id")):
                ids |= extract_causal_ids(v)
    for ev in baseline_trace:
        if any(w in ev.node_name.lower() for w in ("write", "refund", "ticket", "execute", "pay", "email")):
            ids |= extract_causal_ids(ev.output_preview)
    return ids


def ddmin_minimal_subset(
    items: list[str],
    test_fn: Any,
) -> list[str]:
    """Classic Zeller Delta Debugging (ddmin) returning a minimal subset preserving `test_fn(sub) == True`."""
    if not items:
        return []
    n = 2
    current = list(items)
    while len(current) >= 2:
        chunk_size = max(1, len(current) // n)
        chunks = [current[i : i + chunk_size] for i in range(0, len(current), chunk_size)]
        some_complement_failed = False
        for idx in range(len(chunks)):
            complement = [x for j, c in enumerate(chunks) if j != idx for x in c]
            if complement and test_fn(complement):
                current = complement
                n = max(n - 1, 2)
                some_complement_failed = True
                break
        if not some_complement_failed:
            if n >= len(current):
                break
            n = min(len(current), n * 2)
    return current


def classify_state_key_tiers(
    all_keys: set[str],
    trace_reads: dict[str, set[str]],
    static_key_readers: dict[str, set[str]],
) -> dict[str, dict[str, list[str]]]:
    """Split state keys into statically dead vs. unexercised in replay vs. exercised.

    Useful for auditing dozens of small orphan keys carried forward across nodes:
    - statically_dead: never read by any node or conditional edge in static graph definition.
    - unexercised_in_replay: statically read by at least one node/edge that never fired in replay.
    - exercised: read at least once during the recorded replay trace.
    """
    statically_dead: dict[str, list[str]] = {}
    unexercised: dict[str, list[str]] = {}
    exercised: dict[str, list[str]] = {}
    for k in sorted(all_keys):
        s_readers = sorted(static_key_readers.get(k, set()))
        t_readers = sorted(trace_reads.get(k, set()))
        if not s_readers and not t_readers:
            statically_dead[k] = []
        elif t_readers:
            exercised[k] = t_readers
        else:
            unexercised[k] = s_readers
    return {
        "statically_dead": statically_dead,
        "unexercised_in_replay": unexercised,
        "exercised": exercised,
    }


async def aanalyze_context_slices(
    runner: CoalitionRunner,
    idg_edges: list[IDGEdge],
    baseline_score: float,
    *,
    threshold: float = 0.02,
    guard_policy: GuardPolicy = "balanced",
    baseline_trace: list[Any] | None = None,
    enable_pairwise_check: bool = True,
    use_pointer_stubs: bool = False,
    static_key_readers: dict[str, set[str]] | None = None,
    protected_keys: set[str] | None = None,
) -> list[ContextSliceFinding]:
    """Back-to-front boundary-safe key slicing with RARE_SLICE_GUARD and 2-key interaction probing."""
    incoming_keys: dict[str, dict[str, tuple[set[str], int]]] = {}
    for edge in idg_edges:
        per_target = incoming_keys.setdefault(edge.target, {})
        for key in edge.shared_keys:
            # Use exact per-key byte count (never duplicated whole-node preview length!)
            kb = int(edge.key_bytes.get(key, 0))
            if key not in per_target:
                per_target[key] = ({edge.source}, kb)
            else:
                sources, prev_bytes = per_target[key]
                sources.add(edge.source)
                per_target[key] = (sources, max(prev_bytes, kb))

    # Collect all non-empty sample values from dataset + baseline_trace for guard checks
    sample_values: dict[str, list[Any]] = {}
    for ex in runner.dataset:
        for k, v in ex.items():
            if v not in (None, "", [], {}):
                sample_values.setdefault(k, []).append(v)
    if baseline_trace:
        for ev in baseline_trace:
            if not ev.masked and ev.keys_written:
                for k in ev.keys_written:
                    if ev.key_samples and k in ev.key_samples:
                        sample_values.setdefault(k, []).append(ev.key_samples[k])
                    elif ev.output_preview:
                        sample_values.setdefault(k, []).append(ev.output_preview)

    protected_ids = _collect_protected_ids(runner.dataset, baseline_trace or [])
    executed_nodes: set[str] = {
        ev.node_name for ev in (baseline_trace or []) if not getattr(ev, "masked", False)
    }
    all_active = frozenset(runner.profiled_nodes)
    findings: list[ContextSliceFinding] = []
    prev_mask_style = runner.mask_style
    if use_pointer_stubs:
        runner.mask_style = "pointer_stub"

    try:
        # Process back-to-front (reverse topological/name order) to maximize KV-cache prefix reuse
        ordered_targets = [n for n in reversed(runner.profiled_nodes) if n in incoming_keys]
        for target_node in ordered_targets:
            key_map = incoming_keys[target_node]
            if len(key_map) < 2:
                continue

            dead_candidates: list[str] = []
            per_key_delta: dict[str, float] = {}

            for state_key, (sources, payload_bytes) in sorted(key_map.items()):
                if protected_keys and state_key in protected_keys:
                    findings.append(
                        ContextSliceFinding(
                            target_node=target_node,
                            source_nodes=sorted(sources),
                            state_key=state_key,
                            baseline_score=round(baseline_score, 4),
                            ablated_score=round(baseline_score, 4),
                            score_delta_when_removed=0.0,
                            payload_chars_saved=0,
                            verdict="PROTECTED",
                            protected_reason="listed in protected_keys",
                            guard_blocked=True,
                            guard_reason="protected_keys",
                            stub_used="none",
                            recommendation=(
                                f"PROTECTED (listed in protected_keys): audit-trail or mandatory key "
                                f"`{state_key}` entering `{target_node}` is excluded from pruning."
                            ),
                        )
                    )
                    continue
                blocked = False
                reason_set: set[str] = set()
                for sv in sample_values.get(state_key, []):
                    b, rs = check_rare_slice_guard(
                        sv,
                        policy=guard_policy,
                        protected_ids=protected_ids,
                        key_name=state_key,
                    )
                    if b:
                        blocked = True
                        reason_set.update(rs)
                reasons = sorted(reason_set)
                ablated_score, _ = await runner.aevaluate(
                    active_nodes=all_active,
                    edge_key_masks={target_node: {state_key}},
                )
                delta = ablated_score - baseline_score
                per_key_delta[state_key] = delta

                s_readers = sorted(static_key_readers.get(state_key, set())) if static_key_readers is not None else []
                unexercised_readers = [r for r in s_readers if r not in executed_nodes]
                cov_tier = "exercised"

                if blocked and delta <= threshold:
                    verdict = "guarded"
                    rec = (
                        f"Protected by RARE_SLICE_GUARD ({', '.join(reasons)}); "
                        f"do not auto-prune `{state_key}` entering `{target_node}`."
                    )
                elif delta > threshold:
                    verdict = "context_poisoning"
                    rec = (
                        f"Slice or stub `{state_key}` before `{target_node}`: removing it improves score "
                        f"by {delta:+.3f} and trims {payload_bytes} bytes of noisy context."
                    )
                elif abs(delta) <= threshold:
                    if static_key_readers is not None and not s_readers:
                        verdict = "dead_weight"
                        cov_tier = "statically_dead"
                        dead_candidates.append(state_key)
                        rec = (
                            f"Statically dead: `{state_key}` is never read by any node or conditional edge "
                            f"in the graph definition; safe to trim ({payload_bytes} bytes)."
                        )
                    elif static_key_readers is not None and unexercised_readers:
                        verdict = "unexercised_in_replay"
                        cov_tier = "unexercised_in_replay"
                        rec = (
                            f"Unexercised in replay: `{state_key}` is statically read by {unexercised_readers} "
                            "(e.g., retry, error, or conditional route) that did not fire in this trace. "
                            "Low coverage — do NOT delete without branch-covering inputs."
                        )
                    else:
                        verdict = "dead_weight"
                        dead_candidates.append(state_key)
                        rec = (
                            f"Safe to drop/stub `{state_key}` entering `{target_node}`: score unchanged "
                            f"({delta:+.3f}) while saving {payload_bytes} bytes."
                        )
                else:
                    verdict = "essential"
                    rec = (
                        f"Keep `{state_key}` entering `{target_node}`: removing it degrades score "
                        f"by {delta:+.3f}."
                    )

                findings.append(
                    ContextSliceFinding(
                        target_node=target_node,
                        source_nodes=sorted(sources),
                        state_key=state_key,
                        baseline_score=round(baseline_score, 4),
                        ablated_score=round(ablated_score, 4),
                        score_delta_when_removed=round(delta, 4),
                        payload_chars_saved=payload_bytes,
                        verdict=verdict,  # type: ignore[arg-type]
                        coverage_tier=cov_tier,  # type: ignore[arg-type]
                        static_readers=s_readers,
                        guard_blocked=blocked,
                        guard_reason=", ".join(reasons) if blocked else None,
                        stub_used="pointer_stub" if use_pointer_stubs else "empty",
                        recommendation=rec,
                    )
                )

            # 2nd-order pairwise interaction probe on keys whose single-key LOO looked flat
            if enable_pairwise_check and len(dead_candidates) >= 2:
                for i in range(len(dead_candidates)):
                    for j in range(i + 1, len(dead_candidates)):
                        k1, k2 = dead_candidates[i], dead_candidates[j]
                        pair_score, _ = await runner.aevaluate(
                            active_nodes=all_active,
                            edge_key_masks={target_node: {k1, k2}},
                        )
                        pair_delta = pair_score - baseline_score
                        interaction = pair_delta - (per_key_delta[k1] + per_key_delta[k2])
                        if pair_delta > threshold:
                            # Found redundant/synergistic pair of poisoning keys!
                            for f in findings:
                                if f.target_node == target_node and f.state_key in {k1, k2}:
                                    f.verdict = "context_poisoning"
                                    f.interaction_score = round(interaction, 4)
                                    f.recommendation = (
                                        f"Joint context poisoning with `{'`, `'.join((k1, k2))}`: "
                                        f"removing both lifts score by {pair_delta:+.3f} "
                                        f"(interaction={interaction:+.3f}) even though single-key LOO missed it."
                                    )
    finally:
        runner.mask_style = prev_mask_style

    priority = {
        "context_poisoning": 0,
        "PROTECTED": 1,
        "guarded": 2,
        "unexercised_in_replay": 3,
        "dead_weight": 4,
        "essential": 5,
    }
    findings.sort(key=lambda f: (priority[f.verdict], -f.score_delta_when_removed))
    return findings


def compute_safe_slice_cut_candidate(
    idg_edges: list[IDGEdge],
    slice_findings: list[ContextSliceFinding],
    sources: list[str],
    sinks: list[str],
    *,
    candidate_id: str = "safe_min_cut_slice",
) -> tuple[list[tuple[str, str, str]], int, float, Any]:
    """Compute a provably safe Edmonds-Karp s-t min-cut and wrap it as a DoVer PatchCandidate.

    Never cuts RARE_SLICE_GUARD-protected or essential edges (assigned cap=inf).
    Returns (cut_edges, total_bytes_saved, residual_risk, patch_candidate_or_None).
    """
    from graphshap.idg import find_safe_slice_cut
    from graphshap.verify import PatchCandidate

    deltas: dict[tuple[str, str, str], float] = {}
    guarded: set[tuple[str, str, str]] = set()
    essential: set[tuple[str, str, str]] = set()

    for f in slice_findings:
        for src in f.source_nodes:
            triple = (src, f.target_node, f.state_key)
            deltas[triple] = abs(f.score_delta_when_removed)
            if f.guard_blocked or f.verdict == "guarded":
                guarded.add(triple)
            elif f.verdict == "essential":
                essential.add(triple)

    cut_edges, bytes_saved, residual_risk = find_safe_slice_cut(
        idg_edges,
        sources,
        sinks,
        edge_causal_deltas=deltas,
        guarded_edges=guarded,
        essential_edges=essential,
    )
    if not cut_edges:
        return [], 0, 0.0, None

    edge_masks: dict[str, list[str]] = {}
    for _src, dst, key in cut_edges:
        edge_masks.setdefault(dst, [])
        if key not in edge_masks[dst]:
            edge_masks[dst].append(key)

    candidate = PatchCandidate(
        candidate_id=candidate_id,
        kind="slice_key",
        target_keys=sorted({k for _, _, k in cut_edges}),
        edge_key_masks=edge_masks,
        rationale=(
            f"Causal-weighted Edmonds-Karp min-cut slicing {len(cut_edges)} key edge(s) "
            f"(saves {bytes_saved} bytes, residual_risk={residual_risk:.4f})."
        ),
    )
    return cut_edges, bytes_saved, residual_risk, candidate


def analyze_context_slices(
    runner: CoalitionRunner,
    idg_edges: list[IDGEdge],
    baseline_score: float,
    **kwargs: Any,
) -> list[ContextSliceFinding]:
    """Thin sync wrapper around aanalyze_context_slices()."""
    import asyncio

    return asyncio.run(aanalyze_context_slices(runner, idg_edges, baseline_score, **kwargs))
