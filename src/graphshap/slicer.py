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

    priority = {"context_poisoning": 0, "guarded": 1, "dead_weight": 2, "essential": 3}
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
