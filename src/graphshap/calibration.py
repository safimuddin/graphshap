"""CAGE-Cal multi-branch calibration using transitive-reduction maximal antichain peer filtering."""

from __future__ import annotations

import asyncio

from graphshap.idg import transitive_reduction_parents
from graphshap.models import ConsensusFinding, IDGEdge
from graphshap.shapley import CoalitionRunner


async def aanalyze_consensus_calibration(
    runner: CoalitionRunner,
    idg_edges: list[IDGEdge],
    baseline_score: float,
    threshold: float = 0.03,
) -> list[ConsensusFinding]:
    """Compare joint multi-branch execution against isolated single-branch counterfactuals.

    Properly filters upstream nodes to the maximal antichain (excluding serial ancestors).
    """
    profiled_set = set(runner.profiled_nodes)
    all_active = frozenset(runner.profiled_nodes)
    findings: list[ConsensusFinding] = []

    for target in sorted(runner.profiled_nodes):
        peers = [
            p
            for p in transitive_reduction_parents(target, runner.profiled_nodes, idg_edges)
            if p in profiled_set
        ]
        if len(peers) < 2:
            continue

        branch_scores: dict[str, float] = {}
        peer_set = set(peers)
        for branch in peers:
            coalition = all_active - (peer_set - {branch})
            score, _ = await runner.aevaluate(coalition)
            branch_scores[branch] = score

        best_branch = max(branch_scores, key=lambda b: branch_scores[b])
        best_score = branch_scores[best_branch]
        mean_score = sum(branch_scores.values()) / len(branch_scores)
        synergy = baseline_score - best_score
        risk = synergy < -threshold

        if risk:
            summary = (
                f"Interference / false-consensus risk at `{target}`: joint execution "
                f"({baseline_score:.3f}) underperforms isolated `{best_branch}` ({best_score:.3f}) "
                f"by {abs(synergy):.3f}. Prune or isolate noisy sibling branches."
            )
        elif synergy > threshold:
            summary = (
                f"Positive multi-branch synthesis at `{target}`: joint score ({baseline_score:.3f}) "
                f"beats best single branch `{best_branch}` ({best_score:.3f}) by {synergy:+.3f}."
            )
        else:
            summary = (
                f"Flat multi-branch gain at `{target}`: joint score ({baseline_score:.3f}) roughly "
                f"matches `{best_branch}` alone ({best_score:.3f}); consider simplifying fan-out."
            )

        findings.append(
            ConsensusFinding(
                convergent_node=target,
                upstream_branches=peers,
                joint_score=round(baseline_score, 4),
                best_isolated_branch=best_branch,
                best_isolated_score=round(best_score, 4),
                mean_isolated_score=round(mean_score, 4),
                synergy_score=round(synergy, 4),
                echo_or_interference_risk=risk,
                summary=summary,
            )
        )

    return findings


def analyze_consensus_calibration(
    runner: CoalitionRunner,
    idg_edges: list[IDGEdge],
    baseline_score: float,
    threshold: float = 0.03,
) -> list[ConsensusFinding]:
    """Thin sync wrapper around aanalyze_consensus_calibration()."""
    return asyncio.run(
        aanalyze_consensus_calibration(runner, idg_edges, baseline_score, threshold=threshold)
    )
