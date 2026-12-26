"""Pydantic data models for GraphSHAP traces, dual-channel attributions, slices, and reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


RolloutStatus = Literal["success", "task_failure", "environment_failure", "blocked", "budget_limited"]


@dataclass(frozen=True, slots=True)
class RolloutOutcome:
    """Result of a single counterfactual rollout preserving convergence/divergence and infra status."""

    raw_score: float = 0.0
    diverged: bool = False
    error_type: str | None = None
    latency_ms: float = 0.0
    total_tokens: int = 0
    status: RolloutStatus = "success"
    reason: str | None = None
    score: float | None = None

    def quality_value(self) -> float:
        """Unconditionally bounded quality channel: score * 1_{converged}."""
        if self.diverged:
            return 0.0
        return float(self.score if self.score is not None else self.raw_score)

    def divergence_value(self) -> float:
        """Divergence channel: 1.0 iff cycle/recursion limit diverged, else 0.0."""
        return 1.0 if self.diverged else 0.0

    def scalarized(self, *, lam: float = 0.5) -> float:
        """Linear combination phi^qual - lam * phi^div (holds post-hoc by Shapley linearity)."""
        return self.quality_value() - lam * self.divergence_value()


class TopologyEdge(BaseModel):
    """Static control-flow edge extracted from a compiled LangGraph or DAG adapter."""

    source: str
    target: str
    conditional: bool = False


class TraceEvent(BaseModel):
    """Single node execution event captured during a graph run."""

    step_index: int
    example_index: int = 0
    node_name: str
    keys_read: list[str] = Field(default_factory=list)
    keys_written: list[str] = Field(default_factory=list)
    key_bytes: dict[str, int] = Field(default_factory=dict)
    key_samples: dict[str, str] = Field(default_factory=dict)
    output_preview: str = ""
    output_terms: list[str] = Field(default_factory=list)
    payload_bytes: int = 0
    payload_tokens: int = 0
    token_source: str = "heuristic_utf8"
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: float = 0.0
    masked: bool = False
    cache_hit: bool = False
    diverged: bool = False
    routed_goto: str | None = None


class IDGEdge(BaseModel):
    """Information Dependency Graph edge linking a writer node to a downstream reader node."""

    source: str
    target: str
    shared_keys: list[str] = Field(default_factory=list)
    key_bytes: dict[str, int] = Field(default_factory=dict)
    payload_chars: int = 0
    lexical_overlap: float = 0.0
    is_active_dataflow: bool = True


class NodeAttribution(BaseModel):
    """Dual-channel Shapley attribution, uncertainty, and cost efficiency metrics for one node."""

    node_name: str
    shapley_value: float
    quality_shapley: float = 0.0
    divergence_shapley: float = 0.0
    divergence_rate: float = 0.0
    std_error: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    p_value: float | None = None
    fdr_q_value: float | None = None
    leave_one_out_delta: float = 0.0
    avg_latency_ms: float = 0.0
    avg_tokens: float = 0.0
    avg_cache_read_tokens: float = 0.0
    avg_cache_creation_tokens: float = 0.0
    avg_reasoning_tokens: float = 0.0
    avg_cost_usd: float = 0.0
    efficiency_per_1k_tokens: float = 0.0
    classification: Literal[
        "essential",
        "prunable",
        "prunable_on_sample",
        "unexercised",
        "uncertain",
        "harmful",
        "structural_bottleneck",
        "required_sink",
        "PROTECTED",
    ]
    protected_reason: str | None = None
    structural_role: Literal["bottleneck", "branch", "leaf"] = "branch"
    dominator_depth: int = 0
    is_structural_bottleneck: bool = False
    connectivity_drop_flag: bool = False
    execution_count: int = 0
    execution_rate: float = 0.0
    keys_read: list[str] = Field(default_factory=list)
    keys_written: list[str] = Field(default_factory=list)
    recommendation: str = ""


class ContextSliceFinding(BaseModel):
    """Delta-debugging / pointer-stub finding for a state key or subset entering a target node."""

    target_node: str
    source_nodes: list[str] = Field(default_factory=list)
    state_key: str
    baseline_score: float
    ablated_score: float
    score_delta_when_removed: float
    payload_chars_saved: int = 0
    verdict: Literal[
        "essential",
        "dead_weight",
        "unexercised_in_replay",
        "context_poisoning",
        "guarded",
        "PROTECTED",
    ]
    protected_reason: str | None = None
    coverage_tier: Literal["statically_dead", "unexercised_in_replay", "exercised"] = "exercised"
    static_readers: list[str] = Field(default_factory=list)
    guard_blocked: bool = False
    guard_reason: str | None = None
    stub_used: str | None = None
    interaction_score: float | None = None
    recommendation: str


class ConsensusFinding(BaseModel):
    """CAGE-Cal style comparison of joint multi-branch execution vs isolated sibling branches."""

    convergent_node: str
    upstream_branches: list[str]
    joint_score: float
    best_isolated_branch: str
    best_isolated_score: float
    mean_isolated_score: float
    synergy_score: float
    echo_or_interference_risk: bool
    summary: str


class ProfilingStats(BaseModel):
    """Execution, variance, escalation, and budget statistics for a profiling run."""

    dataset_size: int
    trials_per_coalition: int = 1
    method: Literal[
        "exact", "exact_short_circuit", "block_exact", "monte_carlo", "loo", "adaptive_kernelshap", "kernelshap"
    ]
    permutations_evaluated: int
    total_graph_runs: int
    attribution_graph_runs: int = 0
    node_cache_hits: int
    node_executions: int
    divergence_count: int = 0
    estimated_tokens_saved: int
    total_cost_usd: float = 0.0
    wall_time_ms: float
    escalation_triggered: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    global_efficiency_gap: float = 0.0
    sigma_null: float = 0.0
    solver_status: str = "exact"
    coalition_cache_hits: int = 0
    avg_hamming_step: float = 0.0
    avg_shared_prefix_nodes: float = 0.0
    block_count: int = 0
    articulation_points: list[str] = Field(default_factory=list)
    block_escalated: bool = False
    env_failure_count: int = 0
    excluded_coalitions: int = 0
    run_status: RolloutStatus = "success"


class ProfileReport(BaseModel):
    """Complete causal profiling report persisted to SQLite and rendered by CLI/UI."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    graph_name: str = "langgraph_workflow"
    is_simulated: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline_score: float
    empty_coalition_score: float
    nodes: list[str]
    static_edges: list[TopologyEdge]
    idg_edges: list[IDGEdge]
    attributions: list[NodeAttribution]
    context_slices: list[ContextSliceFinding] = Field(default_factory=list)
    consensus_findings: list[ConsensusFinding] = Field(default_factory=list)
    baseline_trace: list[TraceEvent] = Field(default_factory=list)
    coalition_scores: dict[str, float] = Field(default_factory=dict)
    origin_nodes: list[str] = Field(default_factory=list)
    commitment_nodes: list[str] = Field(default_factory=list)
    cycle_sccs: list[list[str]] = Field(default_factory=list)
    pricing_summary: dict[str, dict[str, float]] = Field(default_factory=dict)
    query_count: int = 1
    min_pruning_queries: int = 10
    pruning_safe: bool = False
    coverage_warnings: list[str] = Field(default_factory=list)
    reconciliation_gap: float = 0.0
    reconciliation_ratio: float = 0.0
    non_additive_warning: bool = False
    additivity_warn_threshold: float = 0.15
    env_failure_count: int = 0
    excluded_coalitions: int = 0
    run_status: RolloutStatus = "success"
    stats: ProfilingStats
    metadata: dict[str, Any] = Field(default_factory=dict)

    def node_map(self) -> dict[str, NodeAttribution]:
        return {attr.node_name: attr for attr in self.attributions}

    def pruning_recommendations(self) -> list[str]:
        recs: list[str] = []
        for attr in sorted(self.attributions, key=lambda a: a.shapley_value):
            if attr.classification in {
                "harmful",
                "prunable",
                "prunable_on_sample",
                "unexercised",
                "uncertain",
                "structural_bottleneck",
                "required_sink",
                "PROTECTED",
            } and attr.recommendation:
                recs.append(f"[{attr.classification.upper()}] {attr.node_name}: {attr.recommendation}")
        for sl in self.context_slices:
            if sl.verdict in {"context_poisoning", "dead_weight", "unexercised_in_replay", "guarded", "PROTECTED"}:
                recs.append(f"[{sl.verdict.upper()}] {sl.target_node}.{sl.state_key}: {sl.recommendation}")
        return recs

    def to_markdown(self) -> str:
        """Render a concise Markdown summary suitable for GitHub PR comments or docs."""
        mode_tag = "Simulated Demo" if self.is_simulated else "Live Run"
        lines = [
            f"## GraphSHAP Report: `{self.graph_name}` ({mode_tag})",
            "",
            f"- **Run ID:** `{self.run_id}`",
            f"- **Baseline Score:** `{self.baseline_score:.4f}` (empty baseline `{self.empty_coalition_score:.4f}`)",
            f"- **Query Coverage:** `n={self.query_count}` (min `{self.min_pruning_queries}`, `pruning_safe={self.pruning_safe}`)",
            f"- **Method:** `{self.stats.method}` ({self.stats.total_graph_runs} runs, "
            f"{self.stats.node_cache_hits} cache hits, ~{self.stats.estimated_tokens_saved} tokens saved, "
            f"efficiency gap `{self.stats.global_efficiency_gap:+.6f}`)",
        ]
        if self.non_additive_warning:
            lines.append(
                f"- **Non-Additive Interaction Warning:** `reconciliation_gap={self.reconciliation_gap:.4f}` "
                f"(`ratio={self.reconciliation_ratio:.2%}` > `{self.additivity_warn_threshold:.2%}`). "
                "Strong node interactions are present; treat individual rankings cautiously."
            )
        for w in self.coverage_warnings:
            lines.append(f"- **Coverage Warning:** {w}")
        if self.stats.escalation_triggered:
            lines.append(f"- **Escalation Gate:** Triggered ({'; '.join(self.stats.escalation_reasons)})")
        if self.origin_nodes or self.commitment_nodes:
            lines.append(
                f"- **Fault Locus:** origins `{self.origin_nodes}` -> commitment `{self.commitment_nodes}`"
            )
        if self.stats.divergence_count:
            lines.append(f"- **Cycle Divergences:** `{self.stats.divergence_count}` rollout(s)")

        lines.extend(
            [
                "",
                "| Node | Shapley | 95% CI | LOO | Avg Tokens | Class |",
                "| :--- | ---: | :---: | ---: | ---: | :--- |",
            ]
        )
        for a in self.attributions:
            ci = f"[{a.ci_low:+.3f}, {a.ci_high:+.3f}]"
            role_tag = " [structural bottleneck]" if a.is_structural_bottleneck else ""
            if a.connectivity_drop_flag:
                role_tag += " [connectivity drop]"
            lines.append(
                f"| `{a.node_name}`{role_tag} | `{a.shapley_value:+.4f}` | `{ci}` | "
                f"`{a.leave_one_out_delta:+.4f}` | {a.avg_tokens:.1f} | {a.classification} |"
            )

        recs = self.pruning_recommendations()
        if recs:
            lines.extend(["", "### Actionable Findings"])
            for rec in recs:
                lines.append(f"- {rec}")
        return "\n".join(lines) + "\n"
