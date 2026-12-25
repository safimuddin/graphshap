"""High-level GraphProfiler API with a single unified async core and thin sync wrapper."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from collections.abc import Callable
from typing import Any

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from graphshap.adapters import GraphAdapter, resolve_adapter
from graphshap.calibration import aanalyze_consensus_calibration
from graphshap.idg import build_information_dependency_graph
from graphshap.masking import MaskStyle
from graphshap.models import ProfileReport, ProfilingStats
from graphshap.sanitize import GuardPolicy
from graphshap.shapley import (
    AttributionMode,
    CoalitionRunner,
    ScorerFn,
    acompute_attributions,
)
from graphshap.slicer import aanalyze_context_slices
from graphshap.tokens import PricingModel, TokenUsage, sweep_pricing_regimes


class GraphProfiler:
    """Counterfactual causal profiler for LangGraph and generic GraphAdapter workflows."""

    def __init__(
        self,
        app: StateGraph | CompiledStateGraph | GraphAdapter,
        scorer: ScorerFn,
        *,
        graph_name: str = "langgraph_workflow",
        is_simulated: bool = False,
        profile_nodes: list[str] | None = None,
        baseline_stubs: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
        mask_style: MaskStyle = "empty",
        mode: AttributionMode = "adaptive",
        max_replays: int = 32,
        trials: int = 1,
        null_trials: int = 1,
        sequential_trials: bool = False,
        max_sequential_trials: int = 6,
        fdr_q: float = 0.05,
        concurrency: int = 4,
        convergence_tol: float = 0.0,
        threshold: float = 0.03,
        use_memo: bool = False,  # Strict default: never cache stochastic LLM outputs across coalitions
        recursion_limit: int = 40,
        guard_policy: GuardPolicy = "balanced",
        use_pointer_stubs_in_slicer: bool = False,
        score_bounds: tuple[float, float] | None = (0.0, 1.0),
        pricing_model: PricingModel | None = None,
        cost_per_1k_input_tokens: float = 0.0005,
        cost_per_1k_output_tokens: float = 0.0015,
        run_context_slicer: bool = True,
        run_consensus_check: bool = True,
        static_key_readers: dict[str, set[str]] | None = None,
        protected_nodes: set[str] | None = None,
        protected_keys: set[str] | None = None,
        additivity_warn_threshold: float = 0.15,
        min_pruning_queries: int = 10,
        max_env_retries: int = 1,
        env_exception_types: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError, OSError),
        vcr_tape: Any = None,
        seed: int = 42,
    ) -> None:
        self.app = app
        self.scorer = scorer
        self.graph_name = graph_name
        self.is_simulated = is_simulated
        self.profile_nodes = profile_nodes
        self.baseline_stubs = baseline_stubs or {}
        self.mask_style = mask_style
        self.mode = mode
        self.max_replays = max(4, max_replays)
        self.trials = max(1, trials)
        self.null_trials = max(1, null_trials)
        self.sequential_trials = sequential_trials
        self.max_sequential_trials = max(self.trials, max_sequential_trials)
        self.fdr_q = fdr_q
        self.concurrency = max(1, concurrency)
        self.convergence_tol = max(0.0, convergence_tol)
        self.threshold = threshold
        self.use_memo = use_memo
        self.recursion_limit = recursion_limit
        self.guard_policy = guard_policy
        self.use_pointer_stubs_in_slicer = use_pointer_stubs_in_slicer
        self.score_bounds = score_bounds
        self.pricing_model = pricing_model
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self.run_context_slicer = run_context_slicer
        self.run_consensus_check = run_consensus_check
        self.static_key_readers = static_key_readers
        self.protected_nodes = set(protected_nodes) if protected_nodes else None
        self.protected_keys = set(protected_keys) if protected_keys else None
        self.additivity_warn_threshold = additivity_warn_threshold
        self.min_pruning_queries = max(1, min_pruning_queries)
        self.max_env_retries = max(0, max_env_retries)
        self.env_exception_types = env_exception_types
        self.vcr_tape = vcr_tape
        self.seed = seed

    def run(self, dataset: list[dict[str, Any]]) -> ProfileReport:
        """Thin sync wrapper around arun() (safe even when called inside an active event loop)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(dataset))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.arun(dataset)).result()

    async def arun(self, dataset: list[dict[str, Any]]) -> ProfileReport:
        """Single unified async execution core for baseline trace, IDG, attribution, slicing, and CAGE-Cal."""
        if not dataset:
            raise ValueError("dataset must contain at least one input state dictionary.")

        t0 = time.perf_counter()
        adapter = resolve_adapter(self.app)
        nodes, static_edges = adapter.extract_topology()
        target_nodes = (
            [n for n in self.profile_nodes if n in nodes]
            if self.profile_nodes is not None
            else list(nodes)
        )

        # Build empirical pool from dataset for optional empirical_swap interventions
        empirical_pool: dict[str, list[Any]] = {}
        for ex in dataset:
            for k, v in ex.items():
                empirical_pool.setdefault(k, []).append(v)

        runner = CoalitionRunner(
            adapter=adapter,
            dataset=dataset,
            scorer=self.scorer,
            profiled_nodes=target_nodes,
            baseline_stubs=self.baseline_stubs,
            empirical_pool=empirical_pool,
            mask_style=self.mask_style,
            trials=self.trials,
            concurrency=self.concurrency,
            use_memo=self.use_memo,
            recursion_limit=self.recursion_limit,
            pricing_model=self.pricing_model,
            cost_per_1k_input_tokens=self.cost_per_1k_input_tokens,
            cost_per_1k_output_tokens=self.cost_per_1k_output_tokens,
            max_env_retries=self.max_env_retries,
            env_exception_types=self.env_exception_types,
            vcr_tape=self.vcr_tape,
        )

        # 1. Baseline trace across all dataset examples (grouped by example_index in IDG)
        baseline_score, baseline_trace = await runner.aevaluate(
            frozenset(target_nodes),
            record_trace=True,
        )
        runner.coalition_scores[frozenset(target_nodes)] = baseline_score

        # 2. Build Information Dependency Graph (exact per-key bytes, zero cross-example ghost edges)
        idg_edges = build_information_dependency_graph(baseline_trace)

        # 3. Unified Attribution Engine (adaptive LOO->KernelSHAP gate, exact, kernelshap, mc, or loo)
        outcome = await acompute_attributions(
            runner=runner,
            baseline_trace=baseline_trace,
            mode=self.mode,
            max_replays=self.max_replays,
            threshold=self.threshold,
            convergence_tol=self.convergence_tol,
            static_edges=static_edges,
            idg_edges=idg_edges,
            null_trials=self.null_trials,
            sequential_trials=self.sequential_trials,
            max_sequential_trials=self.max_sequential_trials,
            score_bounds=self.score_bounds,
            fdr_q=self.fdr_q,
            min_pruning_queries=self.min_pruning_queries,
            protected_nodes=self.protected_nodes,
            additivity_warn_threshold=self.additivity_warn_threshold,
            seed=self.seed,
        )
        attribution_graph_runs = runner.total_graph_runs

        # 4. Boundary-safe back-to-front Context Slicer with RARE_SLICE_GUARD & 2-key interactions
        context_slices = (
            await aanalyze_context_slices(
                runner=runner,
                idg_edges=idg_edges,
                baseline_score=outcome.baseline_score,
                threshold=max(0.01, self.threshold * 0.75),
                guard_policy=self.guard_policy,
                baseline_trace=baseline_trace,
                use_pointer_stubs=self.use_pointer_stubs_in_slicer,
                static_key_readers=self.static_key_readers,
                protected_keys=self.protected_keys,
            )
            if self.run_context_slicer
            else []
        )

        # 5. Transitive-reduction CAGE-Cal Multi-Branch Consensus Check
        consensus_findings = (
            await aanalyze_consensus_calibration(
                runner=runner,
                idg_edges=idg_edges,
                baseline_score=outcome.baseline_score,
                threshold=self.threshold,
            )
            if self.run_consensus_check
            else []
        )

        # 6. 3-Regime KV-cache pricing sweep on baseline trace token usage
        usages = [
            TokenUsage(
                input_tokens=ev.input_tokens,
                output_tokens=ev.output_tokens,
                cache_read_tokens=ev.cache_read_tokens,
                cache_creation_tokens=ev.cache_creation_tokens,
                reasoning_tokens=ev.reasoning_tokens,
            )
            for ev in baseline_trace
            if not ev.masked
        ]
        pricing_summary = sweep_pricing_regimes(usages) if usages else {}

        wall_ms = (time.perf_counter() - t0) * 1000.0
        stats = ProfilingStats(
            dataset_size=len(dataset),
            trials_per_coalition=self.trials,
            method=outcome.method,  # type: ignore[arg-type]
            permutations_evaluated=outcome.permutations_evaluated,
            total_graph_runs=runner.total_graph_runs,
            attribution_graph_runs=attribution_graph_runs,
            node_cache_hits=runner.total_cache_hits,
            node_executions=runner.total_live_executions,
            divergence_count=runner.total_divergences,
            estimated_tokens_saved=runner.total_tokens_saved,
            total_cost_usd=round(runner.total_cost_usd, 6),
            wall_time_ms=round(wall_ms, 2),
            escalation_triggered=outcome.escalation_triggered,
            escalation_reasons=outcome.escalation_reasons,
            global_efficiency_gap=outcome.global_efficiency_gap,
            sigma_null=outcome.sigma_null,
            solver_status=outcome.solver_status,
            coalition_cache_hits=outcome.coalition_cache_hits,
            avg_hamming_step=outcome.avg_hamming_step,
            avg_shared_prefix_nodes=outcome.avg_shared_prefix_nodes,
            block_count=outcome.block_count,
            articulation_points=outcome.articulation_points,
            block_escalated=outcome.block_escalated,
            env_failure_count=runner.env_failure_count,
            excluded_coalitions=runner.excluded_coalitions,
            run_status=("environment_failure" if (runner.env_failure_count > 0 and baseline_score == 0.0 and not baseline_trace) else "success"),
        )

        # JSON-array key encoding avoids comma collisions when node names contain commas
        serialized_coalitions = {
            json.dumps(sorted(k), separators=(",", ":")): round(v, 4)
            for k, v in runner.coalition_scores.items()
        }

        run_status = "environment_failure" if (runner.env_failure_count > 0 and not baseline_trace) else "success"
        cov_warns = list(outcome.coverage_warnings)
        if run_status == "environment_failure":
            cov_warns.append(
                f"ENVIRONMENT_FAILURE: baseline run failed {runner.env_failure_count} time(s) due to infra errors; attribution aborted."
            )

        return ProfileReport(
            graph_name=self.graph_name,
            is_simulated=self.is_simulated,
            baseline_score=round(outcome.baseline_score, 4),
            empty_coalition_score=round(outcome.empty_score, 4),
            nodes=nodes,
            static_edges=static_edges,
            idg_edges=idg_edges,
            attributions=outcome.attributions,
            context_slices=context_slices,
            consensus_findings=consensus_findings,
            baseline_trace=baseline_trace,
            coalition_scores=serialized_coalitions,
            origin_nodes=outcome.origin_nodes,
            commitment_nodes=outcome.commitment_nodes,
            cycle_sccs=outcome.cycle_sccs,
            pricing_summary=pricing_summary,
            query_count=len(dataset),
            min_pruning_queries=self.min_pruning_queries,
            pruning_safe=(len(dataset) >= self.min_pruning_queries and run_status == "success"),
            coverage_warnings=cov_warns,
            reconciliation_gap=outcome.reconciliation_gap,
            reconciliation_ratio=outcome.reconciliation_ratio,
            non_additive_warning=outcome.non_additive_warning,
            additivity_warn_threshold=self.additivity_warn_threshold,
            env_failure_count=runner.env_failure_count,
            excluded_coalitions=runner.excluded_coalitions,
            run_status=run_status,  # type: ignore[arg-type]
            stats=stats,
        )
