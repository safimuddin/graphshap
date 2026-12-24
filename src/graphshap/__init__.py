"""GraphSHAP v0.4: Lazy PEP 562 exports so core IFC/governance/adapter modules never load langgraph."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphshap.adapters import DictDAGAdapter, GraphAdapter, LangGraphAdapter, resolve_adapter
    from graphshap.audit import (
        GovernanceFinding,
        GraphGovernanceSpec,
        audit_graph_governance,
        check_test_tampering,
        detect_ast_loop_bound,
        findings_to_sarif,
        infer_model_family,
        scrub_verifier_context,
    )
    from graphshap.benchmark import (
        BenchmarkSummary,
        Tier2BenchmarkReport,
        compute_classification_metrics,
        gray_code_masks,
        run_fault_localization_benchmark,
        run_kv_cache_gray_code_benchmark,
        run_tier2_benchmark,
    )
    from graphshap.cli import main
    from graphshap.governance import (
        DualCoalitionOutcome,
        GoodhartAuditReport,
        GoodhartNodeReport,
        analyze_goodhart_divergence,
        compute_dual_shapley,
    )
    from graphshap.guard import SideEffectGuard, vcr_tool
    from graphshap.hooks import HookDecision, HookTraceAdapter, serve_hook_http
    from graphshap.idg import (
        DominatorAnalysis,
        InformationDependencyGraph,
        compute_biconnected_components,
        compute_dominator_analysis,
        condense_scc_dag,
        find_safe_slice_cut,
        topological_order_nodes,
    )
    from graphshap.masking import preassign_tool_call_indices, unwrap_proxy
    from graphshap.models import (
        ConsensusFinding,
        ContextSliceFinding,
        IDGEdge,
        NodeAttribution,
        ProfileReport,
        ProfilingStats,
        RolloutOutcome,
        TopologyEdge,
        TraceEvent,
    )
    from graphshap.otel_import import (
        OTelImportResult,
        PublicTraceLoadResult,
        PublicTraceRecord,
        import_trace_file,
        import_traces,
        import_triage_bench,
        import_who_and_when,
        import_whowhen_pro,
        score_public_trace_predictions,
    )
    from graphshap.profiler import GraphProfiler
    from graphshap.sanitize import (
        RefEntry,
        SanitizedTraceDigest,
        check_rare_slice_guard,
        make_pointer_stub,
        remove_paired_tool_messages,
        sanitize_untrusted_text,
        stub_messages_in_place,
    )
    from graphshap.scorers import (
        composite_scorer,
        contains_scorer,
        exact_match_scorer,
        json_schema_scorer,
        llm_judge_scorer,
    )
    from graphshap.security import (
        DEFAULT_CODING_AGENT_POLICIES,
        HIGH_RISK_SINKS,
        DeclassifierNode,
        Integrity,
        SecurityFinding,
        SinkPolicy,
        TaintGateResult,
        TaintLabel,
        ToolCall,
        attenuate_observation,
        causal_taint_loo,
        compute_causal_taint_shapley,
        fuzzy_survive,
        infer_secret_taint,
        validate_shell_command_policy,
        validate_tool_call_policy,
    )
    from graphshap.server import create_app
    from graphshap.shapley import (
        CoalitionCache,
        benjamini_hochberg,
        compute_mask_order_telemetry,
        mask_to_nodes,
        mgs_qr_solve,
        nodes_to_mask,
        order_masks_prefix_walk,
        reverse_topo_gray_code_masks,
        shared_leading_prefix_bits,
        solve_substituted_wls,
        student_t_two_sided_p,
        welch_satterthwaite_df,
    )
    from graphshap.slicer import compute_safe_slice_cut_candidate
    from graphshap.store import RunStore, diff_reports
    from graphshap.tokens import DEFAULT_PRICING_REGIMES, PricingModel, TokenUsage, sweep_pricing_regimes
    from graphshap.trace import ClaudeCodeAdapter, ExecutionTrace, TraceStep
    from graphshap.vcr import ReplayFidelityError, ToolVCRTape, UnstubbedSideEffectError
    from graphshap.verify import (
        BranchExecutor,
        DoVerVerifier,
        InProcessBranchExecutor,
        PatchCandidate,
        VerificationResult,
        Verifier,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # adapters / trace (zero-LangGraph trace exports point straight at graphshap.trace!)
    "ClaudeCodeAdapter": ("graphshap.trace", "ClaudeCodeAdapter"),
    "ExecutionTrace": ("graphshap.trace", "ExecutionTrace"),
    "TraceStep": ("graphshap.trace", "TraceStep"),
    "DictDAGAdapter": ("graphshap.adapters", "DictDAGAdapter"),
    "GraphAdapter": ("graphshap.adapters", "GraphAdapter"),
    "LangGraphAdapter": ("graphshap.adapters", "LangGraphAdapter"),
    "resolve_adapter": ("graphshap.adapters", "resolve_adapter"),
    # audit
    "GovernanceFinding": ("graphshap.audit", "GovernanceFinding"),
    "GraphGovernanceSpec": ("graphshap.audit", "GraphGovernanceSpec"),
    "audit_graph_governance": ("graphshap.audit", "audit_graph_governance"),
    "check_test_tampering": ("graphshap.audit", "check_test_tampering"),
    "detect_ast_loop_bound": ("graphshap.audit", "detect_ast_loop_bound"),
    "findings_to_sarif": ("graphshap.audit", "findings_to_sarif"),
    "infer_model_family": ("graphshap.audit", "infer_model_family"),
    "scrub_verifier_context": ("graphshap.audit", "scrub_verifier_context"),
    # benchmark
    "BenchmarkSummary": ("graphshap.benchmark", "BenchmarkSummary"),
    "Tier2BenchmarkReport": ("graphshap.benchmark", "Tier2BenchmarkReport"),
    "compute_classification_metrics": ("graphshap.benchmark", "compute_classification_metrics"),
    "gray_code_masks": ("graphshap.benchmark", "gray_code_masks"),
    "run_fault_localization_benchmark": ("graphshap.benchmark", "run_fault_localization_benchmark"),
    "run_kv_cache_gray_code_benchmark": ("graphshap.benchmark", "run_kv_cache_gray_code_benchmark"),
    "run_tier2_benchmark": ("graphshap.benchmark", "run_tier2_benchmark"),
    # cli
    "main": ("graphshap.cli", "main"),
    # governance
    "DualCoalitionOutcome": ("graphshap.governance", "DualCoalitionOutcome"),
    "GoodhartAuditReport": ("graphshap.governance", "GoodhartAuditReport"),
    "GoodhartNodeReport": ("graphshap.governance", "GoodhartNodeReport"),
    "analyze_goodhart_divergence": ("graphshap.governance", "analyze_goodhart_divergence"),
    "compute_dual_shapley": ("graphshap.governance", "compute_dual_shapley"),
    # guard
    "SideEffectGuard": ("graphshap.guard", "SideEffectGuard"),
    "vcr_tool": ("graphshap.guard", "vcr_tool"),
    # hooks
    "HookDecision": ("graphshap.hooks", "HookDecision"),
    "HookTraceAdapter": ("graphshap.hooks", "HookTraceAdapter"),
    "serve_hook_http": ("graphshap.hooks", "serve_hook_http"),
    # idg
    "DominatorAnalysis": ("graphshap.idg", "DominatorAnalysis"),
    "InformationDependencyGraph": ("graphshap.idg", "InformationDependencyGraph"),
    "compute_biconnected_components": ("graphshap.idg", "compute_biconnected_components"),
    "compute_dominator_analysis": ("graphshap.idg", "compute_dominator_analysis"),
    "condense_scc_dag": ("graphshap.idg", "condense_scc_dag"),
    "find_safe_slice_cut": ("graphshap.idg", "find_safe_slice_cut"),
    "topological_order_nodes": ("graphshap.idg", "topological_order_nodes"),
    # masking
    "preassign_tool_call_indices": ("graphshap.masking", "preassign_tool_call_indices"),
    "unwrap_proxy": ("graphshap.masking", "unwrap_proxy"),
    # models
    "ConsensusFinding": ("graphshap.models", "ConsensusFinding"),
    "ContextSliceFinding": ("graphshap.models", "ContextSliceFinding"),
    "IDGEdge": ("graphshap.models", "IDGEdge"),
    "NodeAttribution": ("graphshap.models", "NodeAttribution"),
    "ProfileReport": ("graphshap.models", "ProfileReport"),
    "ProfilingStats": ("graphshap.models", "ProfilingStats"),
    "RolloutOutcome": ("graphshap.models", "RolloutOutcome"),
    "TopologyEdge": ("graphshap.models", "TopologyEdge"),
    "TraceEvent": ("graphshap.models", "TraceEvent"),
    # otel_import
    "OTelImportResult": ("graphshap.otel_import", "OTelImportResult"),
    "PublicTraceLoadResult": ("graphshap.otel_import", "PublicTraceLoadResult"),
    "PublicTraceRecord": ("graphshap.otel_import", "PublicTraceRecord"),
    "import_trace_file": ("graphshap.otel_import", "import_trace_file"),
    "import_traces": ("graphshap.otel_import", "import_traces"),
    "import_triage_bench": ("graphshap.otel_import", "import_triage_bench"),
    "import_who_and_when": ("graphshap.otel_import", "import_who_and_when"),
    "import_whowhen_pro": ("graphshap.otel_import", "import_whowhen_pro"),
    "score_public_trace_predictions": ("graphshap.otel_import", "score_public_trace_predictions"),
    # profiler
    "GraphProfiler": ("graphshap.profiler", "GraphProfiler"),
    # sanitize
    "RefEntry": ("graphshap.sanitize", "RefEntry"),
    "SanitizedTraceDigest": ("graphshap.sanitize", "SanitizedTraceDigest"),
    "check_rare_slice_guard": ("graphshap.sanitize", "check_rare_slice_guard"),
    "make_pointer_stub": ("graphshap.sanitize", "make_pointer_stub"),
    "remove_paired_tool_messages": ("graphshap.sanitize", "remove_paired_tool_messages"),
    "sanitize_untrusted_text": ("graphshap.sanitize", "sanitize_untrusted_text"),
    "stub_messages_in_place": ("graphshap.sanitize", "stub_messages_in_place"),
    # scorers
    "composite_scorer": ("graphshap.scorers", "composite_scorer"),
    "contains_scorer": ("graphshap.scorers", "contains_scorer"),
    "exact_match_scorer": ("graphshap.scorers", "exact_match_scorer"),
    "json_schema_scorer": ("graphshap.scorers", "json_schema_scorer"),
    "llm_judge_scorer": ("graphshap.scorers", "llm_judge_scorer"),
    # security
    "DEFAULT_CODING_AGENT_POLICIES": ("graphshap.security", "DEFAULT_CODING_AGENT_POLICIES"),
    "DeclassifierNode": ("graphshap.security", "DeclassifierNode"),
    "HIGH_RISK_SINKS": ("graphshap.security", "HIGH_RISK_SINKS"),
    "Integrity": ("graphshap.security", "Integrity"),
    "SecurityFinding": ("graphshap.security", "SecurityFinding"),
    "SinkPolicy": ("graphshap.security", "SinkPolicy"),
    "TaintGateResult": ("graphshap.security", "TaintGateResult"),
    "TaintLabel": ("graphshap.security", "TaintLabel"),
    "ToolCall": ("graphshap.security", "ToolCall"),
    "attenuate_observation": ("graphshap.security", "attenuate_observation"),
    "causal_taint_loo": ("graphshap.security", "causal_taint_loo"),
    "compute_causal_taint_shapley": ("graphshap.security", "compute_causal_taint_shapley"),
    "fuzzy_survive": ("graphshap.security", "fuzzy_survive"),
    "infer_secret_taint": ("graphshap.security", "infer_secret_taint"),
    "validate_shell_command_policy": ("graphshap.security", "validate_shell_command_policy"),
    "validate_tool_call_policy": ("graphshap.security", "validate_tool_call_policy"),
    # server
    "create_app": ("graphshap.server", "create_app"),
    # shapley
    "CoalitionCache": ("graphshap.shapley", "CoalitionCache"),
    "benjamini_hochberg": ("graphshap.shapley", "benjamini_hochberg"),
    "compute_mask_order_telemetry": ("graphshap.shapley", "compute_mask_order_telemetry"),
    "mask_to_nodes": ("graphshap.shapley", "mask_to_nodes"),
    "mgs_qr_solve": ("graphshap.shapley", "mgs_qr_solve"),
    "nodes_to_mask": ("graphshap.shapley", "nodes_to_mask"),
    "order_masks_prefix_walk": ("graphshap.shapley", "order_masks_prefix_walk"),
    "reverse_topo_gray_code_masks": ("graphshap.shapley", "reverse_topo_gray_code_masks"),
    "shared_leading_prefix_bits": ("graphshap.shapley", "shared_leading_prefix_bits"),
    "solve_substituted_wls": ("graphshap.shapley", "solve_substituted_wls"),
    "student_t_two_sided_p": ("graphshap.shapley", "student_t_two_sided_p"),
    "welch_satterthwaite_df": ("graphshap.shapley", "welch_satterthwaite_df"),
    # slicer
    "compute_safe_slice_cut_candidate": ("graphshap.slicer", "compute_safe_slice_cut_candidate"),
    # store
    "RunStore": ("graphshap.store", "RunStore"),
    "diff_reports": ("graphshap.store", "diff_reports"),
    # tokens
    "DEFAULT_PRICING_REGIMES": ("graphshap.tokens", "DEFAULT_PRICING_REGIMES"),
    "PricingModel": ("graphshap.tokens", "PricingModel"),
    "TokenUsage": ("graphshap.tokens", "TokenUsage"),
    "sweep_pricing_regimes": ("graphshap.tokens", "sweep_pricing_regimes"),
    # vcr
    "ReplayFidelityError": ("graphshap.vcr", "ReplayFidelityError"),
    "ToolVCRTape": ("graphshap.vcr", "ToolVCRTape"),
    "UnstubbedSideEffectError": ("graphshap.vcr", "UnstubbedSideEffectError"),
    # verify
    "BranchExecutor": ("graphshap.verify", "BranchExecutor"),
    "DoVerVerifier": ("graphshap.verify", "DoVerVerifier"),
    "InProcessBranchExecutor": ("graphshap.verify", "InProcessBranchExecutor"),
    "PatchCandidate": ("graphshap.verify", "PatchCandidate"),
    "VerificationResult": ("graphshap.verify", "VerificationResult"),
    "Verifier": ("graphshap.verify", "Verifier"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'graphshap' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
