"""CLI entry point for GraphSHAP (demo, profile, import-otel, benchmark, check, export, ui, list, diff)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from graphshap.models import ProfileReport
from graphshap.otel_import import import_trace_file
from graphshap.store import DEFAULT_DB_PATH, RunStore, diff_reports
from graphshap.vcr import ToolVCRTape


def _import_object(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"Expected 'module.path:attribute', got '{spec}'.")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def _print_report(report: ProfileReport) -> None:
    label = "SIMULATED DEMO" if report.is_simulated else "LIVE RUN"
    print(f"\n=== GraphSHAP Report: {report.graph_name} [{label}] (run_id={report.run_id}) ===")
    print(
        f"Baseline Score: {report.baseline_score:.4f} | Empty Baseline: {report.empty_coalition_score:.4f} | "
        f"Queries: n={report.query_count} (pruning_safe={report.pruning_safe}) | "
        f"Method: {report.stats.method.upper()} ({report.stats.total_graph_runs} runs, "
        f"{report.stats.node_cache_hits} cache hits, eff_gap={report.stats.global_efficiency_gap:+.6f})"
    )
    for w in report.coverage_warnings:
        print(f"WARNING: {w}")
    if report.stats.escalation_triggered:
        print(f"Escalation Gate: TRIGGERED ({'; '.join(report.stats.escalation_reasons)})")
    if report.origin_nodes or report.commitment_nodes:
        print(f"Fault Locus: origins={report.origin_nodes} -> commitment={report.commitment_nodes}")
    print("\nNode Attributions:")
    print(f"  {'Node':<24} {'Shapley':>9} {'LOO':>9} {'DivPhi':>8} {'Tokens':>8} {'Class':<11}")
    print("  " + "-" * 74)
    for a in report.attributions:
        print(
            f"  {a.node_name:<24} {a.shapley_value:>+9.4f} {a.leave_one_out_delta:>+9.4f} "
            f"{a.divergence_shapley:>+8.3f} {a.avg_tokens:>8.1f} {a.classification:<11}"
        )

    recs = report.pruning_recommendations()
    if recs:
        print("\nTop Recommendations:")
        for r in recs:
            print(f"  - {r}")


def cmd_demo(args: argparse.Namespace) -> int:
    from graphshap.demo import (
        build_demo_graph_v1,
        build_demo_graph_v2_pruned,
        demo_dataset,
        demo_scorer,
    )
    from graphshap.profiler import GraphProfiler

    store = RunStore(args.db)
    dataset = demo_dataset()

    report_v1 = GraphProfiler(
        app=build_demo_graph_v1(),
        scorer=demo_scorer,
        graph_name="startup_diligence_v1_bloated",
        is_simulated=True,
        mode=args.mode,
        max_replays=args.max_replays,
    ).run(dataset)
    store.save(report_v1)
    _print_report(report_v1)

    if args.with_pruned:
        report_v2 = GraphProfiler(
            app=build_demo_graph_v2_pruned(),
            scorer=demo_scorer,
            graph_name="startup_diligence_v2_pruned",
            is_simulated=True,
            mode=args.mode,
            max_replays=args.max_replays,
        ).run(dataset)
        store.save(report_v2)
        _print_report(report_v2)
        d = diff_reports(report_v1, report_v2)
        print(
            f"\n=== Pruning Impact ({d['before_run_id']} -> {d['after_run_id']}) ===\n"
            f"Score: {d['score_before']:.4f} -> {d['score_after']:.4f} ({d['score_delta']:+.4f}) | "
            f"Tokens: {d['tokens_before']} -> {d['tokens_after']} ({d['token_delta_pct']:+.1f}%)"
        )

    print(f"\nSaved to {args.db}. Launch the local UI with:\n  graphshap ui --db {args.db}")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    from graphshap.profiler import GraphProfiler

    app = _import_object(args.graph)
    if callable(app) and not hasattr(app, "invoke") and not hasattr(app, "compile"):
        app = app()
    scorer = _import_object(args.scorer)
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if not isinstance(dataset, list):
        raise ValueError("Dataset JSON file must contain a list of input state objects.")

    profiler = GraphProfiler(
        app=app,
        scorer=scorer,
        graph_name=args.name or args.graph.split(":")[-1],
        mode=args.mode,
        max_replays=args.max_replays,
        trials=args.trials,
        concurrency=args.concurrency,
        threshold=args.threshold,
        seed=args.seed,
        use_memo=args.memo,
        guard_policy=args.guard_policy,
        use_pointer_stubs_in_slicer=args.pointer_stubs,
        run_context_slicer=not args.no_slicer,
        run_consensus_check=not args.no_consensus,
        protected_nodes=set(args.protect_node) if args.protect_node else None,
        protected_keys=set(args.protect_key) if args.protect_key else None,
    )
    report = profiler.run(dataset)
    RunStore(args.db).save(report)
    _print_report(report)
    return 0


def cmd_import_otel(args: argparse.Namespace) -> int:
    tape = ToolVCRTape(args.vcr_db) if args.vcr_db else None
    result = import_trace_file(args.path, tape=tape)
    print(f"\n=== Imported {result.source_format.upper()} Trace ===")
    print(
        f"Spans: {len(result.spans)} | Trace Events: {len(result.trace_events)} | "
        f"IDG Edges: {len(result.idg_edges)} | VCR Tool Entries: {result.tool_tape_entries}"
    )
    u = result.total_usage
    print(
        f"Tokens: input={u.input_tokens}, output={u.output_tokens}, "
        f"cache_read={u.cache_read_tokens}, cache_creation={u.cache_creation_tokens}, "
        f"reasoning={u.reasoning_tokens}"
    )
    if result.input_includes_cache_anomaly:
        print("WARNING: cache_read + cache_creation > input_tokens (provider likely excludes cache from input_tokens).")
    for w in result.missing_payload_warnings[:5]:
        print(f"WARNING: {w}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from graphshap.benchmark import run_fault_localization_benchmark, run_tier2_benchmark

    if args.tier2:
        t2 = run_tier2_benchmark()
        print("\n=== GraphSHAP Tier 2 Benchmark (OR-Gate, AND-Gate, Cycle, Rare-Safety) ===")
        for mode, stats in t2.summary_by_mode.items():
            print(
                f"  mode={mode:<12} accuracy={stats['accuracy']*100:>5.1f}%  "
                f"harmful_F1={stats['avg_harmful_f1']:.3f}  "
                f"top1_culprit={stats['avg_top1_culprit_recall']:.3f}  "
                f"cls_acc={stats['avg_class_accuracy']:.3f}  "
                f"avg_runs={stats['avg_runs_per_scenario']:>5.1f}  "
                f"max_eff_gap={stats['max_abs_efficiency_gap']:.6f}"
            )
        print()
        print(f"  {'Family':<24} {'Mode':<12} {'OK':<6} {'Runs':>6} {'Notes'}")
        print("  " + "-" * 80)
        for r in t2.results:
            print(
                f"  {r.family:<24} {r.mode:<12} {'PASS' if r.identified_correctly else 'FAIL':<6} "
                f"{r.total_graph_runs:>6} {r.notes}"
            )
        return 0

    summary = run_fault_localization_benchmark(max_replays=args.max_replays)
    print("\n=== GraphSHAP Tier 1 Wiring Sanity Benchmark ===")
    print(
        f"Scenarios: {summary.total_scenarios} | "
        f"GraphSHAP Top-1: {summary.shapley_top1_accuracy * 100:.1f}% (MRR {summary.shapley_mrr:.3f}) | "
        f"LOO Top-1: {summary.loo_top1_accuracy * 100:.1f}% (MRR {summary.loo_mrr:.3f})\n"
    )
    print(f"  {'Scenario':<28} {'Ground Truth':<16} {'Shapley #1':<16} {'Method':<18}")
    print("  " + "-" * 78)
    for c in summary.cases:
        print(
            f"  {c.scenario:<28} {c.ground_truth_fault:<16} "
            f"{c.shapley_predicted:<16} {c.method:<18}"
        )
    return 0


def _p95_latency_ms(report: ProfileReport) -> float:
    non_masked = [ev.duration_ms for ev in report.baseline_trace if not ev.masked]
    if not non_masked:
        return 0.0
    by_ex: dict[int, float] = {}
    for ev in report.baseline_trace:
        if not ev.masked:
            by_ex[ev.example_index] = by_ex.get(ev.example_index, 0.0) + ev.duration_ms
    vals = sorted(by_ex.values())
    idx = min(len(vals) - 1, max(0, int(round(0.95 * (len(vals) - 1)))))
    return round(vals[idx], 2)


def _cost_per_1k_runs(report: ProfileReport) -> float:
    # Prefer cache-adjusted pricing_summary (OpenAI GPT-5 regime fallback, else first regime, else raw cost)
    if report.pricing_summary:
        for pref in ("openai_gpt5_1.0x_0.10x", "anthropic_cache_1.25x_0.10x"):
            if pref in report.pricing_summary:
                return round(float(report.pricing_summary[pref]["cached_usd"]) * 1000.0, 4)
        first = next(iter(report.pricing_summary.values()))
        return round(float(first["cached_usd"]) * 1000.0, 4)
    non_masked = [ev for ev in report.baseline_trace if not ev.masked]
    n_ex = max(1, len({ev.example_index for ev in non_masked}))
    return round((sum(ev.cost_usd for ev in non_masked) / n_ex) * 1000.0, 4)


def _render_pr_comment(
    report: ProfileReport,
    baseline: ProfileReport | None,
    *,
    dover_status: str,
    dover_reason: str,
    budget_breach: bool,
    max_cost_per_1k: float | None,
) -> str:
    badge_map = {
        "VERIFIED_PASS": "![DoVer: VERIFIED_PASS](https://img.shields.io/badge/DoVer-VERIFIED__PASS-2da44e)",
        "VERIFIED_FAIL": "![DoVer: VERIFIED_FAIL](https://img.shields.io/badge/DoVer-VERIFIED__FAIL-cf222e)",
        "INCONCLUSIVE": "![DoVer: INCONCLUSIVE](https://img.shields.io/badge/DoVer-INCONCLUSIVE-d29922)",
        "INVALID": "![DoVer: INVALID](https://img.shields.io/badge/DoVer-INVALID-6e7781)",
    }
    badge = badge_map.get(dover_status, f"**{dover_status}**")
    cost_now = _cost_per_1k_runs(report)
    p95_now = _p95_latency_ms(report)
    lines = [
        "<!-- graphshap-pr-report -->",
        f"### GraphSHAP PR Report — `{report.graph_name}`",
        "",
        f"{badge} `{dover_status}` — {dover_reason}",
        f"- **Query Coverage:** `n={report.query_count}` (min `{report.min_pruning_queries}`, `pruning_safe={report.pruning_safe}`)",
        "",
    ]
    if report.coverage_warnings:
        for w in report.coverage_warnings:
            lines.append(f"> **Coverage Warning:** {w}")
        lines.append("")

    if baseline is not None:
        cost_base = _cost_per_1k_runs(baseline)
        p95_base = _p95_latency_ms(baseline)
        score_delta = report.baseline_score - baseline.baseline_score
        cost_delta = cost_now - cost_base
        p95_delta = p95_now - p95_base
        lines.extend(
            [
                "| Metric | Baseline (`main`) | PR Head | Delta |",
                "| :--- | ---: | ---: | ---: |",
                f"| Baseline Score | `{baseline.baseline_score:.4f}` | `{report.baseline_score:.4f}` | `{score_delta:+.4f}` |",
                f"| Cache-Adjusted $/1k runs | `${cost_base:.4f}` | `${cost_now:.4f}` | `${cost_delta:+.4f}` |",
                f"| p95 Latency (ms) | `{p95_base:.1f}` | `{p95_now:.1f}` | `{p95_delta:+.1f}` |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Metric | PR Head |",
                "| :--- | ---: |",
                f"| Baseline Score | `{report.baseline_score:.4f}` |",
                f"| Cache-Adjusted $/1k runs | `${cost_now:.4f}` |",
                f"| p95 Latency (ms) | `{p95_now:.1f}` |",
                "",
            ]
        )

    if max_cost_per_1k is not None:
        flag = "BREACHED" if budget_breach else "OK"
        lines.append(f"- **Cost Budget:** `${cost_now:.4f}` / 1k runs vs limit `${max_cost_per_1k:.4f}` ({flag})")
        lines.append("")

    # Top-K blamed nodes
    blamed = sorted(report.attributions, key=lambda a: a.shapley_value)[:5]
    if blamed:
        lines.extend(
            [
                "#### Top-K Blamed Nodes",
                "| Node | Shapley | 95% CI | LOO | Class |",
                "| :--- | ---: | :---: | ---: | :--- |",
            ]
        )
        for a in blamed:
            lines.append(
                f"| `{a.node_name}` | `{a.shapley_value:+.4f}` | `[{a.ci_low:+.3f}, {a.ci_high:+.3f}]` | "
                f"`{a.leave_one_out_delta:+.4f}` | `{a.classification}` |"
            )
        lines.append("")

    # GitHub native suggestion block for top actionable slice/prune patch
    actionable_slices = [s for s in report.context_slices if s.verdict in {"context_poisoning", "dead_weight"} and not s.guard_blocked]
    harmful_nodes = [a for a in report.attributions if a.classification == "harmful"]
    if actionable_slices:
        sl = actionable_slices[0]
        lines.extend(
            [
                f"#### Suggested Context-Slice Patch (`{sl.target_node}.{sl.state_key}`, saves {sl.payload_chars_saved} bytes)",
                "```suggestion",
                f"# GraphSHAP verified candidate: drop or $ref-stub '{sl.state_key}' before '{sl.target_node}'",
                f"edge_key_masks={{'{sl.target_node}': ['{sl.state_key}']}}",
                "```",
            ]
        )
    elif harmful_nodes:
        hn = harmful_nodes[0]
        lines.extend(
            [
                f"#### Suggested Node-Prune Patch (`{hn.node_name}`, phi={hn.shapley_value:+.4f})",
                "```suggestion",
                f"# GraphSHAP candidate prune patch for harmful node '{hn.node_name}'",
                f"prune_nodes=['{hn.node_name}']",
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def _resolve_run(store: RunStore, run_id: str) -> ProfileReport | None:
    if run_id == "latest":
        runs = store.list_runs(limit=1)
        return store.get(runs[0]["run_id"]) if runs else None
    return store.get(run_id)


def cmd_check(args: argparse.Namespace) -> int:
    store = RunStore(args.db)
    report = _resolve_run(store, args.run_id)
    if report is None:
        print(f"Error: run '{args.run_id}' not found in {args.db}.", file=sys.stderr)
        return 1

    baseline: ProfileReport | None = None
    missing_baseline = False
    if args.baseline:
        bp = Path(args.baseline)
        if bp.exists():
            bstore = RunStore(bp)
            if args.baseline_run_id:
                baseline = bstore.get(args.baseline_run_id)
            else:
                candidates = bstore.list_runs(limit=50)
                match = next((c for c in candidates if c["graph_name"] == report.graph_name), None)
                pick = match or (candidates[0] if candidates else None)
                baseline = bstore.get(pick["run_id"]) if pick else None
        if baseline is None:
            missing_baseline = True

    cost_now = _cost_per_1k_runs(report)
    budget_breach = (args.max_cost_per_1k is not None) and (cost_now > args.max_cost_per_1k)
    harmful = [a.node_name for a in report.attributions if a.classification == "harmful"]

    dover_status = "INCONCLUSIVE"
    dover_reason = "No DoVer verification artifact or baseline run provided (non-blocking warning)."
    if args.dover_json and Path(args.dover_json).exists():
        dv = json.loads(Path(args.dover_json).read_text(encoding="utf-8"))
        dover_status = str(dv.get("status", "inconclusive")).upper()
        dover_reason = str(dv.get("substatus") or dv.get("error") or "Loaded from DoVer JSON.")
    elif missing_baseline:
        dover_status = "INCONCLUSIVE"
        dover_reason = f"Baseline DB/run '{args.baseline}' missing (yellow warning; exit 0)."
    elif baseline is not None:
        if report.baseline_score < baseline.baseline_score - args.regression_tol:
            dover_status = "VERIFIED_FAIL"
            dover_reason = (
                f"Score regressed {baseline.baseline_score:.4f} -> {report.baseline_score:.4f} "
                f"(tol={args.regression_tol:.4f})."
            )
        elif report.baseline_score < args.min_score or len(harmful) > args.max_harmful:
            dover_status = "VERIFIED_FAIL"
            dover_reason = (
                f"score={report.baseline_score:.4f} (min={args.min_score:.4f}), "
                f"harmful={len(harmful)} (max={args.max_harmful})."
            )
        else:
            dover_status = "VERIFIED_PASS"
            dover_reason = f"No regression vs baseline ({baseline.run_id})."
    elif not args.pr_comment:
        # Preserve legacy non-PR CLI behavior when neither --baseline nor --pr-comment is passed
        failures: list[str] = []
        if report.baseline_score < args.min_score:
            failures.append(f"baseline_score {report.baseline_score:.4f} < min_score {args.min_score:.4f}")
        if len(harmful) > args.max_harmful:
            failures.append(
                f"found {len(harmful)} harmful node(s) ({', '.join(harmful)}) > max_harmful {args.max_harmful}"
            )
        if budget_breach:
            failures.append(f"cost ${cost_now:.4f}/1k > max_cost_per_1k ${args.max_cost_per_1k:.4f}")
        if failures:
            print("CI CHECK FAILED:")
            for f in failures:
                print(f"  - {f}")
            return 1
        print(
            f"CI CHECK PASSED: run={report.run_id}, score={report.baseline_score:.4f}, "
            f"harmful_nodes={len(harmful)}, cost=${cost_now:.4f}/1k"
        )
        return 0

    if args.pr_comment:
        md = _render_pr_comment(
            report,
            baseline,
            dover_status=dover_status,
            dover_reason=dover_reason,
            budget_breach=budget_breach,
            max_cost_per_1k=args.max_cost_per_1k,
        )
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        print(md)

    # Exit policy: exit 0 on INCONCLUSIVE or missing baseline; exit 1 ONLY on VERIFIED_FAIL or budget breach
    if dover_status == "VERIFIED_FAIL" or budget_breach:
        return 1
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    report = RunStore(args.db).get(args.run_id)
    if report is None:
        print(f"Error: run '{args.run_id}' not found in {args.db}.", file=sys.stderr)
        return 1
    md = report.to_markdown()
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Exported Markdown report to {args.out}")
    else:
        print(md)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    runs = RunStore(args.db).list_runs(limit=args.limit)
    if not runs:
        print(f"No runs found in {args.db}. Run `graphshap demo` first.")
        return 0
    print(f"{'Run ID':<18} {'Graph Name':<32} {'Score':>8} {'Method':<20} {'Created At'}")
    print("-" * 102)
    for r in runs:
        print(
            f"{r['run_id']:<18} {r['graph_name']:<32} {r['baseline_score']:>8.4f} "
            f"{r['method']:<20} {r['created_at']}"
        )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    store = RunStore(args.db)
    before = store.get(args.before_id)
    after = store.get(args.after_id)
    if before is None or after is None:
        print("Error: one or both run IDs were not found.", file=sys.stderr)
        return 1
    print(json.dumps(diff_reports(before, after), indent=2))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from graphshap.server import create_app
    except ImportError as exc:
        raise RuntimeError(
            "UI dependencies are not installed. Install with: pip install 'graphshap[ui]'"
        ) from exc

    app = create_app(db_path=args.db)
    print(f"GraphSHAP UI running at http://{args.host}:{args.port} (db={args.db})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from graphshap.audit import GraphGovernanceSpec, audit_graph_governance, check_test_tampering
    from graphshap.idg import InformationDependencyGraph
    from graphshap.security import DEFAULT_CODING_AGENT_POLICIES, Integrity, TaintLabel
    from graphshap.trace import ExecutionTrace

    raw = json.loads(Path(args.path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "steps" in raw:
        trace = ExecutionTrace.model_validate(raw)
        idg = trace.to_idg()
        gov_spec = GraphGovernanceSpec()
        entry = str(raw.get("entry") or (idg.nodes[0] if idg.nodes else ""))
    elif isinstance(raw, dict) and "nodes" in raw:
        raw_taint: dict[str, object] = {}
        for k, v in (raw.get("node_taint") or {}).items():
            if isinstance(v, dict):
                raw_taint[str(k)] = TaintLabel(
                    integrity=Integrity(int(v.get("integrity", Integrity.TRUSTED))),
                    allowed_readers=(frozenset(v["allowed_readers"]) if v.get("allowed_readers") is not None else None),
                    sources=frozenset(v.get("sources") or []),
                )
        edge_list = [(str(e[0]), str(e[1])) for e in raw.get("edges", []) if len(e) >= 2]
        ek_map: dict[tuple[str, str], list[str]] = {}
        for ek_str, ks in (raw.get("edge_keys") or {}).items():
            if "->" in str(ek_str):
                s, t = str(ek_str).split("->", 1)
                ek_map[(s.strip(), t.strip())] = [str(x) for x in ks]
        idg = InformationDependencyGraph(
            nodes=[str(n) for n in raw.get("nodes", [])],
            edges=edge_list,
            edge_keys=ek_map,
            node_roles={str(k): v for k, v in (raw.get("node_roles") or {}).items()},
            node_taint=raw_taint,
            node_paths={str(k): [str(p) for p in v] for k, v in (raw.get("node_paths") or {}).items()},
            node_models={str(k): str(v) for k, v in (raw.get("node_models") or {}).items()},
            has_abort_tool={str(k): bool(v) for k, v in (raw.get("has_abort_tool") or {}).items()},
            has_iteration_cap={str(k): bool(v) for k, v in (raw.get("has_iteration_cap") or {}).items()},
        )
        gov_spec = GraphGovernanceSpec.model_validate(raw.get("governance") or {})
        entry = str(raw.get("entry") or (idg.nodes[0] if idg.nodes else ""))
    else:
        raise ValueError("Expected ExecutionTrace JSON ('steps') or graph JSON ('nodes').")

    policies = DEFAULT_CODING_AGENT_POLICIES if args.policy == "coding-agent" else []
    sec_findings = idg.check_dominator_gates(entry, policies=policies) if entry else []
    gov_findings = audit_graph_governance(idg, gov_spec)
    tamper_violations: list[str] = []
    if args.before_test and args.after_test:
        tamper_violations = check_test_tampering(
            Path(args.before_test).read_text(encoding="utf-8"),
            Path(args.after_test).read_text(encoding="utf-8"),
        )

    if args.format == "sarif":
        from graphshap.audit import findings_to_sarif

        rendered = json.dumps(
            findings_to_sarif(
                sec_findings,
                gov_findings,
                tamper_violations,
                artifact_uri=str(args.path),
            ),
            indent=2,
        )
    else:
        payload = {
            "security_findings": [f.model_dump() for f in sec_findings],  # type: ignore[union-attr]
            "governance_findings": [f.model_dump() for f in gov_findings],
            "test_tampering_violations": tamper_violations,
        }
        rendered = json.dumps(payload, indent=2)

    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

    fail_severities = {"CRITICAL"} if args.fail_on == "critical" else {"CRITICAL", "HIGH"}
    has_fail = (
        bool(tamper_violations)
        or any(getattr(f, "severity", "") in fail_severities for f in sec_findings)
        or any(f.severity in fail_severities for f in gov_findings)
    )
    return 1 if has_fail else 0


def cmd_goodhart(args: argparse.Namespace) -> int:
    from graphshap.governance import (
        DualCoalitionOutcome,
        analyze_goodhart_divergence,
        compute_dual_shapley,
    )

    raw = json.loads(Path(args.path).read_text(encoding="utf-8"))
    nodes = [str(n) for n in raw["nodes"]]
    outcomes = [
        DualCoalitionOutcome(
            coalition=frozenset(str(x) for x in o["coalition"]),
            proxy_score=float(o["proxy_score"]),
            anchor_score=float(o["anchor_score"]),
        )
        for o in raw["outcomes"]
    ]
    phi_p, phi_a = compute_dual_shapley(outcomes, nodes)
    report = analyze_goodhart_divergence(
        phi_p, phi_a, tau=args.tau, tau_flat=args.tau_flat, alpha=args.alpha
    )
    print(report.model_dump_json(indent=2))
    return 1 if report.hack_nodes else 0


def cmd_hook_handler(args: argparse.Namespace) -> int:
    from graphshap.hooks import HookTraceAdapter, serve_hook_http

    adapter = HookTraceAdapter(
        trace_out=args.trace_out,
        enforce=args.enforce,
        max_retries=args.max_retries,
    )
    if args.http:
        srv = serve_hook_http(adapter, host=args.host, port=args.port)
        print(f"GraphSHAP hook receiver listening on http://{args.host}:{args.port} (enforce={args.enforce})")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.server_close()
        return 0
    return adapter.handle_stdin()


def cmd_import_claude(args: argparse.Namespace) -> int:
    from graphshap.trace import ClaudeCodeAdapter

    trace = ClaudeCodeAdapter.from_jsonl(args.path, workflow_js_path=args.workflow)
    out_json = trace.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(out_json, encoding="utf-8")
        print(
            f"Imported Claude Code trace ({len(trace.steps)} steps, "
            f"{len(trace.compact_boundaries)} compaction barrier(s), "
            f"{len(trace.subagent_links)} subagent link(s)) -> {args.out}"
        )
    else:
        print(out_json)
    return 0


def build_docker_sandbox_cmd(
    graphshap_args: list[str],
    *,
    image: str = "graphshap-sandbox",
    workdir: str | Path | None = None,
) -> list[str]:
    """Build the hardened docker run command for network-isolated GraphSHAP execution."""
    wd = str(Path(workdir).resolve()) if workdir is not None else str(Path.cwd().resolve())
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "-v",
        f"{wd}:/work",
        "-w",
        "/work",
        image,
        "graphshap",
        *graphshap_args,
    ]


def cmd_sandbox(args: argparse.Namespace) -> int:
    import shlex
    import shutil
    import subprocess

    gs_args = list(args.graphshap_args)
    if gs_args and gs_args[0] == "--":
        gs_args = gs_args[1:]
    if not gs_args:
        gs_args = ["demo", "--with-pruned"]

    docker_cmd = build_docker_sandbox_cmd(gs_args, image=args.image, workdir=args.workdir)
    if args.print_cmd:
        print(" ".join(shlex.quote(p) for p in docker_cmd))
        return 0

    if shutil.which("docker") is None:
        print("Error: 'docker' CLI not found. Install Docker or re-run with --print-cmd.", file=sys.stderr)
        return 1

    if args.build:
        build_cmd = ["docker", "build", "-f", args.dockerfile, "-t", args.image, "."]
        rc = subprocess.call(build_cmd)
        if rc != 0:
            return rc

    return subprocess.call(docker_cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graphshap",
        description="GraphSHAP — Causal profiler, replay verification, and governance engine for agent graphs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the built-in simulated LangGraph showcase.")
    p_demo.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_demo.add_argument("--mode", choices=["adaptive", "exact", "block_exact", "kernelshap", "monte_carlo", "loo"], default="adaptive")
    p_demo.add_argument("--max-replays", type=int, default=64)
    p_demo.add_argument("--with-pruned", action="store_true", help="Also run & diff the pruned v2 graph.")
    p_demo.set_defaults(func=cmd_demo)

    p_prof = sub.add_parser("profile", help="Profile a user LangGraph from module:attr.")
    p_prof.add_argument("graph", help="Import path 'module:compiled_graph_or_factory'.")
    p_prof.add_argument("--scorer", required=True, help="Import path 'module:scorer_fn'.")
    p_prof.add_argument("--dataset", required=True, help="Path to JSON list of input states.")
    p_prof.add_argument("--name", help="Display name for the profiled graph.")
    p_prof.add_argument("--mode", choices=["adaptive", "exact", "block_exact", "kernelshap", "monte_carlo", "loo"], default="adaptive")
    p_prof.add_argument("--max-replays", type=int, default=32)
    p_prof.add_argument("--trials", type=int, default=1)
    p_prof.add_argument("--concurrency", type=int, default=4)
    p_prof.add_argument("--threshold", type=float, default=0.03)
    p_prof.add_argument("--seed", type=int, default=42)
    p_prof.add_argument("--memo", action="store_true", help="Enable node memoization (deterministic graphs only).")
    p_prof.add_argument("--guard-policy", choices=["strict", "balanced", "off"], default="balanced")
    p_prof.add_argument("--pointer-stubs", action="store_true", help="Use type-preserving $ref pointer stubs in slicer.")
    p_prof.add_argument("--no-slicer", action="store_true")
    p_prof.add_argument("--no-consensus", action="store_true")
    p_prof.add_argument("--protect-node", action="append", default=[], help="Node name to mark PROTECTED and never prune (repeatable).")
    p_prof.add_argument("--protect-key", action="append", default=[], help="State key to mark PROTECTED and never prune (repeatable).")
    p_prof.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_prof.set_defaults(func=cmd_profile)

    p_otel = sub.add_parser("import-otel", help="Import OTLP/JSON, JSONL, Langfuse, or LangSmith traces.")
    p_otel.add_argument("path")
    p_otel.add_argument("--vcr-db", help="Optional SQLite path to populate ToolVCRTape from tool spans.")
    p_otel.set_defaults(func=cmd_import_otel)

    p_bench = sub.add_parser("benchmark", help="Run Tier 1 or Tier 2 benchmark suite.")
    p_bench.add_argument("--tier2", action="store_true", help="Run 4-archetype OR/AND/Cycle/Rare-Safety comparison.")
    p_bench.add_argument("--max-replays", type=int, default=64)
    p_bench.set_defaults(func=cmd_benchmark)

    p_check = sub.add_parser("check", help="CI gate & sticky PR comment generator.")
    p_check.add_argument("run_id", help="Run ID to inspect, or 'latest'.")
    p_check.add_argument("--baseline", help="Optional baseline SQLite DB from main branch.")
    p_check.add_argument("--baseline-run-id", help="Optional specific run_id inside --baseline DB.")
    p_check.add_argument("--dover-json", help="Optional DoVer VerificationResult JSON path.")
    p_check.add_argument("--regression-tol", type=float, default=0.02)
    p_check.add_argument("--max-cost-per-1k", type=float, default=None)
    p_check.add_argument("--pr-comment", action="store_true", help="Emit sticky Markdown PR comment with <!-- graphshap-pr-report -->.")
    p_check.add_argument("--out", help="Optional output file path for PR comment Markdown.")
    p_check.add_argument("--min-score", type=float, default=0.0)
    p_check.add_argument("--max-harmful", type=int, default=0)
    p_check.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_check.set_defaults(func=cmd_check)

    p_exp = sub.add_parser("export", help="Export a saved run as a Markdown PR report.")
    p_exp.add_argument("run_id")
    p_exp.add_argument("--out", help="Optional output .md path.")
    p_exp.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_exp.set_defaults(func=cmd_export)

    p_list = sub.add_parser("list", help="List saved profiling runs.")
    p_list.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_list.add_argument("--limit", type=int, default=20)
    p_list.set_defaults(func=cmd_list)

    p_diff = sub.add_parser("diff", help="Diff two saved profiling runs (JSON).")
    p_diff.add_argument("before_id")
    p_diff.add_argument("after_id")
    p_diff.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_diff.set_defaults(func=cmd_diff)

    p_ui = sub.add_parser("ui", help="Launch the local GraphSHAP workbench UI.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8421)
    p_ui.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_ui.set_defaults(func=cmd_ui)

    p_audit = sub.add_parser("audit", help="Run IFC dominator-gate, governance & AST test-tampering audit.")
    p_audit.add_argument("path", help="ExecutionTrace or graph JSON file.")
    p_audit.add_argument("--policy", choices=["coding-agent", "none"], default="coding-agent")
    p_audit.add_argument("--fail-on", choices=["critical", "high"], default="critical")
    p_audit.add_argument("--format", choices=["json", "sarif"], default="json", help="Output format (JSON or SARIF 2.1.0).")
    p_audit.add_argument("--out", help="Optional output file path.")
    p_audit.add_argument("--before-test", help="Optional baseline test file for AST tampering check.")
    p_audit.add_argument("--after-test", help="Optional modified test file for AST tampering check.")
    p_audit.set_defaults(func=cmd_audit)

    p_good = sub.add_parser("goodhart", help="Compute Dual-Metric Shapley & Goodhart divergence.")
    p_good.add_argument("path", help="JSON with 'nodes' and 'outcomes' (coalition, proxy_score, anchor_score).")
    p_good.add_argument("--tau", type=float, default=0.05)
    p_good.add_argument("--tau-flat", type=float, default=0.02)
    p_good.add_argument("--alpha", type=float, default=1.0)
    p_good.set_defaults(func=cmd_goodhart)

    p_hook = sub.add_parser("hook-handler", help="Claude Code hook receiver (stdin or local HTTP).")
    p_hook.add_argument("--enforce", action="store_true", help="Enforce PreToolUse policies with exit code 2.")
    p_hook.add_argument("--max-retries", type=int, default=3)
    p_hook.add_argument("--trace-out", default=str(Path(".graphshap") / "live_trace.jsonl"))
    p_hook.add_argument("--http", action="store_true", help="Run HTTP POST server instead of reading stdin.")
    p_hook.add_argument("--host", default="127.0.0.1")
    p_hook.add_argument("--port", type=int, default=8765)
    p_hook.set_defaults(func=cmd_hook_handler)

    p_cc = sub.add_parser("import-claude", help="Convert Claude Code JSONL (+ optional workflow .js) to ExecutionTrace.")
    p_cc.add_argument("path", help="Path to Claude Code session .jsonl file.")
    p_cc.add_argument("--workflow", help="Optional path to .claude/workflows/*.js file.")
    p_cc.add_argument("--out", help="Optional output JSON path.")
    p_cc.set_defaults(func=cmd_import_claude)

    p_sb = sub.add_parser("sandbox", help="Run any graphshap command inside a network-isolated Docker container.")
    p_sb.add_argument("--image", default="graphshap-sandbox", help="Docker image tag.")
    p_sb.add_argument("--dockerfile", default="Dockerfile.sandbox", help="Dockerfile path when using --build.")
    p_sb.add_argument("--workdir", default=None, help="Host directory to mount at /work (defaults to cwd).")
    p_sb.add_argument("--build", action="store_true", help="Build the sandbox image before running.")
    p_sb.add_argument("--print-cmd", action="store_true", help="Print the docker run command and exit without running.")
    p_sb.add_argument("graphshap_args", nargs=argparse.REMAINDER, help="Arguments forwarded to graphshap inside the container.")
    p_sb.set_defaults(func=cmd_sandbox)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
