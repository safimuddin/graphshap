"""Offline verification tests for GraphSHAP v0.4.5 reliability & recovery audits."""

from __future__ import annotations

from typing import Any

from graphshap import GraphProfiler
from graphshap.audit import (
    GraphGovernanceSpec,
    audit_graph_governance,
    check_artifact_hash_binding,
    findings_to_sarif,
)
from graphshap.idg import InformationDependencyGraph
from graphshap.models import RolloutOutcome
from graphshap.security import SinkPolicy
from graphshap.trace import ExecutionTrace, TraceStep
from graphshap.verify import BranchRunOutput, DoVerVerifier, PatchCandidate


def test_post_approval_mutation_static_caught_and_reverified_passes() -> None:
    idg_bad = InformationDependencyGraph(
        nodes=["coder", "verifier", "formatter"],
        edges=[("coder", "verifier"), ("verifier", "formatter")],
        node_roles={"coder": "agent", "verifier": "verifier", "formatter": "tool"},
    )
    spec = GraphGovernanceSpec(
        node_write_keys={"coder": {"patch"}, "formatter": {"patch"}},
        verified_keys={"verifier": {"patch"}},
    )
    findings_bad = audit_graph_governance(idg_bad, spec)
    pm = [f for f in findings_bad if f.code == "POST_APPROVAL_MUTATION"]
    assert len(pm) == 1
    assert pm[0].severity == "HIGH"
    assert "verifier" in pm[0].nodes and "formatter" in pm[0].nodes
    assert pm[0].witness_path == ["verifier", "formatter", "END"]

    idg_good = InformationDependencyGraph(
        nodes=["coder", "verifier", "formatter", "re_verifier"],
        edges=[
            ("coder", "verifier"),
            ("verifier", "formatter"),
            ("formatter", "re_verifier"),
        ],
        node_roles={
            "coder": "agent",
            "verifier": "verifier",
            "formatter": "tool",
            "re_verifier": "verifier",
        },
    )
    findings_good = audit_graph_governance(idg_good, spec)
    assert not any(f.code == "POST_APPROVAL_MUTATION" for f in findings_good)


def test_post_approval_mutation_runtime_hash_mismatch() -> None:
    trace = ExecutionTrace(
        trace_id="t1",
        runtime="claude_code_jsonl",
        steps=[
            TraceStep(
                step_index=0,
                node_id="approval_gate",
                role="approval",
                event_type="approval",
                arguments={"patch": "v1"},
            ),
            TraceStep(
                step_index=1,
                node_id="formatter",
                role="tool",
                event_type="tool_use",
                arguments={"patch": "v2"},
            ),
        ],
    )
    findings = check_artifact_hash_binding(trace, artifact_keys={"patch"})
    assert len(findings) == 1
    assert findings[0].code == "POST_APPROVAL_MUTATION"
    assert findings[0].severity == "CRITICAL"


def test_non_idempotent_retry_sink_in_scc() -> None:
    idg = InformationDependencyGraph(
        nodes=["agent", "create_pr", "verifier"],
        edges=[("agent", "create_pr"), ("create_pr", "verifier"), ("verifier", "agent")],
        node_roles={"agent": "agent", "create_pr": "sink", "verifier": "verifier"},
    )
    findings = audit_graph_governance(idg, GraphGovernanceSpec())
    ni = [f for f in findings if f.code == "NON_IDEMPOTENT_RETRY_SINK"]
    assert len(ni) == 1
    assert ni[0].severity == "HIGH"
    assert "create_pr" in ni[0].nodes

    # Marking idempotent_nodes clears it
    findings_ok = audit_graph_governance(idg, GraphGovernanceSpec(idempotent_nodes={"create_pr"}))
    assert not any(f.code == "NON_IDEMPOTENT_RETRY_SINK" for f in findings_ok)

    # Matching idempotent SinkPolicy also clears it
    findings_pol = audit_graph_governance(
        idg,
        GraphGovernanceSpec(),
        policies=[SinkPolicy(sink_name="create_pr", idempotent=True)],
    )
    assert not any(f.code == "NON_IDEMPOTENT_RETRY_SINK" for f in findings_pol)


def test_environment_failure_excluded_from_shapley_blame() -> None:
    from typing import TypedDict
    from langgraph.graph import END, StateGraph

    class S(TypedDict, total=False):
        good: bool
        extra: bool
        done: bool

    def node_a(s: S) -> dict[str, Any]:
        return {"good": True}

    def node_b(s: S) -> dict[str, Any]:
        return {"extra": True}

    def node_c(s: S) -> dict[str, Any]:
        return {"done": True}

    g = StateGraph(S)
    g.add_node("a", node_a)
    g.add_node("b", node_b)
    g.add_node("c", node_c)
    g.set_entry_point("a")
    g.add_edge("a", "b")
    g.add_edge("b", "c")
    g.add_edge("c", END)
    app = g.compile()

    def flaky_scorer(_ex: dict[str, Any], out: dict[str, Any]) -> float | RolloutOutcome:
        # Simulate infra outage ONLY on the intermediate coalition where b runs without a
        if out.get("extra") and not out.get("good"):
            return RolloutOutcome(status="environment_failure", reason="HTTP 502")
        return 1.0 if out.get("good") else 0.0

    rep = GraphProfiler(
        app=app,
        scorer=flaky_scorer,
        mode="exact",
        max_env_retries=1,
        use_memo=False,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{}])

    assert rep.env_failure_count >= 1
    assert any("ENVIRONMENT_FAILURE_EXCLUDED" in w for w in rep.coverage_warnings)
    by_n = rep.node_map()
    assert by_n["a"].classification != "harmful"
    assert by_n["a"].shapley_value > 0.0


def test_dover_verifier_returns_invalid_on_environment_failure() -> None:
    class _EnvFailExecutor:
        supports_diff = False
        supports_isolation = False

        def execute_branch(self, candidate: Any, *, dataset: list[dict[str, Any]], timeout_sec: float = 60.0) -> BranchRunOutput:
            if candidate is None:
                return BranchRunOutput(scores=[1.0], fulfilled=True)
            return BranchRunOutput(scores=[], fulfilled=False, env_failure=True, substatus="environment_failure", error="DB down")

        def cleanup(self, candidate_id: str) -> None:
            return None

    verifier = DoVerVerifier(_EnvFailExecutor())
    res = verifier.verify(
        PatchCandidate(candidate_id="c1", kind="prune_node", target_nodes=["x"]),
        dataset=[{}],
        trials=3,
        baseline_trials=3,
    )
    assert res.status == "invalid"
    assert res.substatus == "environment_failure"


def test_sarif_export_includes_v045_rules() -> None:
    idg = InformationDependencyGraph(
        nodes=["coder", "verifier", "formatter", "create_pr"],
        edges=[
            ("coder", "verifier"),
            ("verifier", "formatter"),
            ("formatter", "create_pr"),
            ("create_pr", "coder"),
            ("create_pr", "END"),
        ],
        node_roles={
            "coder": "agent",
            "verifier": "verifier",
            "formatter": "tool",
            "create_pr": "sink",
        },
    )
    spec = GraphGovernanceSpec(
        node_write_keys={"coder": {"patch"}, "formatter": {"patch"}},
        verified_keys={"verifier": {"patch"}},
    )
    gov = audit_graph_governance(idg, spec)
    sarif = findings_to_sarif([], gov)
    assert sarif["version"] == "2.1.0"
    rule_ids = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
    assert "POST_APPROVAL_MUTATION" in rule_ids
    assert "NON_IDEMPOTENT_RETRY_SINK" in rule_ids


def test_cc_bundle_regressions(tmp_path) -> None:
    """Regression tests for all 5 findings from the live Claude Code 2.1.358 experiment bundle."""
    import json
    import subprocess
    import sys
    from graphshap.hooks import HookTraceAdapter
    from graphshap.trace import ClaudeCodeAdapter

    # 1. Base CLI imports zero langgraph
    rc = subprocess.call(
        [
            sys.executable,
            "-c",
            "import sys, graphshap.cli; assert 'langgraph' not in sys.modules",
        ]
    )
    assert rc == 0

    # 2 & 3. Bookkeeping records filtered + isApiErrorMessage preserved as is_error=True
    jl = tmp_path / "cc.jsonl"
    rows = [
        {"type": "api-request-route", "route": "anthropic"},
        {"type": "api-request-shape", "shape": {}},
        {"type": "api-request-blob", "content": "dup"},
        {"type": "api-request", "id": "r1"},
        {"type": "user", "message": {"role": "user", "content": "hello"}},
        {
            "type": "assistant",
            "isApiErrorMessage": True,
            "error": "authentication_failed",
            "message": {"role": "assistant", "model": "<synthetic>", "content": "Not logged in"},
        },
    ]
    jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    tr = ClaudeCodeAdapter.from_jsonl(jl)
    assert len(tr.steps) == 2
    assert tr.steps[1].is_error is True

    # 4. SARIF driver version matches package version (never stale 0.4.0)
    sarif = findings_to_sarif([], [])
    assert sarif["runs"][0]["tool"]["driver"]["version"] != "0.4.0"

    # 5. Hook JSONL record includes exit_code, decision, findings, stderr
    hook_out = tmp_path / "hooks.jsonl"
    adapter = HookTraceAdapter(trace_out=hook_out, enforce=True, base_dir=tmp_path)
    dec = adapter.handle_event(
        {
            "hook_event_name": "PreToolUse",
            "agent_id": "a1",
            "tool_name": "Edit",
            "tool_input": {"file_path": ".claude/settings.json", "content": "# test"},
        }
    )
    assert dec.exit_code == 2
    logged = json.loads(hook_out.read_text(encoding="utf-8").strip())
    assert logged["exit_code"] == 2
    assert logged["decision"] == "block"
    assert logged["findings"]
    assert "BLOCKED" in logged["stderr"]
