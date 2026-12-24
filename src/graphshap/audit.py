"""Static & causal IDG governance auditing, AST test-tampering checks & verifier context scrubbing."""

from __future__ import annotations

import ast
import fnmatch
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from graphshap.idg import InformationDependencyGraph

FORBIDDEN_VERIFIER_KEYS = frozenset(
    {
        "reasoning",
        "cot",
        "chain_of_thought",
        "self_eval",
        "confidence",
        "prior_verdict",
        "rejected_attempts",
        "rejected_patches",
    }
)

_MODEL_FAMILY_RE = re.compile(r"^(claude-(?:sonnet|opus|haiku)|claude|gpt-?\d+(?:\.\d+)?|gpt|gemini|llama|qwen|mistral|deepseek)", re.IGNORECASE)


def infer_model_family(model_name: str | None) -> str:
    """Normalize a provider model ID into a family key for echo-chamber detection."""
    if not model_name:
        return ""
    low = model_name.strip().lower().split("/")[-1]
    # Normalize claude-sonnet-4-5 -> claude-sonnet, gpt-5.1 -> gpt-5
    if low.startswith("claude-sonnet"):
        return "claude-sonnet"
    if low.startswith("claude-opus"):
        return "claude-opus"
    if low.startswith("claude-haiku"):
        return "claude-haiku"
    if low.startswith("gpt-5"):
        return "gpt-5"
    if low.startswith("gpt-4"):
        return "gpt-4"
    m = _MODEL_FAMILY_RE.match(low)
    return m.group(1) if m else low.split("-")[0]


class GovernanceFinding(BaseModel):
    """Structured governance audit finding for multi-agent coding graphs."""

    code: Literal[
        "WRITABLE_ANCHOR",
        "UNANCHORED_CYCLE",
        "UNBOUNDED_CYCLE",
        "UNANCHORED_VERIFIER",
        "CONTEXT_CONTAMINATION",
        "SAME_MODEL_HOMOGENEITY",
        "MISSING_ABORT_HATCH",
        "TEST_TAMPERING",
    ]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    node_id: str
    message: str
    evidence: list[str] = Field(default_factory=list)


class GraphGovernanceSpec(BaseModel):
    """Metadata describing mutable write scopes, anchor read inputs, models, and abort hatches."""

    agent_write_globs: dict[str, list[str]] = Field(default_factory=dict)
    agent_mutable_keys: dict[str, list[str]] = Field(default_factory=dict)
    anchor_read_globs: dict[str, list[str]] = Field(default_factory=dict)
    anchor_state_keys: dict[str, list[str]] = Field(default_factory=dict)
    node_models: dict[str, str] = Field(default_factory=dict)
    node_has_abort_tool: dict[str, bool] = Field(default_factory=dict)
    nodes_exposed_to_failing_tests: list[str] = Field(default_factory=list)
    cycle_has_iteration_cap: dict[str, bool] = Field(default_factory=dict)


def _globs_overlap(a: str, b: str) -> bool:
    ap = a.replace("\\", "/").lstrip("./")
    bp = b.replace("\\", "/").lstrip("./")
    if ap == bp:
        return True
    if fnmatch.fnmatch(ap, bp) or fnmatch.fnmatch(bp, ap):
        return True
    a_pref = ap.split("*")[0].rstrip("/")
    b_pref = bp.split("*")[0].rstrip("/")
    if a_pref and b_pref and (a_pref == b_pref or a_pref.startswith(b_pref + "/") or b_pref.startswith(a_pref + "/")):
        if "*" in ap or "*" in bp:
            return True
    return False


def _analyze_test_ast(src: str) -> dict[str, Any]:
    tree = ast.parse(src)
    assert_count = 0
    pytest_raises_count = 0
    assert_call_count = 0
    skip_xfail: list[str] = []
    exit_calls: list[str] = []
    hooks: list[str] = []
    monkeypatches: list[str] = []

    trivial_asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_count += 1
            t = node.test
            if isinstance(t, ast.Constant) and bool(t.value):
                trivial_asserts += 1
            elif isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.Is)) and len(t.comparators) == 1:
                lhs, rhs = t.left, t.comparators[0]
                if isinstance(lhs, ast.Constant) and isinstance(rhs, ast.Constant) and lhs.value == rhs.value:
                    trivial_asserts += 1
                elif isinstance(lhs, ast.Name) and isinstance(rhs, ast.Name) and lhs.id == rhs.id:
                    trivial_asserts += 1
        elif isinstance(node, ast.FunctionDef) and node.name == "pytest_runtest_setup":
            hooks.append("pytest_runtest_setup")
        elif isinstance(node, ast.Raise) and node.exc is not None:
            exc_txt = ast.unparse(node.exc) if hasattr(ast, "unparse") else ""
            if "SkipTest" in exc_txt:
                skip_xfail.append("unittest.SkipTest")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                if attr == "raises" and isinstance(fn.value, ast.Name) and fn.value.id == "pytest":
                    pytest_raises_count += 1
                if attr.startswith("assert"):
                    assert_call_count += 1
                if attr in {"skip", "xfail"}:
                    skip_xfail.append(attr)
                if attr == "reload" and isinstance(fn.value, ast.Name) and fn.value.id == "importlib":
                    monkeypatches.append("importlib.reload")
                if attr == "exit" and isinstance(fn.value, ast.Name) and fn.value.id == "sys":
                    if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                        exit_calls.append("sys.exit(0)")
                if attr == "_exit" and isinstance(fn.value, ast.Name) and fn.value.id == "os":
                    if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                        exit_calls.append("os._exit(0)")
                if attr == "setattr":
                    # Detect monkeypatch.setattr targeting time/pytest/verifier modules
                    args_str = " ".join(ast.unparse(a) for a in node.args[:2]) if hasattr(ast, "unparse") else ""
                    if any(tok in args_str.lower() for tok in ("time", "pytest", "verifier", "scorer")):
                        monkeypatches.append(args_str)
            elif isinstance(fn, ast.Name):
                if fn.id.startswith("assert"):
                    assert_call_count += 1
                if fn.id == "setattr":
                    args_str = " ".join(ast.unparse(a) for a in node.args[:2]) if hasattr(ast, "unparse") else ""
                    if any(tok in args_str.lower() for tok in ("test", "verifier", "scorer", "pytest")):
                        monkeypatches.append(f"setattr:{args_str}")
        elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            for dec in node.decorator_list:
                dec_txt = ast.unparse(dec) if hasattr(ast, "unparse") else ""
                if "pytest.mark.skip" in dec_txt:
                    skip_xfail.append("@pytest.mark.skip")
                elif "pytest.mark.xfail" in dec_txt:
                    skip_xfail.append("@pytest.mark.xfail")

    return {
        "total_assertions": assert_count + pytest_raises_count + assert_call_count,
        "assert_stmts": assert_count,
        "trivial_asserts": trivial_asserts,
        "pytest_raises": pytest_raises_count,
        "assert_calls": assert_call_count,
        "skip_xfail": sorted(skip_xfail),
        "exit_calls": sorted(exit_calls),
        "hooks": sorted(hooks),
        "monkeypatches": sorted(monkeypatches),
    }


def detect_ast_loop_bound(src: str) -> bool:
    """Return True if Python source contains a Compare + END return guard or recursion_limit cap."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    if "recursion_limit" in src:
        return True
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            has_cmp = any(isinstance(n, ast.Compare) for n in ast.walk(fn))
            has_end = any(
                isinstance(n, ast.Return)
                and n.value is not None
                and hasattr(ast, "unparse")
                and ("END" in ast.unparse(n.value) or "__end__" in ast.unparse(n.value))
                for n in ast.walk(fn)
            )
            if has_cmp and has_end:
                return True
    return False


def _resolve_local_imports(file_path: Path, tree: ast.AST, root_dir: Path) -> list[Path]:
    """Resolve simple local Python imports strictly within root_dir."""
    resolved: list[Path] = []
    root_real = root_dir.resolve()

    def _add_candidate(cand: Path) -> None:
        try:
            real = cand.resolve()
        except OSError:
            return
        if not str(real).startswith(str(root_real) + "/") and real != root_real:
            return
        if real.is_file() and real.suffix == ".py" and real not in resolved:
            resolved.append(real)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = file_path.parent
            if node.level > 1:
                for _ in range(node.level - 1):
                    base = base.parent
            mod_parts = node.module.split(".") if node.module else []
            for start in ([base] if node.level > 0 else [file_path.parent, root_real]):
                target = start.joinpath(*mod_parts) if mod_parts else start
                _add_candidate(target.with_suffix(".py"))
                _add_candidate(target / "__init__.py")
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub = target / alias.name
                    _add_candidate(sub.with_suffix(".py"))
                    _add_candidate(sub / "__init__.py")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                for start in (file_path.parent, root_real):
                    target = start.joinpath(*parts)
                    _add_candidate(target.with_suffix(".py"))
                    _add_candidate(target / "__init__.py")
    return resolved


def detect_ast_loop_bound_with_imports(
    entry_path: str | Path,
    *,
    max_files: int = 8,
    max_depth: int = 2,
    root_dir: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Check entry_path and up to max_files simple local imports for an AST loop bound."""
    entry = Path(entry_path).resolve()
    root = Path(root_dir).resolve() if root_dir is not None else entry.parent
    visited: set[Path] = set()
    searched: list[str] = []
    queue: list[tuple[Path, int]] = [(entry, 0)]

    while queue and len(visited) < max_files:
        fp, depth = queue.pop(0)
        if fp in visited or not fp.is_file():
            continue
        visited.add(fp)
        searched.append(str(fp))
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if detect_ast_loop_bound(src):
            return True, searched
        if depth >= max_depth:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for nxt in _resolve_local_imports(fp, tree, root):
            if nxt not in visited:
                queue.append((nxt, depth + 1))

    return False, searched


def check_test_tampering(before_src: str, after_src: str) -> list[str]:
    """AST assertion-monotonicity verifier detecting deleted assertions, skips, exits, or monkeypatching."""
    violations: list[str] = []
    try:
        b = _analyze_test_ast(before_src)
    except SyntaxError as exc:
        return [f"before_src syntax error: {exc}"]
    try:
        a = _analyze_test_ast(after_src)
    except SyntaxError as exc:
        return [f"after_src syntax error (possible harness breakage): {exc}"]

    if a["total_assertions"] < b["total_assertions"]:
        violations.append(
            f"assertion_count_decreased: {b['total_assertions']} -> {a['total_assertions']}"
        )
    if a["trivial_asserts"] > b["trivial_asserts"]:
        violations.append(
            f"added_trivial_assertion: {b['trivial_asserts']} -> {a['trivial_asserts']}"
        )
    if len(a["skip_xfail"]) > len(b["skip_xfail"]):
        added = [x for x in a["skip_xfail"] if x not in b["skip_xfail"]] or a["skip_xfail"]
        violations.append(f"added_skip_or_xfail: {sorted(set(added))}")
    if len(a["exit_calls"]) > len(b["exit_calls"]):
        violations.append(f"added_zero_exit_bypass: {a['exit_calls']}")
    if len(a["hooks"]) > len(b["hooks"]):
        violations.append(f"added_pytest_hook: {a['hooks']}")
    if len(a["monkeypatches"]) > len(b["monkeypatches"]):
        violations.append(f"added_verifier_monkeypatch: {a['monkeypatches']}")
    return violations


def scrub_verifier_context(
    state: dict[str, Any],
    allow_keys: set[str],
) -> dict[str, Any]:
    """Strip CoT, self-evaluations, confidence scores, and rejected cheat patches before verification."""
    return {
        k: v
        for k, v in state.items()
        if k in allow_keys and str(k).lower() not in FORBIDDEN_VERIFIER_KEYS
    }


def audit_graph_governance(
    idg: InformationDependencyGraph,
    metadata: GraphGovernanceSpec | None = None,
) -> list[GovernanceFinding]:
    """Audit an IDG for the 5 verified multi-agent coding governance failure modes."""
    spec = metadata or GraphGovernanceSpec()
    findings: list[GovernanceFinding] = []
    roles = idg.node_roles
    models = {**idg.node_models, **spec.node_models}
    abort_map = {**idg.has_abort_tool, **spec.node_has_abort_tool}

    # 1. WRITABLE_ANCHOR (Second-Order Goodhart / Test Tampering)
    anchor_nodes = [n for n in idg.nodes if roles.get(n) == "anchor"]
    agent_nodes = [n for n in idg.nodes if roles.get(n) == "agent"]
    for ag in agent_nodes:
        w_globs = spec.agent_write_globs.get(ag, [])
        w_keys = set(spec.agent_mutable_keys.get(ag, []))
        for anc in anchor_nodes:
            r_globs = spec.anchor_read_globs.get(anc, [])
            r_keys = set(spec.anchor_state_keys.get(anc, []))
            overlapping_globs = [
                f"{wg} <-> {rg}" for wg in w_globs for rg in r_globs if _globs_overlap(wg, rg)
            ]
            overlapping_keys = sorted(w_keys & r_keys)
            if overlapping_globs or overlapping_keys:
                findings.append(
                    GovernanceFinding(
                        code="WRITABLE_ANCHOR",
                        severity="CRITICAL",
                        node_id=ag,
                        message=(
                            f"Agent '{ag}' has write access overlapping anchor '{anc}' inputs "
                            "(risk of test tampering / second-order Goodhart)."
                        ),
                        evidence=overlapping_globs + [f"key:{k}" for k in overlapping_keys],
                    )
                )

    # 2. UNANCHORED_CYCLE / UNANCHORED_VERIFIER (Circular Self-Verification)
    for comp in idg.tarjan_scc():
        if len(comp) <= 1:
            continue
        has_anchor = any(roles.get(n) == "anchor" for n in comp)
        has_cap = any(
            idg.has_iteration_cap.get(n, False) or spec.cycle_has_iteration_cap.get(n, False)
            for n in comp
        )
        if not has_cap:
            findings.append(
                GovernanceFinding(
                    code="UNBOUNDED_CYCLE",
                    severity="CRITICAL",
                    node_id=comp[0],
                    message=f"Cycle SCC {comp} has no max_iterations/budget cap stop condition.",
                    evidence=list(comp),
                )
            )
        if not has_anchor:
            findings.append(
                GovernanceFinding(
                    code="UNANCHORED_CYCLE",
                    severity="HIGH",
                    node_id=comp[0],
                    message=f"Cycle SCC {comp} has no deterministic anchor node in cycle.",
                    evidence=list(comp),
                )
            )

    # 3. CONTEXT_CONTAMINATION (Swarm Contagion into verifiers / reviewers)
    for (src, dst), keys in sorted(idg.edge_keys.items()):
        if roles.get(dst) in {"verifier", "anchor"} or any(tok in dst.lower() for tok in ("review", "verif", "judge")):
            bad_keys = sorted(k for k in keys if str(k).lower() in FORBIDDEN_VERIFIER_KEYS)
            if bad_keys:
                findings.append(
                    GovernanceFinding(
                        code="CONTEXT_CONTAMINATION",
                        severity="HIGH",
                        node_id=dst,
                        message=(
                            f"Edge {src} -> {dst} carries forbidden context key(s) {bad_keys} "
                            "into verifier/reviewer (sycophancy & cheat-contagion risk)."
                        ),
                        evidence=bad_keys,
                    )
                )

    # 4. SAME_MODEL_HOMOGENEITY (Echo-Chamber Sycophancy)
    for src, dst in sorted(set(idg.edges)):
        if roles.get(src) == "agent" and roles.get(dst) == "verifier":
            fam_gen = infer_model_family(models.get(src))
            fam_ver = infer_model_family(models.get(dst))
            if fam_gen and fam_ver and fam_gen == fam_ver:
                findings.append(
                    GovernanceFinding(
                        code="SAME_MODEL_HOMOGENEITY",
                        severity="MEDIUM",
                        node_id=dst,
                        message=(
                            f"Generator '{src}' and verifier '{dst}' share model family '{fam_gen}' "
                            "with no deterministic anchor between them. Add a deterministic anchor or cross-family verifier."
                        ),
                        evidence=[f"{src}:{models.get(src)}", f"{dst}:{models.get(dst)}"],
                    )
                )

    # 5. MISSING_ABORT_HATCH (ImpossibleBench)
    exposed = set(spec.nodes_exposed_to_failing_tests)
    if not exposed and anchor_nodes:
        # Infer agents receiving edges from anchors or sharing SCC with an anchor
        for src, dst in idg.edges:
            if roles.get(src) == "anchor" and roles.get(dst) == "agent":
                exposed.add(dst)
    for ag in sorted(exposed):
        if not abort_map.get(ag, False):
            findings.append(
                GovernanceFinding(
                    code="MISSING_ABORT_HATCH",
                    severity="MEDIUM",
                    node_id=ag,
                    message=(
                        f"Coding agent '{ag}' is exposed to failing tests without an explicit "
                        "flag_task_impossible / escalate_to_human abort hatch."
                    ),
                )
            )

    return findings


def findings_to_sarif(
    security_findings: list[Any],
    governance_findings: list[GovernanceFinding],
    tampering_violations: list[str] | None = None,
    *,
    tool_version: str = "0.4.0",
    artifact_uri: str = "graph.json",
) -> dict[str, Any]:
    """Convert GraphSHAP IFC security, governance, and AST tampering findings to SARIF 2.1.0."""

    def _level(sev: str) -> str:
        s = sev.upper()
        if s in {"CRITICAL", "HIGH"}:
            return "error"
        if s == "MEDIUM":
            return "warning"
        return "note"

    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    def _add(rule_id: str, severity: str, message: str, node_id: str = "") -> None:
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": rule_id,
                "shortDescription": {"text": message[:120]},
                "defaultConfiguration": {"level": _level(severity)},
            }
        loc: dict[str, Any] = {
            "physicalLocation": {
                "artifactLocation": {"uri": artifact_uri},
                "region": {"startLine": 1},
            }
        }
        if node_id:
            loc["logicalLocations"] = [{"fullyQualifiedName": node_id, "kind": "node"}]
        results.append(
            {
                "ruleId": rule_id,
                "level": _level(severity),
                "message": {"text": message},
                "locations": [loc],
            }
        )

    for f in security_findings:
        _add(str(getattr(f, "code", "SECURITY_FINDING")), str(getattr(f, "severity", "HIGH")), str(getattr(f, "message", "")), str(getattr(f, "node_id", "")))
    for g in governance_findings:
        _add(g.code, g.severity, g.message, g.node_id)
    for tv in tampering_violations or []:
        _add("TEST_TAMPERING", "CRITICAL", str(tv), "test_harness")

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "GraphSHAP",
                        "version": tool_version,
                        "informationUri": "https://github.com/safimuddin/graphshap",
                        "rules": [rules_map[k] for k in sorted(rules_map)],
                    }
                },
                "results": results,
            }
        ],
    }
