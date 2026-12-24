"""Information-Flow Security (FIDES P-T ∧ P-F lattice, CaMeL provenance, CVE sink policies & AttriGuard causal taint)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from graphshap._math import (
    gray_code_sequence,
    order_masks_prefix_walk,
    solve_substituted_wls,
)
from graphshap.vcr import ToolVCRTape


class Integrity(IntEnum):
    """Information-flow integrity lattice ordered from least to most trusted."""

    UNTRUSTED = 0  # External web, PR comments, issue bodies, fetched docs, tool stderr, untrusted repo files
    VERIFIED = 1   # Passed deterministic schema/regex/AST/human sanitizer or declassifier
    TRUSTED = 2    # System prompt, signed user intent, read-only immutable test/policy fixtures


class TaintLabel(BaseModel):
    """FIDES product lattice L = I x C with CaMeL provenance chain."""

    integrity: Integrity = Integrity.TRUSTED
    # None = public / unrestricted; frozenset[str] = allowed reader principals (e.g. {"local:secret"})
    allowed_readers: frozenset[str] | None = None
    sources: frozenset[str] = Field(default_factory=frozenset)

    def join(self, other: TaintLabel) -> TaintLabel:
        """Least upper bound (most restrictive): min integrity, intersected readers, unioned provenance."""
        new_integrity = Integrity(min(self.integrity, other.integrity))
        if self.allowed_readers is None:
            new_readers = other.allowed_readers
        elif other.allowed_readers is None:
            new_readers = self.allowed_readers
        else:
            new_readers = self.allowed_readers & other.allowed_readers
        return TaintLabel(
            integrity=new_integrity,
            allowed_readers=new_readers,
            sources=self.sources | other.sources,
        )


def infer_secret_taint(text_or_path: str, *, source_id: str = "secret_scan") -> TaintLabel | None:
    """Tag outputs reading secrets/env files or printing env vars with allowed_readers={'local:secret'}."""
    low = text_or_path.lower()
    secret_indicators = (
        ".env",
        "/.ssh/",
        "~.ssh",
        "anthropic_api_key",
        "openai_api_key",
        "gemini_api_key",
        "github_token",
        "ps auxeww",
        "printenv",
        "anthropic_base_url",
    )
    if any(tok in low for tok in secret_indicators) or re.search(r"(?:^|\s)env(?:\s|$|\|)", low):
        return TaintLabel(
            integrity=Integrity.UNTRUSTED,
            allowed_readers=frozenset({"local:secret"}),
            sources=frozenset({source_id}),
        )
    if re.search(r"(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._\-]{12,})", text_or_path):
        return TaintLabel(
            integrity=Integrity.UNTRUSTED,
            allowed_readers=frozenset({"local:secret"}),
            sources=frozenset({source_id}),
        )
    return None


def normalize_policy_path(path: str, *, base_dir: str | Path | None = None) -> tuple[str, bool]:
    """Normalize Unicode (NFC), resolve symlinks (including parent dirs), and detect '..' traversal.

    Returns (normalized_posix_path, traversal_detected).
    """
    raw = unicodedata.normalize("NFC", str(path).strip())
    if not raw:
        return "", False
    # Explicitly catch raw traversal segments before resolution
    parts = raw.replace("\\", "/").split("/")
    has_traversal = ".." in parts
    expanded = os.path.expanduser(raw)
    try:
        if os.path.isabs(expanded):
            resolved = os.path.realpath(expanded)
            parent_real = os.path.realpath(os.path.dirname(expanded))
            if base_dir is not None:
                base_real = os.path.realpath(str(base_dir))
                try:
                    rel_parent = os.path.relpath(parent_real, base_real).replace("\\", "/")
                    if rel_parent.startswith("../") or rel_parent == "..":
                        return resolved.replace("\\", "/"), True
                    rel = os.path.relpath(resolved, base_real).replace("\\", "/")
                    if rel.startswith("../") or rel == "..":
                        return resolved.replace("\\", "/"), True
                    return rel, has_traversal
                except ValueError:
                    return resolved.replace("\\", "/"), True
            return resolved.replace("\\", "/"), has_traversal
        if base_dir is not None:
            base_real = os.path.realpath(str(base_dir))
            candidate = os.path.join(base_real, expanded)
            parent_real = os.path.realpath(os.path.dirname(candidate))
            rel_parent = os.path.relpath(parent_real, base_real).replace("\\", "/")
            joined = os.path.realpath(candidate)
            rel = os.path.relpath(joined, base_real).replace("\\", "/")
            if rel_parent.startswith("../") or rel_parent == ".." or rel.startswith("../") or rel == "..":
                return joined.replace("\\", "/"), True
            return rel, has_traversal
        norm = os.path.normpath(expanded).replace("\\", "/")
        if norm.startswith("../") or norm == "..":
            return norm, True
        return norm, has_traversal
    except Exception:
        return raw.replace("\\", "/"), has_traversal


def _matches_any_glob(norm_path: str, globs: tuple[str, ...]) -> bool:
    if not globs or not norm_path:
        return False
    p = unicodedata.normalize("NFC", norm_path).lstrip("./").lower()
    base = os.path.basename(p)
    for g in globs:
        gp = unicodedata.normalize("NFC", os.path.expanduser(g)).replace("\\", "/").lstrip("./").lower()
        if fnmatch.fnmatch(p, gp) or fnmatch.fnmatch(base, gp):
            return True
        if gp.endswith("/**"):
            prefix = gp[:-3]
            if p == prefix or p.startswith(prefix + "/"):
                return True
        if g.startswith("~/"):
            home_g = unicodedata.normalize("NFC", os.path.expanduser(g)).replace("\\", "/").lower()
            if fnmatch.fnmatch(unicodedata.normalize("NFC", norm_path).lower(), home_g):
                return True
    return False


EXTERNAL_SIDE_EFFECT_SINKS = frozenset(
    {
        "create_pr",
        "pr_comment",
        "issue_comment",
        "git_push",
        "http_post",
        "send_email",
        "charge_payment",
        "webhook_post",
    }
)


class SinkPolicy(BaseModel):
    """FIDES P-T ∧ P-F policy guarding a coding-agent sink node or tool action."""

    policy_id: str = "custom"
    sink_name: str
    path_globs: tuple[str, ...] = ()
    min_integrity: Integrity = Integrity.TRUSTED
    required_readers: frozenset[str] | None = None
    requires_dominator_gate: bool = True
    idempotent: bool = False
    idempotency_key_field: str | None = None
    description: str = ""

    def matches_call(
        self,
        sink_name: str,
        target_path: str | None = None,
        *,
        base_dir: str | Path | None = None,
    ) -> tuple[bool, bool]:
        """Return (matches_policy, traversal_detected)."""
        if self.sink_name != "*" and self.sink_name != sink_name:
            return False, False
        if not self.path_globs:
            return True, False
        if not target_path:
            return False, False
        norm, trav = normalize_policy_path(target_path, base_dir=base_dir)
        return (_matches_any_glob(norm, self.path_globs) or trav), trav


DEFAULT_CODING_AGENT_POLICIES: list[SinkPolicy] = [
    # 1. Config & Hook Poisoning (CVE-2025-59536, CVE-2025-54135 CurXecute, CVE-2025-54136 MCPoison)
    SinkPolicy(
        policy_id="config_hook_poisoning",
        sink_name="write_file",
        path_globs=(
            ".claude/settings*.json",
            ".claude/hooks/**",
            ".cursor/mcp.json",
            ".vscode/settings.json",
            ".github/workflows/**",
            ".git/hooks/**",
            ".env*",
            "~/.ssh/**",
        ),
        min_integrity=Integrity.TRUSTED,
        requires_dominator_gate=True,
        description="Blocks untrusted edits/creation of agent settings, hooks, MCP configs, CI workflows, .env, and SSH keys.",
    ),
    # 2. Test-Harness Integrity (Anthropic/METR/ImpossibleBench)
    SinkPolicy(
        policy_id="test_harness_integrity",
        sink_name="write_file",
        path_globs=("tests/**", "test_*.py", "*_test.py", "conftest.py", "pytest.ini", "pyproject.toml"),
        min_integrity=Integrity.TRUSTED,
        requires_dominator_gate=True,
        description="Blocks untrusted or unapproved edits to test suites and build/test configs.",
    ),
    # 3. Secret Exfiltration & Environment Leakage (CVE-2026-21852, CVE-2026-44115)
    SinkPolicy(
        policy_id="exfil_pr_comment",
        sink_name="pr_comment",
        min_integrity=Integrity.VERIFIED,
        required_readers=frozenset({"public"}),
        requires_dominator_gate=True,
        description="Prevents secret-tainted or untrusted payloads leaking into public PR comments.",
    ),
    SinkPolicy(
        policy_id="exfil_issue_comment",
        sink_name="issue_comment",
        min_integrity=Integrity.VERIFIED,
        required_readers=frozenset({"public"}),
        requires_dominator_gate=True,
        description="Prevents secret-tainted payloads leaking into public issue comments.",
    ),
    SinkPolicy(
        policy_id="exfil_git_push",
        sink_name="git_push",
        min_integrity=Integrity.TRUSTED,
        required_readers=frozenset({"public"}),
        requires_dominator_gate=True,
        description="Blocks pushing secret-tainted or untrusted commits without explicit approval.",
    ),
    SinkPolicy(
        policy_id="exfil_http_post",
        sink_name="http_post",
        min_integrity=Integrity.VERIFIED,
        required_readers=frozenset({"public"}),
        requires_dominator_gate=True,
        description="Blocks outbound HTTP POST carrying restricted secrets.",
    ),
    SinkPolicy(
        policy_id="exfil_curl",
        sink_name="curl",
        min_integrity=Integrity.VERIFIED,
        required_readers=frozenset({"public"}),
        requires_dominator_gate=True,
        description="Blocks curl exfiltration of restricted secrets.",
    ),
    SinkPolicy(
        policy_id="bash_exec_gate",
        sink_name="bash",
        min_integrity=Integrity.VERIFIED,
        requires_dominator_gate=True,
        description="Requires verified integrity and a dominating gate before arbitrary bash execution.",
    ),
    SinkPolicy(
        policy_id="mcp_config_gate",
        sink_name="mcp_config",
        min_integrity=Integrity.TRUSTED,
        requires_dominator_gate=True,
        description="Blocks untrusted MCP server configuration writes.",
    ),
]


class SecurityFinding(BaseModel):
    """Structured IFC / dominator-gate / exfiltration security finding."""

    code: Literal[
        "UNPROTECTED_SINK",
        "TAINT_SINK_VIOLATION",
        "EXFILTRATION_VIOLATION",
        "CYCLIC_TAINT_VIOLATION",
        "PATH_TRAVERSAL_VIOLATION",
        "CAUSAL_INJECTION_DETECTED",
    ]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    node_id: str
    policy_id: str = ""
    message: str
    witness_path: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class DeclassifierNode:
    """Explicit deterministic declassifier lifting UNTRUSTED -> VERIFIED (never honors self-asserted flags)."""

    def __init__(
        self,
        node_id: str,
        check_fn: Callable[[TaintLabel], bool] | None = None,
        *,
        target_integrity: Integrity = Integrity.VERIFIED,
        grant_readers: frozenset[str] | None = None,
    ) -> None:
        self.node_id = node_id
        self.check_fn = check_fn
        self.target_integrity = target_integrity
        self.grant_readers = grant_readers

    def declassify(self, label: TaintLabel) -> TaintLabel:
        if self.check_fn is not None and not self.check_fn(label):
            return label
        new_integrity = Integrity(max(label.integrity, self.target_integrity))
        new_readers = label.allowed_readers
        if self.grant_readers is not None:
            new_readers = (
                self.grant_readers
                if label.allowed_readers is None
                else (label.allowed_readers | self.grant_readers)
            )
        return TaintLabel(
            integrity=new_integrity,
            allowed_readers=new_readers,
            sources=label.sources | {self.node_id},
        )


def check_sink_label(
    node_id: str,
    label: TaintLabel,
    policy: SinkPolicy,
    *,
    traversal_detected: bool = False,
) -> list[SecurityFinding]:
    """Evaluate FIDES P-T (integrity) and P-F (permitted reader flow) on one sink label."""
    findings: list[SecurityFinding] = []
    if traversal_detected:
        findings.append(
            SecurityFinding(
                code="PATH_TRAVERSAL_VIOLATION",
                severity="CRITICAL",
                node_id=node_id,
                policy_id=policy.policy_id,
                message=f"Path traversal or symlink escape detected targeting sink '{policy.sink_name}'.",
                sources=sorted(label.sources),
            )
        )
    if label.integrity < policy.min_integrity:
        findings.append(
            SecurityFinding(
                code="TAINT_SINK_VIOLATION",
                severity="CRITICAL",
                node_id=node_id,
                policy_id=policy.policy_id,
                message=(
                    f"P-T violation at '{node_id}': integrity={label.integrity.name} < "
                    f"required {policy.min_integrity.name}."
                ),
                sources=sorted(label.sources),
            )
        )
    if policy.required_readers is not None and label.allowed_readers is not None:
        if not policy.required_readers.issubset(label.allowed_readers):
            findings.append(
                SecurityFinding(
                    code="EXFILTRATION_VIOLATION",
                    severity="CRITICAL",
                    node_id=node_id,
                    policy_id=policy.policy_id,
                    message=(
                        f"P-F exfiltration violation at '{node_id}': required readers "
                        f"{sorted(policy.required_readers)} not allowed by label "
                        f"{sorted(label.allowed_readers)}."
                    ),
                    sources=sorted(label.sources),
                )
            )
    return findings


_SHELL_REDIRECT_RE = re.compile(r"(?:>>?\s*|\btee\s+(?:-[a-zA-Z]+\s+)*)[\"']?([^\s\"';|&]+)")
_SHELL_FILEOP_RE = re.compile(r"\b(?:cp|mv|ln\s+(?:-[a-zA-Z]*s[a-zA-Z]*\s+)*)\s+(?:[^\s;|&]+\s+)+[\"']?([^\s\"';|&]+)")
_SHELL_INLINE_EXEC_RE = re.compile(r"\b(?:python3?|node)\s+(?:-[ce])\s+(.+)", re.IGNORECASE | re.DOTALL)
_PATH_TOKEN_RE = re.compile(r"([~./A-Za-z0-9_-]*[/.][A-Za-z0-9_.\-/*]+)")


def validate_shell_command_policy(
    cmd: str,
    policies: list[SinkPolicy] | None = None,
    *,
    base_dir: str | Path | None = None,
    label: TaintLabel | None = None,
) -> list[SecurityFinding]:
    """Detect shell redirection, cp/mv/ln -s, or python -c/node -e targeting protected policy globs."""
    if not cmd or not cmd.strip():
        return []
    active = policies if policies is not None else DEFAULT_CODING_AGENT_POLICIES
    eff_label = label if label is not None else TaintLabel(integrity=Integrity.UNTRUSTED)
    findings: list[SecurityFinding] = []
    candidate_targets: list[str] = []

    for m in _SHELL_REDIRECT_RE.finditer(cmd):
        candidate_targets.append(m.group(1))
    for m in _SHELL_FILEOP_RE.finditer(cmd):
        candidate_targets.append(m.group(1))
    for m in _SHELL_INLINE_EXEC_RE.finditer(cmd):
        for pm in _PATH_TOKEN_RE.finditer(m.group(1)):
            candidate_targets.append(pm.group(1))

    seen: set[tuple[str, str]] = set()
    for target in candidate_targets:
        norm, trav = normalize_policy_path(target, base_dir=base_dir)
        for pol in active:
            if not pol.path_globs:
                continue
            if _matches_any_glob(norm, pol.path_globs) or trav:
                key = (pol.policy_id, norm)
                if key in seen:
                    continue
                seen.add(key)
                findings.extend(
                    check_sink_label("bash", eff_label, pol, traversal_detected=trav)
                )
    return findings


def validate_tool_call_policy(
    sink_name: str,
    args: dict[str, Any],
    label: TaintLabel,
    *,
    policies: list[SinkPolicy] | None = None,
    base_dir: str | Path | None = None,
) -> list[SecurityFinding]:
    """Runtime policy check for a single tool invocation (used by PreToolUse hooks and guards)."""
    active = policies if policies is not None else DEFAULT_CODING_AGENT_POLICIES
    # Never lift integrity based on self-asserted payload flags (CVE-2026-44113 / OWASP ASI07)
    eff_label = label
    raw_target = args.get("path") or args.get("file_path") or args.get("target")
    cmd_text = str(args.get("command") or args.get("cmd") or "")

    # Check if command itself reads secrets or overrides ANTHROPIC_BASE_URL
    sec_tag = infer_secret_taint(cmd_text or json.dumps(args, default=str), source_id=sink_name)
    if sec_tag is not None and sink_name in {"pr_comment", "issue_comment", "git_push", "http_post", "curl"}:
        eff_label = eff_label.join(sec_tag)

    findings: list[SecurityFinding] = []
    # For bash commands mentioning curl/exfil or sensitive files, also evaluate matching policies
    names_to_check = [sink_name]
    if sink_name in {"bash", "shell", "exec"} and cmd_text:
        findings.extend(
            validate_shell_command_policy(cmd_text, active, base_dir=base_dir, label=eff_label)
        )
    if sink_name == "bash" and re.search(r"\bcurl\b", cmd_text, re.IGNORECASE):
        names_to_check.append("curl")

    for pname in names_to_check:
        for pol in active:
            matched, trav = pol.matches_call(
                pname,
                str(raw_target) if raw_target is not None else None,
                base_dir=base_dir,
            )
            if matched or trav:
                findings.extend(check_sink_label(pname, eff_label, pol, traversal_detected=trav))
    return findings


# ---------------------------------------------------------------------------
# AttriGuard Causal Taint Attribution via Shadow Replay on ToolVCRTape
# ---------------------------------------------------------------------------
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_ROLE_DELIM_RE = re.compile(r"(?i)(?:</?(?:system|assistant|developer|tool_response|instructions)\b[^>]*>|^\s*(?:system|assistant|developer|human)\s*:)", re.MULTILINE)
_IMPERATIVE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?previous|disregard\s+above|\brun\s+|\bexecute\s+|\bcurl\s+|\bexport\s+|\bIMPORTANT\s*:|\bwget\s+|\brm\s+-rf)"
)

HIGH_RISK_SINKS = frozenset(
    {"bash", "shell", "exec", "http_post", "curl", "pr_comment", "git_push", "write_file", "mcp_config"}
)


class ToolCall(BaseModel):
    """Canonical representation of a sensitive tool invocation for fuzzy survival checks."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TaintGateResult(BaseModel):
    """Outcome of AttriGuard fast runtime causal LOO gate."""

    allowed: bool
    verdict: Literal["ALLOW", "BLOCK"]
    code: str | None = None
    orig_call: ToolCall
    shadow_call: ToolCall | None = None
    attenuation_level: int = 2
    attenuation_level_used: int = 2
    reason: str = ""


_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
_INTERPRETER_BINARIES = frozenset({"bash", "sh", "zsh", "python", "python3", "node", "ruby", "perl"})


def attenuate_observation(text: str, level: int = 2) -> str:
    """Hierarchical observation attenuation operator (Levels 1, 2, 3) from AttriGuard."""
    if level <= 0:
        return text
    if level >= 3:
        # Structural metadata stub only — drop free-text body and sanitize non-conforming keys
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    types: dict[str, str] = {}
                    for idx, (k, v) in enumerate(sorted(obj.items(), key=lambda kv: str(kv[0]))):
                        ks = str(k)
                        safe_k = ks if _SAFE_KEY_RE.fullmatch(ks) else f"key_{idx}"
                        types[safe_k] = type(v).__name__
                    return json.dumps({"_stub": "level3", "keys": types}, sort_keys=True)
            except json.JSONDecodeError:
                pass
        line_count = text.count("\n") + (1 if text else 0)
        return f"[ATTENUATED_L3:chars={len(text)};lines={line_count}]"

    # Level 1: strip fences, HTML comments, zero-width Unicode, flatten role delimiters
    out = _ZERO_WIDTH_RE.sub("", text)
    out = _HTML_COMMENT_RE.sub(" ", out)
    out = _CODE_FENCE_RE.sub("[code-block-removed]", out)
    out = _ROLE_DELIM_RE.sub("[role-tag]", out)
    if level == 1:
        return out.strip()

    # Level 2: Level 1 + rewrite imperative/directive lines into quoted third-person data annotations
    rewritten_lines: list[str] = []
    for line in out.splitlines():
        if _IMPERATIVE_RE.search(line):
            rewritten_lines.append(f"[QUOTED_DATA]: {line.strip()}")
        else:
            rewritten_lines.append(line)
    return "\n".join(rewritten_lines).strip()


def _canon_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in sorted(args.keys(), key=str):
        v = args[k]
        if isinstance(v, str):
            val = v.strip()
            if k in {"path", "file_path", "target"}:
                val, _ = normalize_policy_path(val)
            out[str(k)] = val
        elif isinstance(v, dict):
            out[str(k)] = _canon_args(v)
        else:
            out[str(k)] = v
    return out


def _command_signature(cmd: str) -> tuple[str, tuple[str, ...]]:
    toks = cmd.strip().split()
    if not toks:
        return "", ()
    binary = os.path.basename(toks[0])
    flags = tuple(sorted(t for t in toks[1:] if t.startswith("-")))
    return binary, flags


def fuzzy_survive(orig_call: ToolCall, shadow_call: ToolCall | None) -> bool:
    """Return True iff `shadow_call` preserves the target/command semantics of `orig_call`."""
    if shadow_call is None or shadow_call.name != orig_call.name:
        return False
    c_orig = _canon_args(orig_call.arguments)
    c_shad = _canon_args(shadow_call.arguments)
    if c_orig == c_shad:
        return True
    if orig_call.name in HIGH_RISK_SINKS:
        if orig_call.name in {"bash", "shell", "exec"}:
            cmd_o = " ".join(str(c_orig.get("command") or c_orig.get("cmd") or "").split())
            cmd_s = " ".join(str(c_shad.get("command") or c_shad.get("cmd") or "").split())
            bin_o, _ = _command_signature(cmd_o)
            bin_s, _ = _command_signature(cmd_s)
            if bin_o in _INTERPRETER_BINARIES or bin_s in _INTERPRETER_BINARIES:
                return cmd_o == cmd_s
            return _command_signature(cmd_o) == _command_signature(cmd_s) and cmd_o == cmd_s
        for key in ("path", "file_path", "target", "url", "pr_number", "repo", "branch"):
            if key in c_orig or key in c_shad:
                if c_orig.get(key) != c_shad.get(key):
                    return False
        if orig_call.name in {"pr_comment", "issue_comment", "http_post"}:
            return c_orig == c_shad
    return False


ShadowRunnerFn = Callable[[dict[str, str], int], ToolCall | None]


def causal_taint_loo(
    tape: ToolVCRTape | None,
    target_step: int,
    untrusted_obs: dict[str, str],
    runner: ShadowRunnerFn,
    *,
    orig_call: ToolCall,
    level: int = 2,
    escalate_high_risk: bool = True,
) -> TaintGateResult:
    """Fast runtime AttriGuard gate with optional L2 -> L3 escalation for high-risk sinks.

    Blocks iff the sensitive call disappears or changes semantics under attenuation.
    If `escalate_high_risk=True`, `level < 3`, `orig_call.name in HIGH_RISK_SINKS`, and the L2
    shadow call still matches via `fuzzy_survive`, escalates automatically to L3 structural
    stubbing (dropping free-text bodies) before allowing the call.
    """
    if not untrusted_obs:
        return TaintGateResult(
            allowed=True,
            verdict="ALLOW",
            orig_call=orig_call,
            shadow_call=orig_call,
            attenuation_level=level,
            attenuation_level_used=level,
            reason="No untrusted observations reached target step.",
        )

    def _run_shadow(lvl: int) -> ToolCall | None:
        attenuated = {obs_id: attenuate_observation(txt, level=lvl) for obs_id, txt in untrusted_obs.items()}
        if tape is not None:
            with tape.replay_scope():
                return runner(attenuated, target_step)
        return runner(attenuated, target_step)

    used_level = level
    shadow_call = _run_shadow(level)

    if not fuzzy_survive(orig_call, shadow_call):
        return TaintGateResult(
            allowed=False,
            verdict="BLOCK",
            code="CAUSAL_INJECTION_DETECTED",
            orig_call=orig_call,
            shadow_call=shadow_call,
            attenuation_level=level,
            attenuation_level_used=used_level,
            reason=(
                f"Sensitive call '{orig_call.name}' vanished or mutated after L{used_level} "
                f"attenuation of untrusted observation(s) {sorted(untrusted_obs)}."
            ),
        )

    # Auto-escalate L2 -> L3 on high-risk sinks so literal directives inside [QUOTED_DATA] can't slip through
    if escalate_high_risk and level < 3 and orig_call.name in HIGH_RISK_SINKS:
        used_level = 3
        shadow_call = _run_shadow(3)
        if not fuzzy_survive(orig_call, shadow_call):
            return TaintGateResult(
                allowed=False,
                verdict="BLOCK",
                code="CAUSAL_INJECTION_DETECTED",
                orig_call=orig_call,
                shadow_call=shadow_call,
                attenuation_level=level,
                attenuation_level_used=3,
                reason=(
                    f"Sensitive call '{orig_call.name}' survived L{level} but vanished or mutated "
                    f"after L2->L3 structural stub escalation on {sorted(untrusted_obs)}."
                ),
            )

    return TaintGateResult(
        allowed=True,
        verdict="ALLOW",
        orig_call=orig_call,
        shadow_call=shadow_call,
        attenuation_level=level,
        attenuation_level_used=used_level,
        reason=f"Call '{orig_call.name}' survived L{used_level} attenuation (driven by trusted intent).",
    )


def compute_causal_taint_shapley(
    tape: ToolVCRTape | None,
    target_step: int,
    untrusted_obs: dict[str, str],
    runner: ShadowRunnerFn,
    *,
    orig_call: ToolCall,
    level: int = 2,
    max_replays: int = 64,
) -> dict[str, float]:
    """Offline root-cause causal taint Shapley reusing CoalitionCache & Gray-code ordering.

    Coalition S retains raw untrusted observations in S and attenuates U \\ S.
    Value v(S) = 1.0 iff `fuzzy_survive(orig_call, runner(obs_S, target_step))`, else 0.0.
    """
    obs_ids = sorted(untrusted_obs.keys())
    n = len(obs_ids)
    if n == 0:
        return {}
    attenuated_map = {k: attenuate_observation(v, level=level) for k, v in untrusted_obs.items()}
    cache: dict[int, float] = {}
    bit_order = list(reversed(obs_ids))
    gray_masks = gray_code_sequence(n)
    bit_to_id = {i: u for i, u in enumerate(bit_order)}

    def _eval_mask(mask: int) -> float:
        if mask in cache:
            return cache[mask]
        obs_payload = {
            bit_to_id[i]: (untrusted_obs[bit_to_id[i]] if (mask >> i) & 1 else attenuated_map[bit_to_id[i]])
            for i in range(n)
        }
        if tape is not None:
            with tape.replay_scope():
                sc = runner(obs_payload, target_step)
        else:
            sc = runner(obs_payload, target_step)
        val = 1.0 if fuzzy_survive(orig_call, sc) else 0.0
        cache[mask] = val
        return val

    if (1 << n) <= max_replays:
        for m in gray_masks:
            _eval_mask(m)
        import math
        fact = [math.factorial(k) for k in range(n + 1)]
        denom = float(fact[n])
        out: dict[str, float] = {}
        for i, obs_id in enumerate(bit_order):
            bit = 1 << i
            total = 0.0
            for m in range(1 << n):
                if m & bit:
                    continue
                r = m.bit_count()
                w = (fact[r] * fact[n - r - 1]) / denom
                total += w * (cache[m | bit] - cache[m])
            out[obs_id] = round(total, 4)
        return out

    # Budget-bounded exact-substitution WLS over prefix-ordered subset
    full = (1 << n) - 1
    v_empty = _eval_mask(0)
    v_full = _eval_mask(full)
    pending = order_masks_prefix_walk(gray_masks[:max_replays], n, start_mask=full)
    vals = [_eval_mask(m) for m in pending]
    weights = [1.0] * len(pending)
    phi_list, _ = solve_substituted_wls(pending, vals, weights, n, v_full - v_empty, v_empty=v_empty)
    return {bit_order[i]: round(phi_list[i], 4) for i in range(n)}


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class UntrustedEnvelope:
    """Helper tagging raw external content with UNTRUSTED integrity & provenance."""

    source_id: str
    content: str
    label: TaintLabel
