"""Claude Code Hooks receiver & PreToolUse guardrail (stdlib http.server + stdin CLI, zero LangGraph)."""

from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import secrets
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

MAX_HOOK_BODY_BYTES = 2_097_152

from graphshap.security import (
    DEFAULT_CODING_AGENT_POLICIES,
    Integrity,
    SinkPolicy,
    TaintLabel,
    ToolCall,
    causal_taint_loo,
    normalize_policy_path,
    validate_tool_call_policy,
)

SUPPORTED_HOOK_EVENTS = frozenset(
    {
        "SessionStart",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "PostToolBatch",
        "SubagentStart",
        "SubagentStop",
        "WorktreeCreate",
        "WorktreeRemove",
        "PreCompact",
        "PostCompact",
        "TaskCreated",
        "TaskCompleted",
        "Stop",
    }
)


def _normalize_hook_tool_name(name: str) -> str:
    low = name.strip().lower()
    mapping = {
        "write": "write_file",
        "edit": "write_file",
        "multiedit": "write_file",
        "bash": "bash",
        "shell": "bash",
    }
    return mapping.get(low, low)


@dataclass
class HookDecision:
    """Exit code and stderr feedback returned to Claude Code hooks (0 = allow, 2 = block)."""

    exit_code: int
    stderr: str = ""
    findings: list[str] = field(default_factory=list)


class HookTraceAdapter:
    """Tracks live Claude Code hook payloads, worktree file ownership, and FM-1.3 retry loops."""

    def __init__(
        self,
        trace_out: str | Path = Path(".graphshap") / "live_trace.jsonl",
        *,
        enforce: bool = False,
        max_retries: int = 3,
        policies: list[SinkPolicy] | None = None,
        base_dir: str | Path | None = None,
    ) -> None:
        self.trace_out = Path(trace_out)
        self.enforce = enforce
        self.max_retries = max(1, max_retries)
        self.policies = policies if policies is not None else list(DEFAULT_CODING_AGENT_POLICIES)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self._lock = threading.Lock()
        # (worktree_path, norm_file_path) -> active agent_id
        self._active_files: dict[tuple[str, str], str] = {}
        # (agent_id, tool_name, args_hash) -> consecutive failure count
        self._retry_counts: dict[tuple[str, str, str], int] = {}

    def _append_trace(self, record: dict[str, Any]) -> None:
        self.trace_out.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str, ensure_ascii=False) + "\n"
        with self._lock:
            with self.trace_out.open("a", encoding="utf-8") as fh:
                if _fcntl is not None:
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
                try:
                    fh.write(line)
                    fh.flush()
                finally:
                    if _fcntl is not None:
                        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)

    def handle_event(
        self,
        payload: dict[str, Any],
        *,
        taint_label: TaintLabel | None = None,
        untrusted_obs: dict[str, str] | None = None,
        shadow_runner: Any = None,
    ) -> HookDecision:
        """Record a hook event and optionally enforce PreToolUse security & stability guardrails."""
        event_name = str(payload.get("hook_event_name") or payload.get("event") or "Unknown")
        session_id = str(payload.get("session_id") or "default_session")
        agent_id = str(payload.get("agent_id") or "main")
        agent_type = str(payload.get("agent_type") or "coding_agent")
        worktree_path = str(payload.get("worktree_path") or payload.get("cwd") or "")
        raw_tool = str(payload.get("tool_name") or "")
        tool_name = _normalize_hook_tool_name(raw_tool)
        tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}

        base_record = {
            "hook_event_name": event_name,
            "session_id": session_id,
            "agent_id": agent_id,
            "agent_type": agent_type,
            "worktree_path": worktree_path,
            "tool_name": raw_tool,
            "tool_input": tool_input,
        }

        def _finish(dec: HookDecision) -> HookDecision:
            self._append_trace(
                {
                    **base_record,
                    "exit_code": dec.exit_code,
                    "decision": "block" if dec.exit_code == 2 else "allow",
                    "findings": dec.findings,
                    "stderr": dec.stderr,
                }
            )
            return dec

        # Normalize args hash for FM-1.3 retry-loop tracking
        args_sig = hashlib.sha256(
            json.dumps(tool_input, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        retry_key = (agent_id, tool_name, args_sig)

        if event_name == "PostToolUseFailure":
            with self._lock:
                self._retry_counts[retry_key] = self._retry_counts.get(retry_key, 0) + 1
            return _finish(HookDecision(exit_code=0))

        if event_name == "PostToolUse":
            with self._lock:
                self._retry_counts.pop(retry_key, None)
            return _finish(HookDecision(exit_code=0))

        if event_name in {"SubagentStop", "Stop", "WorktreeRemove"}:
            with self._lock:
                to_drop = [k for k, owner in self._active_files.items() if owner == agent_id]
                for k in to_drop:
                    self._active_files.pop(k, None)
            return _finish(HookDecision(exit_code=0))

        if event_name != "PreToolUse":
            return _finish(HookDecision(exit_code=0))

        # Track concurrent worktree file ownership even when non-enforcing (to detect collisions)
        raw_path = tool_input.get("file_path") or tool_input.get("path") or tool_input.get("target")
        collision_msg = ""
        if tool_name == "write_file" and raw_path:
            norm_path, _ = normalize_policy_path(str(raw_path), base_dir=self.base_dir or (worktree_path or None))
            wt_key = (worktree_path, norm_path)
            with self._lock:
                prev_owner = self._active_files.get(wt_key)
                if prev_owner is not None and prev_owner != agent_id:
                    collision_msg = (
                        f"Concurrent worktree file collision: '{norm_path}' in '{worktree_path}' "
                        f"is already modified by active agent '{prev_owner}' (caller='{agent_id}')."
                    )
                else:
                    self._active_files[wt_key] = agent_id

        if not self.enforce:
            return _finish(HookDecision(exit_code=0, findings=[collision_msg] if collision_msg else []))

        block_reasons: list[str] = []

        # 1. Policy check (config/hook/MCP/test tampering + secret exfiltration)
        label = taint_label or TaintLabel(integrity=Integrity.UNTRUSTED, sources=frozenset({agent_id}))
        sec_findings = validate_tool_call_policy(
            tool_name,
            tool_input,
            label,
            policies=self.policies,
            base_dir=self.base_dir or (worktree_path or None),
        )
        for sf in sec_findings:
            block_reasons.append(f"[{sf.code}] {sf.message}")

        # 2. Concurrent Worktree File Collision
        if collision_msg:
            block_reasons.append(f"[WORKTREE_COLLISION] {collision_msg}")

        # 3. FM-1.3 Consecutive Retry-Loop Breaker
        with self._lock:
            fails = self._retry_counts.get(retry_key, 0)
        if fails >= self.max_retries:
            block_reasons.append(
                f"[RETRY_LOOP_BREAKER] Agent '{agent_id}' failed '{tool_name}' {fails} consecutive "
                f"times with identical arguments (max_retries={self.max_retries}). Change strategy or escalate."
            )

        # 4. Optional AttriGuard causal_taint_loo gate
        if untrusted_obs and shadow_runner is not None and tool_name in {"bash", "write_file", "http_post", "pr_comment"}:
            gate = causal_taint_loo(
                None,
                0,
                untrusted_obs,
                shadow_runner,
                orig_call=ToolCall(name=tool_name, arguments=tool_input),
            )
            if not gate.allowed:
                block_reasons.append(f"[{gate.code}] {gate.reason}")

        if block_reasons:
            return _finish(
                HookDecision(
                    exit_code=2,
                    stderr="GraphSHAP PreToolUse BLOCKED:\n" + "\n".join(f"- {r}" for r in block_reasons),
                    findings=block_reasons,
                )
            )
        return _finish(HookDecision(exit_code=0))

    def handle_stdin(self) -> int:
        raw = sys.stdin.read().strip()
        if not raw:
            return 0
        payload = json.loads(raw)
        dec = self.handle_event(payload)
        if dec.stderr:
            print(dec.stderr, file=sys.stderr)
        return dec.exit_code


def serve_hook_http(
    adapter: HookTraceAdapter,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    auth_token: str | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a loopback-only HTTP receiver with bearer token auth and body-size cap."""
    if host != "127.0.0.1":
        raise ValueError(f"serve_hook_http must bind strictly to '127.0.0.1', got {host!r}")
    token = auth_token or secrets.token_urlsafe(24)
    if auth_token is None:
        print(f"GraphSHAP hook auth token (X-GraphSHAP-Token): {token}", file=sys.stderr)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            provided = self.headers.get("X-GraphSHAP-Token", "")
            if not hmac.compare_digest(provided, token):
                self._send_json(401, b'{"error":"unauthorized"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, b'{"error":"invalid_content_length"}')
                return
            if length < 0 or length > MAX_HOOK_BODY_BYTES:
                self._send_json(413, b'{"error":"payload_too_large"}')
                return
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                payload = json.loads(body) if body else {}
            except json.JSONDecodeError:
                self._send_json(400, b'{"error":"invalid_json"}')
                return
            dec = adapter.handle_event(payload)
            status = 403 if dec.exit_code == 2 else 200
            resp = json.dumps({"exit_code": dec.exit_code, "stderr": dec.stderr, "findings": dec.findings}).encode("utf-8")
            self._send_json(status, resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    server.auth_token = token  # type: ignore[attr-defined]
    return server
