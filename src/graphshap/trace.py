"""Framework-agnostic ExecutionTrace schema, Claude Code JSONL/workflow importer & Temporal/Restate adapter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from graphshap.idg import InformationDependencyGraph, NodeRole
from graphshap.models import TraceEvent
from graphshap.security import Integrity, TaintLabel, infer_secret_taint
from graphshap.tokens import payload_byte_size
from graphshap.vcr import ToolVCRTape

RuntimeKind = Literal[
    "langgraph",
    "claude_code_jsonl",
    "claude_code_hooks",
    "claude_agent_sdk",
    "otel",
    "temporal",
    "restate",
    "generic",
]


class TraceStep(BaseModel):
    """Canonical step record inside a framework-agnostic ExecutionTrace."""

    step_index: int
    node_id: str
    role: NodeRole = "agent"
    event_type: str = "message"
    tool_name: str | None = None
    tool_call_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    content: str = ""
    parent_node_id: str | None = None
    agent_id: str | None = None
    message_id: str | None = None
    worktree_path: str | None = None
    traceparent: str | None = None
    durable_activity_id: str | None = None
    is_compact_boundary: bool = False
    is_error: bool = False
    taint: TaintLabel | None = None


class WorkflowDecl(BaseModel):
    """Static declaration extracted from a `.claude/workflows/*.js` dynamic workflow file."""

    kind: Literal["phase", "parallel", "pipeline", "agent"]
    label: str
    phase: str | None = None
    model: str | None = None
    replay_boundary: bool = False


class ExecutionTrace(BaseModel):
    """Framework-agnostic trace schema shared across LangGraph, Claude Code, OTel, Temporal & Restate."""

    trace_id: str = "trace_0"
    runtime: RuntimeKind = "generic"
    traceparent: str | None = None
    worktree_path: str | None = None
    compact_boundaries: list[int] = Field(default_factory=list)
    durable_activity_id: str | None = None
    steps: list[TraceStep] = Field(default_factory=list)
    workflow_declarations: list[WorkflowDecl] = Field(default_factory=list)
    replay_boundaries: list[str] = Field(default_factory=list)
    subagent_links: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_trace_events(self) -> list[TraceEvent]:
        events: list[TraceEvent] = []
        for s in self.steps:
            pbytes = payload_byte_size(s.content)
            events.append(
                TraceEvent(
                    step_index=s.step_index,
                    example_index=0,
                    node_name=s.node_id,
                    keys_read=["context"] if s.parent_node_id else [],
                    keys_written=[s.tool_name or "output"],
                    key_bytes={s.tool_name or "output": pbytes},
                    key_samples={s.tool_name or "output": s.content[:512]},
                    output_preview=s.content[:180],
                    payload_bytes=pbytes,
                )
            )
        return events

    def to_idg(self) -> InformationDependencyGraph:
        """Build an InformationDependencyGraph honoring compaction barriers and taint labels."""
        nodes: list[str] = []
        seen_nodes: set[str] = set()
        edges: list[tuple[str, str]] = []
        edge_keys: dict[tuple[str, str], list[str]] = {}
        node_roles: dict[str, NodeRole] = {}
        node_taint: dict[str, TaintLabel] = {}
        node_paths: dict[str, list[str]] = {}

        def _ensure(nid: str, role: NodeRole = "agent") -> None:
            if nid not in seen_nodes:
                seen_nodes.add(nid)
                nodes.append(nid)
            node_roles.setdefault(nid, role)

        prev_nid: str | None = None
        for step in self.steps:
            _ensure(step.node_id, step.role)
            if step.taint is not None:
                prev_lbl = node_taint.get(step.node_id)
                node_taint[step.node_id] = prev_lbl.join(step.taint) if isinstance(prev_lbl, TaintLabel) else step.taint
            raw_path = step.arguments.get("path") or step.arguments.get("file_path")
            if raw_path:
                node_paths.setdefault(step.node_id, []).append(str(raw_path))

            if step.is_compact_boundary:
                # Sever implicit pre-compaction context edges — only connect into & out of the barrier
                if prev_nid is not None and prev_nid != step.node_id:
                    e = (prev_nid, step.node_id)
                    edges.append(e)
                    edge_keys.setdefault(e, []).append("compact_flush")
                prev_nid = step.node_id
                continue

            if step.parent_node_id:
                _ensure(step.parent_node_id, "agent")
                e = (step.parent_node_id, step.node_id)
                edges.append(e)
                edge_keys.setdefault(e, []).append(step.tool_name or "subagent_handoff")
            elif prev_nid is not None and prev_nid != step.node_id:
                e = (prev_nid, step.node_id)
                edges.append(e)
                edge_keys.setdefault(e, []).append(step.tool_name or "turn_context")
            prev_nid = step.node_id

        return InformationDependencyGraph(
            nodes=nodes,
            edges=edges,
            edge_keys=edge_keys,
            node_roles=node_roles,
            node_taint=node_taint,
            node_paths=node_paths,
            metadata={"runtime": self.runtime, "compact_boundaries": list(self.compact_boundaries)},
        )


_PHASE_RE = re.compile(r"""phase\s*\(\s*['"]([^'"]+)['"]""")
_PARALLEL_RE = re.compile(r"""parallel\s*\(\s*\[([^\]]*)\]""")
_PIPELINE_RE = re.compile(r"""pipeline\s*\(\s*\[([^\]]*)\]""")
_AGENT_DECL_RE = re.compile(
    r"""agent\s*\(\s*[^,]+,\s*\{([^}]*)\}""",
    re.DOTALL,
)
_LABEL_RE = re.compile(r"""label\s*:\s*['"]([^'"]+)['"]""")
_MODEL_RE = re.compile(r"""model\s*:\s*['"]([^'"]+)['"]""")
_PHASE_PROP_RE = re.compile(r"""phase\s*:\s*['"]([^'"]+)['"]""")


def parse_workflow_js(workflow_js_path: str | Path) -> tuple[list[WorkflowDecl], list[str]]:
    """Lightweight stdlib regex parser for `.claude/workflows/*.js` dynamic workflow declarations."""
    text = Path(workflow_js_path).read_text(encoding="utf-8", errors="replace")
    decls: list[WorkflowDecl] = []
    replay_boundaries: list[str] = []

    for m in _PHASE_RE.finditer(text):
        decls.append(WorkflowDecl(kind="phase", label=m.group(1), replay_boundary=True))
        replay_boundaries.append(f"phase:{m.group(1)}")
    for m in _PARALLEL_RE.finditer(text):
        lbl = f"parallel({len([x for x in m.group(1).split(',') if x.strip()])})"
        decls.append(WorkflowDecl(kind="parallel", label=lbl, replay_boundary=True))
        replay_boundaries.append(lbl)
    for m in _PIPELINE_RE.finditer(text):
        lbl = f"pipeline({len([x for x in m.group(1).split(',') if x.strip()])})"
        decls.append(WorkflowDecl(kind="pipeline", label=lbl, replay_boundary=False))
    for m in _AGENT_DECL_RE.finditer(text):
        body = m.group(1)
        lm = _LABEL_RE.search(body)
        mm = _MODEL_RE.search(body)
        pm = _PHASE_PROP_RE.search(body)
        if lm:
            decls.append(
                WorkflowDecl(
                    kind="agent",
                    label=lm.group(1),
                    phase=pm.group(1) if pm else None,
                    model=mm.group(1) if mm else None,
                    replay_boundary=True,
                )
            )
            replay_boundaries.append(f"agent:{lm.group(1)}")
    return decls, replay_boundaries


def _infer_tool_role(tool_name: str | None) -> NodeRole:
    if not tool_name:
        return "agent"
    low = tool_name.lower()
    if low in {"write_file", "edit", "write", "bash", "git_push", "pr_comment", "issue_comment", "http_post", "curl"}:
        return "sink"
    if any(tok in low for tok in ("pytest", "ruff", "mypy", "tsc", "cargo")):
        return "anchor"
    return "tool"


def _extract_text_content(msg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    content = msg.get("content", "")
    texts: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text":
                    texts.append(str(blk.get("text", "")))
                elif btype == "tool_use":
                    tool_uses.append(blk)
                elif btype == "tool_result":
                    res_c = blk.get("content", "")
                    texts.append(str(res_c))
            elif isinstance(blk, str):
                texts.append(blk)
    return "\n".join(texts).strip(), tool_uses


_METADATA_RECORD_TYPES = frozenset(
    {
        "file-history-snapshot",
        "cost-state",
        "last-prompt",
        "atis-latch",
        "permission-mode",
        "bridge-session",
        "mode",
        "queue-operation",
        "attachment",
        "api-request-route",
        "api-request-shape",
        "api-request-blob",
        "api-request",
    }
)


class ClaudeCodeAdapter:
    """Zero-LangGraph adapter for Claude Code JSONL transcripts, dynamic workflows, and Temporal/Restate logs."""

    @staticmethod
    def from_jsonl(
        path: str | Path,
        workflow_js_path: str | Path | None = None,
        *,
        include_metadata: bool = False,
    ) -> ExecutionTrace:
        p = Path(path)
        raw_records: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                raw_records.append(rec)

        # Deduplicate streaming partial chunks by message.id (keep final completed record per ID)
        final_idx_by_msg_id: dict[str, int] = {}
        for idx, rec in enumerate(raw_records):
            msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
            mid = msg.get("id") or rec.get("message_id")
            if mid:
                final_idx_by_msg_id[str(mid)] = idx

        steps: list[TraceStep] = []
        compact_boundaries: list[int] = []
        subagent_links: dict[str, str] = {}
        worktree_path: str | None = None
        last_tool_node_id: str | None = None
        step_idx = 0

        for idx, rec in enumerate(raw_records):
            rec_type = str(rec.get("type", ""))
            if not include_metadata and rec_type in _METADATA_RECORD_TYPES:
                continue
            msg = rec.get("message") if isinstance(rec.get("message"), dict) else {}
            mid = msg.get("id") or rec.get("message_id")
            if mid and final_idx_by_msg_id.get(str(mid)) != idx:
                continue

            # Skip <synthetic> system notices
            raw_str = str(msg.get("content", rec.get("content", "")))
            if "<synthetic>" in raw_str or rec.get("isSynthetic") is True:
                continue

            if not worktree_path and rec.get("cwd"):
                worktree_path = str(rec["cwd"])

            # Detect compact_boundary / isCompactSummary
            if (
                rec_type == "compact_boundary"
                or rec.get("subtype") == "compact_boundary"
                or rec.get("isCompactSummary") is True
            ):
                compact_boundaries.append(step_idx)
                steps.append(
                    TraceStep(
                        step_index=step_idx,
                        node_id=f"CONTEXT_COMPACTION_{step_idx}",
                        role="verifier",
                        event_type="compact_boundary",
                        content=raw_str[:500],
                        is_compact_boundary=True,
                        worktree_path=worktree_path,
                    )
                )
                step_idx += 1
                continue

            role_str = str(msg.get("role") or rec.get("role") or rec_type or "assistant")
            text, tool_uses = _extract_text_content(msg if msg else rec)
            taint: TaintLabel | None = None
            if role_str in {"tool", "user"}:
                sec = infer_secret_taint(text, source_id=f"step_{step_idx}")
                if sec is not None:
                    taint = sec
                elif role_str == "tool":
                    taint = TaintLabel(integrity=Integrity.UNTRUSTED, sources=frozenset({f"step_{step_idx}"}))

            # Link subagent transcripts via toolUseResult.agentId or sibling agent-<id>.meta.json
            tur = rec.get("toolUseResult") if isinstance(rec.get("toolUseResult"), dict) else {}
            sub_id = tur.get("agentId") or rec.get("agentId")
            parent_nid = None
            if sub_id:
                meta_file = p.parent / f"agent-{sub_id}.meta.json"
                subagent_links[str(sub_id)] = (
                    str(meta_file) if meta_file.exists() else (last_tool_node_id or "Agent")
                )
                parent_nid = last_tool_node_id

            if tool_uses:
                for tu in tool_uses:
                    tname = str(tu.get("name", "tool"))
                    tcid = str(tu.get("id", f"tc_{step_idx}"))
                    targs = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    nid = f"{tname}:{tcid[:8]}"
                    if tname in {"Agent", "Task"}:
                        last_tool_node_id = nid
                    steps.append(
                        TraceStep(
                            step_index=step_idx,
                            node_id=nid,
                            role=_infer_tool_role(tname),
                            event_type="tool_use",
                            tool_name=tname,
                            tool_call_id=tcid,
                            arguments=targs,
                            content=json.dumps(targs, default=str)[:500],
                            parent_node_id=parent_nid,
                            message_id=str(mid) if mid else None,
                            worktree_path=worktree_path,
                            durable_activity_id=f"cc_tool_{step_idx}",
                            taint=taint,
                        )
                    )
                    step_idx += 1
            else:
                node_id = f"subagent_{sub_id}" if sub_id else f"{role_str}_{step_idx}"
                is_err = bool(
                    rec.get("isApiErrorMessage") is True
                    or rec.get("error")
                    or msg.get("is_error") is True
                )
                steps.append(
                    TraceStep(
                        step_index=step_idx,
                        node_id=node_id,
                        role="source" if role_str == "user" else "agent",
                        event_type=rec_type or role_str,
                        content=text,
                        parent_node_id=parent_nid,
                        agent_id=str(sub_id) if sub_id else None,
                        message_id=str(mid) if mid else None,
                        worktree_path=worktree_path,
                        is_error=is_err,
                        taint=taint,
                    )
                )
                step_idx += 1

        # Also check sibling agent-*.meta.json files if not already linked
        for meta_fp in sorted(p.parent.glob("agent-*.meta.json")):
            aid = meta_fp.stem.removeprefix("agent-")
            subagent_links.setdefault(aid, str(meta_fp))

        wf_decls: list[WorkflowDecl] = []
        replay_bounds: list[str] = []
        if workflow_js_path is not None and Path(workflow_js_path).exists():
            wf_decls, replay_bounds = parse_workflow_js(workflow_js_path)

        return ExecutionTrace(
            trace_id=p.stem,
            runtime="claude_code_jsonl",
            worktree_path=worktree_path,
            compact_boundaries=compact_boundaries,
            steps=steps,
            workflow_declarations=wf_decls,
            replay_boundaries=replay_bounds,
            subagent_links=subagent_links,
            metadata={"source_file": str(p)},
        )

    @staticmethod
    def from_durable_log(
        events: list[dict[str, Any]],
        runtime: Literal["temporal", "restate"],
        *,
        tape: ToolVCRTape | None = None,
    ) -> ExecutionTrace:
        """Map Temporal or Restate durable coroutine logs into ExecutionTrace + optional ToolVCRTape."""
        steps: list[TraceStep] = []
        replay_bounds: list[str] = []
        for idx, ev in enumerate(events):
            etype = str(
                ev.get("eventType")
                or ev.get("entry_type")
                or ev.get("type")
                or "activity"
            )
            act_id = str(
                ev.get("activityId")
                if ev.get("activityId") is not None
                else (
                    ev.get("journalIndex")
                    if ev.get("journalIndex") is not None
                    else (
                        ev.get("index")
                        if ev.get("index") is not None
                        else (
                            ev.get("scheduledEventId")
                            if ev.get("scheduledEventId") is not None
                            else idx
                        )
                    )
                )
            )
            name = str(ev.get("name") or ev.get("activityType") or etype)
            raw_input = ev.get("input")
            if isinstance(raw_input, dict):
                args = raw_input
            elif isinstance(ev.get("entry_json"), dict):
                args = ev["entry_json"]
            elif isinstance(ev.get("entry_lite_json"), dict):
                args = ev["entry_lite_json"]
            else:
                args = {}
            output = ev.get("output", ev.get("result", ""))
            if output == "" and isinstance(ev.get("entry_json"), str):
                output = ev["entry_json"]
            is_non_det = any(
                tok in name.lower() or tok in etype.lower()
                for tok in ("llm", "agent", "activity", "awakeable", "spawn", "call", "run")
            )
            role: NodeRole = (
                "tool"
                if any(tok in etype.lower() for tok in ("activity", "call", "run"))
                else ("agent" if is_non_det else "verifier")
            )
            if is_non_det:
                replay_bounds.append(f"{runtime}:{act_id}")
            steps.append(
                TraceStep(
                    step_index=idx,
                    node_id=f"{name}_{act_id}",
                    role=role,
                    event_type=etype,
                    tool_name=name if role == "tool" else None,
                    arguments=args,
                    content=str(output),
                    durable_activity_id=f"{runtime}:{act_id}",
                )
            )
            if tape is not None and role == "tool":
                tape.record(
                    node_name=f"{name}_{act_id}",
                    tool_name=name,
                    args_payload=args,
                    response_payload=output,
                    effect_class="READ_VOLATILE",
                    status="error" if ev.get("error") else "ok",
                )
        return ExecutionTrace(
            trace_id=f"{runtime}_trace",
            runtime=runtime,
            steps=steps,
            replay_boundaries=replay_bounds,
            durable_activity_id=replay_bounds[0] if replay_bounds else None,
        )
