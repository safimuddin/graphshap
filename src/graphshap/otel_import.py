"""Zero-dependency OpenTelemetry GenAI (gen_ai.*), Langfuse, LangSmith & OpenInference importer."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from graphshap.models import IDGEdge, TraceEvent
from graphshap.tokens import TokenUsage, payload_byte_size
from graphshap.vcr import ToolVCRTape

_ROLE_SUFFIX_RE = re.compile(r"\s*\(.*?\)\s*$")
SpanKind = Literal["agent", "llm", "tool", "other"]


class PublicTraceRecord(BaseModel):
    """Normalized record from Who&When, Who&When Pro, or TRAIL/TriageBench datasets."""

    dataset: Literal["who_and_when", "whowhen_pro", "triage_bench"]
    evaluation_mode: Literal["single_error", "multi_error"]
    record_id: str
    question: str = ""
    groundtruth: str = ""
    is_corrected: bool | None = None
    mistake_agent: str | None = None
    mistake_step: int | None = None
    mistake_agents: list[str] = Field(default_factory=list)
    mistake_steps: list[int] = Field(default_factory=list)
    mistake_reason: str = ""
    level: str | None = None
    modality: str | None = None
    benchmark: str | None = None
    framework: str | None = None
    mode: str | None = None
    trace_events: list[TraceEvent] = Field(default_factory=list)
    idg_edges: list[IDGEdge] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PublicTraceLoadResult(BaseModel):
    """Collection of normalized public benchmark traces with metadata."""

    dataset: Literal["who_and_when", "whowhen_pro", "triage_bench"]
    evaluation_mode: Literal["single_error", "multi_error"]
    records: list[PublicTraceRecord] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)


@dataclass
class NormalizedSpan:
    span_id: str
    parent_span_id: str | None
    trace_id: str
    name: str
    kind: SpanKind
    start_ns: int = 0
    end_ns: int = 0
    tool_name: str | None = None
    tool_call_id: str | None = None
    input_payload: Any = None
    output_payload: Any = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    error_type: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    is_root: bool = False

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_ns - self.start_ns) / 1_000_000.0)


@dataclass
class OTelImportResult:
    source_format: str
    spans: list[NormalizedSpan]
    trace_events: list[TraceEvent]
    idg_edges: list[IDGEdge]
    total_usage: TokenUsage
    missing_payload_warnings: list[str] = field(default_factory=list)
    tool_tape_entries: int = 0
    input_includes_cache_anomaly: bool = False
    anchor_nodes: list[str] = field(default_factory=list)
    anchor_scores: dict[str, float] = field(default_factory=dict)
    runtime_warnings: list[str] = field(default_factory=list)


def _decode_otel_value(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    if "stringValue" in val:
        return val["stringValue"]
    if "intValue" in val:
        try:
            return int(val["intValue"])
        except (TypeError, ValueError):
            return val["intValue"]
    if "doubleValue" in val:
        return float(val["doubleValue"])
    if "boolValue" in val:
        return bool(val["boolValue"])
    if "arrayValue" in val:
        return [_decode_otel_value(v) for v in val["arrayValue"].get("values", [])]
    if "kvlistValue" in val:
        return {
            item["key"]: _decode_otel_value(item.get("value"))
            for item in val["kvlistValue"].get("values", [])
            if isinstance(item, dict) and "key" in item
        }
    if "bytesValue" in val:
        return val["bytesValue"]
    return val


def _decode_otel_id(raw: Any) -> str:
    if not raw:
        return ""
    s = str(raw)
    if all(c in "0123456789abcdefABCDEF" for c in s):
        return s.lower()
    try:
        return base64.b64decode(s).hex()
    except Exception:
        return s


def _attrs_dict(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return raw_attrs
    if isinstance(raw_attrs, list):
        return {
            str(a["key"]): _decode_otel_value(a.get("value"))
            for a in raw_attrs
            if isinstance(a, dict) and "key" in a
        }
    return {}


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _classify_span(name: str, attrs: dict[str, Any]) -> SpanKind:
    op = str(attrs.get("gen_ai.operation.name", "")).lower()
    oi = str(attrs.get("openinference.span.kind", "")).upper()
    low = name.lower()
    # Claude Code native OTel span taxonomy
    if low in {"claude_code.tool", "claude_code.tool.execution", "claude_code.tool.blocked_on_user"}:
        return "tool"
    if low == "claude_code.llm_request":
        return "llm"
    if low in {"claude_code.interaction", "claude_code.hook"}:
        return "agent"
    if op == "execute_tool" or oi == "TOOL" or "gen_ai.tool.name" in attrs:
        return "tool"
    if op in {"chat", "text_completion", "generate_content"} or oi == "LLM":
        return "llm"
    if op == "invoke_agent" or oi == "AGENT":
        return "agent"
    if "tool" in low:
        return "tool"
    if "llm" in low or "chat" in low:
        return "llm"
    return "other"


def _extract_messages(attrs: dict[str, Any], direction: Literal["in", "out"]) -> Any:
    if direction == "in":
        for key in ("gen_ai.input.messages", "gen_ai.prompt", "input.value"):
            if key in attrs and attrs[key] is not None:
                return attrs[key]
        # OpenLLMetry indexed convention: gen_ai.prompt.{i}.content
        indexed = sorted(
            (k, v) for k, v in attrs.items() if k.startswith("gen_ai.prompt.") and k.endswith(".content")
        )
        if indexed:
            return [v for _, v in indexed]
        oi = sorted(
            (k, v) for k, v in attrs.items() if k.startswith("llm.input_messages.") and k.endswith(".content")
        )
        if oi:
            return [v for _, v in oi]
        return None
    for key in ("gen_ai.output.messages", "gen_ai.completion", "output.value"):
        if key in attrs and attrs[key] is not None:
            return attrs[key]
    indexed = sorted(
        (k, v) for k, v in attrs.items() if k.startswith("gen_ai.completion.") and k.endswith(".content")
    )
    if indexed:
        return [v for _, v in indexed]
    return None


def _normalize_otel_span(span: dict[str, Any]) -> NormalizedSpan:
    attrs = _attrs_dict(span.get("attributes"))
    name = str(span.get("name", "span"))
    kind = _classify_span(name, attrs)

    in_tok = _safe_int(
        attrs.get("gen_ai.usage.input_tokens")
        if "gen_ai.usage.input_tokens" in attrs
        else attrs.get("gen_ai.usage.prompt_tokens")
    )
    out_tok = _safe_int(
        attrs.get("gen_ai.usage.output_tokens")
        if "gen_ai.usage.output_tokens" in attrs
        else attrs.get("gen_ai.usage.completion_tokens")
    )
    cache_read = _safe_int(
        attrs.get("gen_ai.usage.cache_read.input_tokens")
        if "gen_ai.usage.cache_read.input_tokens" in attrs
        else attrs.get("llm.token_count.prompt_details.cache_read")
    )
    cache_create = _safe_int(
        attrs.get("gen_ai.usage.cache_creation.input_tokens")
        if "gen_ai.usage.cache_creation.input_tokens" in attrs
        else attrs.get("gen_ai.usage.cache_write.input_tokens")
    )
    reasoning = _safe_int(attrs.get("gen_ai.usage.reasoning.output_tokens"))

    if kind == "tool":
        inp = attrs.get("gen_ai.tool.call.arguments", attrs.get("input.value"))
        out = attrs.get("gen_ai.tool.call.result", attrs.get("output.value"))
    else:
        inp = _extract_messages(attrs, "in")
        out = _extract_messages(attrs, "out")

    # Lazy OTEL_LOG_RAW_API_BODIES body_ref file pointer support (keeps memory flat)
    if inp is None and "body_ref" in attrs:
        inp = {"$body_ref": str(attrs["body_ref"])}
    if out is None and "output_body_ref" in attrs:
        out = {"$body_ref": str(attrs["output_body_ref"])}

    start_ns = _safe_int(span.get("startTimeUnixNano", span.get("start_time", 0)))
    end_ns = _safe_int(span.get("endTimeUnixNano", span.get("end_time", start_ns)))
    error_type = attrs.get("error.type")

    provider_raw = str(attrs.get("gen_ai.provider.name") or attrs.get("gen_ai.system") or "").strip().lower()
    provider: str | None = provider_raw or None
    input_includes_cache: bool | None = None
    if "anthropic" in provider_raw:
        # Anthropic input_tokens EXCLUDES cache_read_input_tokens & cache_creation_input_tokens
        provider = "anthropic"
        input_includes_cache = False
    elif "openai" in provider_raw:
        # OpenAI prompt_tokens/input_tokens INCLUDES cached_tokens
        provider = "openai"
        input_includes_cache = True

    parent_id = _decode_otel_id(span.get("parentSpanId", span.get("parent_id", ""))) or None
    return NormalizedSpan(
        span_id=_decode_otel_id(span.get("spanId", span.get("context", {}).get("span_id", ""))),
        parent_span_id=parent_id,
        trace_id=_decode_otel_id(span.get("traceId", span.get("context", {}).get("trace_id", ""))),
        name=name,
        kind=kind,
        start_ns=start_ns,
        end_ns=end_ns,
        tool_name=str(attrs["gen_ai.tool.name"]) if "gen_ai.tool.name" in attrs else None,
        tool_call_id=str(attrs["gen_ai.tool.call.id"]) if "gen_ai.tool.call.id" in attrs else None,
        input_payload=inp,
        output_payload=out,
        usage=TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_create,
            reasoning_tokens=reasoning,
            source="provider_usage",
            input_includes_cache=input_includes_cache,
            provider=provider,
        ),
        error_type=str(error_type) if error_type else None,
        attributes=attrs,
        is_root=(parent_id is None),
    )


def _normalize_langfuse_observation(obs: dict[str, Any]) -> NormalizedSpan:
    obs_type = str(obs.get("type", "SPAN")).upper()
    kind: SpanKind = "llm" if obs_type == "GENERATION" else ("tool" if "tool" in str(obs.get("name", "")).lower() else "agent")
    details = obs.get("usageDetails") if isinstance(obs.get("usageDetails"), dict) else (
        obs.get("usage") if isinstance(obs.get("usage"), dict) else {}
    )
    # Langfuse v2 usageDetails keys are DISJOINT buckets: never add/subtract cache_read from input
    parent_id = str(obs["parentObservationId"]) if obs.get("parentObservationId") else None
    is_root = (obs.get("isRootObservation") is True) or (
        "isRootObservation" not in obs and parent_id is None
    )
    return NormalizedSpan(
        span_id=str(obs.get("id", "")),
        parent_span_id=parent_id,
        trace_id=str(obs.get("traceId", "")),
        name=str(obs.get("name", "observation")),
        kind=kind,
        input_payload=obs.get("input"),
        output_payload=obs.get("output"),
        usage=TokenUsage(
            input_tokens=_safe_int(details.get("input", details.get("promptTokens"))),
            output_tokens=_safe_int(details.get("output", details.get("completionTokens"))),
            cache_read_tokens=_safe_int(details.get("cache_read_input_tokens")),
            cache_creation_tokens=_safe_int(details.get("cache_creation_input_tokens")),
            reasoning_tokens=_safe_int(details.get("reasoning_output_tokens")),
            source="provider_usage",
            input_includes_cache=False,
            provider="langfuse",
        ),
        error_type=str(obs["level"]) if str(obs.get("level", "")).upper() == "ERROR" else None,
        attributes=obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {},
        is_root=is_root,
    )


def _normalize_langsmith_run(run: dict[str, Any]) -> NormalizedSpan:
    rtype = str(run.get("run_type") or "chain").lower()
    kind: SpanKind = "llm" if rtype == "llm" else ("tool" if rtype == "tool" else "agent")
    in_det = run.get("input_token_details") if isinstance(run.get("input_token_details"), dict) else {}
    out_det = run.get("output_token_details") if isinstance(run.get("output_token_details"), dict) else {}
    parent_id = str(run["parent_run_id"]) if run.get("parent_run_id") else None
    # LangSmith v2_beta bulk exports frequently omit or null `inputs` / `outputs` JSON blobs
    raw_in = run.get("inputs") if isinstance(run, dict) else None
    raw_out = run.get("outputs") if isinstance(run, dict) else None
    return NormalizedSpan(
        span_id=str(run.get("id", "")),
        parent_span_id=parent_id,
        trace_id=str(run.get("trace_id", "")),
        name=str(run.get("name") or "run"),
        kind=kind,
        tool_name=str(run.get("name")) if (kind == "tool" and run.get("name")) else None,
        input_payload=raw_in,
        output_payload=raw_out,
        usage=TokenUsage(
            input_tokens=_safe_int(run.get("prompt_tokens")),
            output_tokens=_safe_int(run.get("completion_tokens")),
            cache_read_tokens=_safe_int(in_det.get("cache_read")),
            cache_creation_tokens=_safe_int(in_det.get("cache_creation")),
            reasoning_tokens=_safe_int(out_det.get("reasoning")),
            source="provider_usage",
            provider="langsmith",
        ),
        error_type="error" if run.get("error") else None,
        attributes={},
        is_root=(parent_id is None),
    )


def parse_trace_export(data: Any) -> tuple[str, list[NormalizedSpan]]:
    """Detect and normalize OTLP/JSON, flat span arrays, Langfuse, LangSmith, or OpenInference exports."""
    if isinstance(data, dict) and "resourceSpans" in data:
        spans: list[NormalizedSpan] = []
        for rs in data.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    spans.append(_normalize_otel_span(sp))
        return "otlp_json", spans

    if isinstance(data, dict) and "observations" in data:
        return "langfuse", [_normalize_langfuse_observation(o) for o in data["observations"]]

    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and "run_type" in first:
            return "langsmith", [_normalize_langsmith_run(r) for r in data]
        if isinstance(first, dict) and "parentObservationId" in first:
            return "langfuse", [_normalize_langfuse_observation(o) for o in data]
        if isinstance(first, dict) and "resourceSpans" in first:
            spans = []
            for doc in data:
                for rs in doc.get("resourceSpans", []):
                    for ss in rs.get("scopeSpans", []):
                        for sp in ss.get("spans", []):
                            spans.append(_normalize_otel_span(sp))
            return "otlp_jsonl", spans
        return "flat_spans", [_normalize_otel_span(s) for s in data if isinstance(s, dict)]

    raise ValueError("Unsupported trace export format. Expected OTLP/JSON, JSONL, Langfuse, or LangSmith JSON.")


def import_traces(
    data: Any,
    *,
    tape: ToolVCRTape | None = None,
) -> OTelImportResult:
    """Import observational spans into TraceEvents, IDGEdges, token summaries, and optional ToolVCRTape.

    Note: Imported traces are observational only — counterfactual Shapley replays require pairing
    with a runnable GraphAdapter (plus recorded ToolVCRTape for side-effect-free execution).
    """
    if isinstance(data, (str, Path)):
        p = Path(data)
        if p.exists() and p.is_file():
            return import_trace_file(p, tape=tape)
    fmt, spans = parse_trace_export(data)
    spans.sort(key=lambda s: s.start_ns)

    by_id = {s.span_id: s for s in spans if s.span_id}
    trace_events: list[TraceEvent] = []
    idg_edges: list[IDGEdge] = []
    warnings: list[str] = []
    runtime_warnings: list[str] = []
    anchor_nodes: list[str] = []
    anchor_scores: dict[str, float] = {}
    tape_count = 0
    in_sum = out_sum = cr_sum = cc_sum = rs_sum = 0
    cache_anomaly = False

    # Warn if OTel batch schedule delay is too high for short CI runs
    bsp_delay = os.environ.get("OTEL_BSP_SCHEDULE_DELAY")
    if bsp_delay is not None:
        try:
            if int(bsp_delay) > 2000:
                runtime_warnings.append(
                    f"OTEL_BSP_SCHEDULE_DELAY={bsp_delay}ms > 2000ms; short CI runs may exit before spans flush."
                )
        except ValueError:
            pass

    verifier_exec_parents = {
        sp.span_id: sp
        for sp in spans
        if sp.span_id and (
            sp.name == "claude_code.tool.execution"
            or any(
                tok in str(sp.input_payload or "").lower() or tok in str(sp.tool_name or "").lower()
                for tok in ("pytest", "tsc", "ruff", "mypy", "cargo test")
            )
        )
    }

    for idx, sp in enumerate(spans):
        if sp.kind in {"llm", "tool"} and sp.input_payload is None and sp.output_payload is None:
            warnings.append(
                f"MissingPayloadDiagnostic: span '{sp.name}' ({sp.span_id}) has no content payload "
                "(enable OTel gen_ai content capture to populate IDG/VCR)."
            )

        if (
            sp.usage.input_includes_cache is not False
            and sp.usage.cache_read_tokens + sp.usage.cache_creation_tokens > sp.usage.input_tokens
        ):
            cache_anomaly = True

        in_sum += sp.usage.input_tokens
        out_sum += sp.usage.output_tokens
        cr_sum += sp.usage.cache_read_tokens
        cc_sum += sp.usage.cache_creation_tokens
        rs_sum += sp.usage.reasoning_tokens

        node_label = sp.tool_name or sp.name
        pbytes = payload_byte_size(sp.output_payload)
        trace_events.append(
            TraceEvent(
                step_index=idx,
                example_index=0,
                node_name=node_label,
                keys_read=["input"] if sp.input_payload is not None else [],
                keys_written=["output"] if sp.output_payload is not None else [],
                output_preview=str(sp.output_payload)[:180] if sp.output_payload is not None else "",
                payload_bytes=pbytes,
                payload_tokens=sp.usage.output_tokens,
                token_source=sp.usage.source,
                input_tokens=sp.usage.input_tokens,
                output_tokens=sp.usage.output_tokens,
                cache_read_tokens=sp.usage.cache_read_tokens,
                cache_creation_tokens=sp.usage.cache_creation_tokens,
                reasoning_tokens=sp.usage.reasoning_tokens,
                duration_ms=sp.duration_ms,
            )
        )

        # Link parent -> child spans as IDG structural dataflow edges
        if sp.parent_span_id and sp.parent_span_id in by_id:
            parent = by_id[sp.parent_span_id]
            idg_edges.append(
                IDGEdge(
                    source=parent.tool_name or parent.name,
                    target=node_label,
                    shared_keys=[sp.tool_call_id or "span_handoff"],
                    payload_chars=pbytes,
                    is_active_dataflow=True,
                )
            )

        # W3C TRACEPARENT stitching: child spans sharing trace_id & parent_span_id under tool.execution -> anchor nodes
        if sp.parent_span_id and sp.parent_span_id in verifier_exec_parents:
            par = verifier_exec_parents[sp.parent_span_id]
            if par.trace_id == sp.trace_id:
                anc_id = sp.tool_name or sp.name
                anchor_nodes.append(anc_id)
                exit_code = sp.attributes.get("process.exit.code", sp.attributes.get("exit_code"))
                if exit_code is not None:
                    anchor_scores[anc_id] = 1.0 if _safe_int(exit_code) == 0 else 0.0
                elif sp.error_type or str(sp.attributes.get("status", "")).lower() in {"fail", "error"}:
                    anchor_scores[anc_id] = 0.0
                else:
                    anchor_scores[anc_id] = 1.0

        # Only record execute_tool spans into VCR tape (NEVER stochastic LLM chat spans!)
        if tape is not None and sp.kind == "tool":
            parent_name = (
                (by_id[sp.parent_span_id].name if sp.parent_span_id in by_id else "imported_agent")
                if sp.parent_span_id
                else "imported_agent"
            )
            tape.record(
                node_name=parent_name,
                tool_name=sp.tool_name or sp.name,
                args_payload=sp.input_payload,
                response_payload=sp.output_payload,
                effect_class="READ_VOLATILE",
                status="error" if sp.error_type else "ok",
                exception_type=sp.error_type,
                latency_ms=sp.duration_ms,
            )
            tape_count += 1

    return OTelImportResult(
        source_format=fmt,
        spans=spans,
        trace_events=trace_events,
        idg_edges=idg_edges,
        total_usage=TokenUsage(
            input_tokens=in_sum,
            output_tokens=out_sum,
            cache_read_tokens=cr_sum,
            cache_creation_tokens=cc_sum,
            reasoning_tokens=rs_sum,
            source="provider_usage",
        ),
        missing_payload_warnings=warnings,
        tool_tape_entries=tape_count,
        input_includes_cache_anomaly=cache_anomaly,
        anchor_nodes=anchor_nodes,
        anchor_scores=anchor_scores,
        runtime_warnings=runtime_warnings,
    )


def import_trace_file(
    path: str | Path,
    *,
    tape: ToolVCRTape | None = None,
) -> OTelImportResult:
    """Load an OTLP JSON, JSONL, Langfuse, or LangSmith export file from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if p.suffix.lower() == ".jsonl":
        docs = [json.loads(line) for line in text.splitlines() if line.strip()]
        return import_traces(docs, tape=tape)
    return import_traces(json.loads(text), tape=tape)


def _normalize_agent_role(role: str) -> str:
    """Strip Hand-Crafted parenthetical suffixes like 'Orchestrator (-> WebSurfer)'."""
    return _ROLE_SUFFIX_RE.sub("", str(role)).strip() or str(role).strip() or "unknown_agent"


def _parse_step_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return None


def _build_chain_events_and_edges(
    steps: list[dict[str, Any]],
) -> tuple[list[TraceEvent], list[IDGEdge]]:
    events: list[TraceEvent] = []
    edges: list[IDGEdge] = []
    prev_agent: str | None = None
    for idx, item in enumerate(steps):
        if not isinstance(item, dict):
            continue
        raw_agent = item.get("agent") or item.get("name") or item.get("role") or "unknown_agent"
        agent_id = _normalize_agent_role(str(raw_agent))
        content = item.get("content", item.get("message", item.get("output", "")))
        pbytes = payload_byte_size(content)
        events.append(
            TraceEvent(
                step_index=idx,
                example_index=0,
                node_name=agent_id,
                keys_read=["history"] if prev_agent else [],
                keys_written=["content"],
                key_bytes={"content": pbytes},
                key_samples={"content": str(content)[:512]},
                output_preview=str(content)[:180],
                payload_bytes=pbytes,
            )
        )
        if prev_agent is not None and prev_agent != agent_id:
            edges.append(
                IDGEdge(
                    source=prev_agent,
                    target=agent_id,
                    shared_keys=["history"],
                    key_bytes={"history": pbytes},
                    payload_chars=pbytes,
                    is_active_dataflow=True,
                )
            )
        prev_agent = agent_id
    return events, edges


def _iter_json_records(path_or_dir: str | Path) -> list[tuple[Path, Any]]:
    p = Path(path_or_dir)
    if p.is_dir():
        files = sorted(list(p.rglob("*.json")) + list(p.rglob("*.jsonl")))
    else:
        files = [p]
    out: list[tuple[Path, Any]] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if fp.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    out.append((fp, json.loads(line)))
        else:
            out.append((fp, json.loads(text)))
    return out


def import_who_and_when(path_or_dir: str | Path) -> PublicTraceLoadResult:
    """Load HuggingFace `Kevin355/Who_and_When` traces (Algorithm-Generated + Hand-Crafted).

    Handles stringified `mistake_step` ints and strips parenthetical role handoffs when `agent`
    is absent (e.g. `'Orchestrator (-> WebSurfer)'` -> `'Orchestrator'`).
    """
    records: list[PublicTraceRecord] = []
    skipped: list[str] = []
    for fp, doc in _iter_json_records(path_or_dir):
        items = doc if isinstance(doc, list) else [doc]
        for idx, obj in enumerate(items):
            if not isinstance(obj, dict) or not isinstance(obj.get("history"), list):
                skipped.append(f"{fp.name}[{idx}]")
                continue
            events, edges = _build_chain_events_and_edges(obj["history"])
            m_agent = str(obj["mistake_agent"]).strip() if obj.get("mistake_agent") is not None else None
            if m_agent:
                m_agent = _normalize_agent_role(m_agent)
            m_step = _parse_step_int(obj.get("mistake_step"))
            rec_id = str(obj.get("question_ID") or f"{fp.stem}_{idx}")
            records.append(
                PublicTraceRecord(
                    dataset="who_and_when",
                    evaluation_mode="single_error",
                    record_id=rec_id,
                    question=str(obj.get("question", "")),
                    groundtruth=str(obj.get("groundtruth", "")),
                    is_corrected=bool(obj["is_corrected"]) if "is_corrected" in obj and obj["is_corrected"] is not None else None,
                    mistake_agent=m_agent,
                    mistake_step=m_step,
                    mistake_agents=[m_agent] if m_agent else [],
                    mistake_steps=[m_step] if m_step is not None else [],
                    mistake_reason=str(obj.get("mistake_reason", "")),
                    level=str(obj["level"]) if obj.get("level") is not None else None,
                    trace_events=events,
                    idg_edges=edges,
                    metadata={"source_file": str(fp)},
                )
            )
    return PublicTraceLoadResult(
        dataset="who_and_when",
        evaluation_mode="single_error",
        records=records,
        skipped_files=skipped,
    )


def import_whowhen_pro(path_or_dir: str | Path) -> PublicTraceLoadResult:
    """Load `ag2ai/whowhen_pro` / `Leoxx/whowhen_pro` traces across modality/benchmark/framework paths.

    Parses `data_release/{text,image,video}/<benchmark>/<framework>/<mode>__<task>__<timestamp>.json`.
    """
    records: list[PublicTraceRecord] = []
    skipped: list[str] = []
    for fp, doc in _iter_json_records(path_or_dir):
        if not isinstance(doc, dict) or not isinstance(doc.get("trajectory"), list):
            skipped.append(str(fp))
            continue
        parts = fp.parts
        modality = benchmark = framework = None
        if "data_release" in parts:
            di = parts.index("data_release")
            if di + 3 < len(parts):
                modality, benchmark, framework = parts[di + 1], parts[di + 2], parts[di + 3]

        stem_parts = fp.stem.split("__")
        fn_mode = stem_parts[0] if len(stem_parts) >= 3 else None
        fn_task = stem_parts[1] if len(stem_parts) >= 3 else fp.stem
        fn_ts = stem_parts[2] if len(stem_parts) >= 3 else None

        labels = doc.get("labels") if isinstance(doc.get("labels"), dict) else {}
        events, edges = _build_chain_events_and_edges(doc["trajectory"])
        m_agent = labels.get("agent")
        m_agent_norm = _normalize_agent_role(str(m_agent)) if m_agent is not None else None
        m_step = _parse_step_int(labels.get("step"))
        records.append(
            PublicTraceRecord(
                dataset="whowhen_pro",
                evaluation_mode="single_error",
                record_id=f"{fn_task}__{fn_ts}" if fn_ts else fn_task,
                question=str(doc.get("task", doc.get("question", ""))),
                groundtruth=str(doc.get("groundtruth", "")),
                mistake_agent=m_agent_norm,
                mistake_step=m_step,
                mistake_agents=[m_agent_norm] if m_agent_norm else [],
                mistake_steps=[m_step] if m_step is not None else [],
                mistake_reason=str(labels.get("reason", "")),
                modality=modality,
                benchmark=benchmark,
                framework=framework,
                mode=str(labels.get("mode") or fn_mode or ""),
                trace_events=events,
                idg_edges=edges,
                metadata={"source_file": str(fp), "timestamp": fn_ts},
            )
        )
    return PublicTraceLoadResult(
        dataset="whowhen_pro",
        evaluation_mode="single_error",
        records=records,
        skipped_files=skipped,
    )


def import_triage_bench(path_or_dir: str | Path) -> PublicTraceLoadResult:
    """Load `jimmywang585/triage-bench` / TRAIL OTel spans preserving multi-error labels separately."""
    records: list[PublicTraceRecord] = []
    skipped: list[str] = []
    for fp, doc in _iter_json_records(path_or_dir):
        items = doc if isinstance(doc, list) else [doc]
        for idx, obj in enumerate(items):
            if not isinstance(obj, dict):
                skipped.append(f"{fp.name}[{idx}]")
                continue
            raw_traces = obj.get("spans") or obj.get("trace") or obj.get("resourceSpans")
            if raw_traces is None and "history" not in obj:
                skipped.append(f"{fp.name}[{idx}]")
                continue
            if "resourceSpans" in obj or (isinstance(raw_traces, list) and raw_traces and isinstance(raw_traces[0], dict) and ("spanId" in raw_traces[0] or "attributes" in raw_traces[0])):
                res = import_traces(obj if "resourceSpans" in obj else raw_traces)
                events, edges = res.trace_events, res.idg_edges
            else:
                seq = obj.get("history") if isinstance(obj.get("history"), list) else (raw_traces if isinstance(raw_traces, list) else [])
                events, edges = _build_chain_events_and_edges(seq)

            raw_labels = obj.get("errors") or obj.get("labels") or []
            agents: list[str] = []
            steps: list[int] = []
            cats: list[str] = []
            if isinstance(raw_labels, list):
                for lb in raw_labels:
                    if isinstance(lb, dict):
                        if lb.get("agent") is not None:
                            agents.append(_normalize_agent_role(str(lb["agent"])))
                        st_i = _parse_step_int(lb.get("step"))
                        if st_i is not None:
                            steps.append(st_i)
                        if lb.get("category") is not None:
                            cats.append(str(lb["category"]))
            elif isinstance(obj.get("mistake_agents"), list):
                agents = [_normalize_agent_role(str(a)) for a in obj["mistake_agents"]]
            if not steps and isinstance(obj.get("mistake_steps"), list):
                steps = [x for x in (_parse_step_int(s) for s in obj["mistake_steps"]) if x is not None]

            records.append(
                PublicTraceRecord(
                    dataset="triage_bench",
                    evaluation_mode="multi_error",
                    record_id=str(obj.get("trace_id") or obj.get("id") or f"{fp.stem}_{idx}"),
                    question=str(obj.get("query", obj.get("question", ""))),
                    mistake_agent=agents[0] if agents else None,
                    mistake_step=steps[0] if steps else None,
                    mistake_agents=agents,
                    mistake_steps=steps,
                    trace_events=events,
                    idg_edges=edges,
                    metadata={"source_file": str(fp), "error_categories": cats},
                )
            )
    return PublicTraceLoadResult(
        dataset="triage_bench",
        evaluation_mode="multi_error",
        records=records,
        skipped_files=skipped,
    )


def score_public_trace_predictions(
    records: list[PublicTraceRecord],
    predictions: dict[str, list[str]],
) -> dict[str, dict[str, float]]:
    """Score ranked agent predictions separately for single-error Who&When vs multi-error TRAIL/TriageBench."""
    buckets: dict[str, list[tuple[int, bool, bool]]] = {"single_error": [], "multi_error": []}
    for rec in records:
        ranked = [_normalize_agent_role(p) for p in predictions.get(rec.record_id, [])]
        truth = set(rec.mistake_agents) if rec.mistake_agents else ({rec.mistake_agent} if rec.mistake_agent else set())
        if not truth:
            continue
        top1 = bool(ranked) and (ranked[0] in truth)
        top3 = any(p in truth for p in ranked[:3])
        best_rank = 0
        for r_idx, p in enumerate(ranked, start=1):
            if p in truth:
                best_rank = r_idx
                break
        buckets[rec.evaluation_mode].append((best_rank, top1, top3))

    out: dict[str, dict[str, float]] = {}
    for mode, rows in buckets.items():
        if not rows:
            continue
        n = len(rows)
        out[mode] = {
            "count": float(n),
            "top1": round(sum(1 for _, t1, _ in rows if t1) / n, 4),
            "top3": round(sum(1 for _, _, t3 in rows if t3) / n, 4),
            "mrr": round(sum((1.0 / r if r > 0 else 0.0) for r, _, _ in rows) / n, 4),
        }
    return out
