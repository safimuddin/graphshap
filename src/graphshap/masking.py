"""Thread-safe LangGraph instrumentation, recursive read tracking, schema-safe masking, and divergence capture."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Annotated, Any, Literal, get_args, get_origin, get_type_hints
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.errors import GraphBubbleUp, GraphInterrupt, GraphRecursionError
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Overwrite, Send
from pydantic import BaseModel

from graphshap.models import TopologyEdge, TraceEvent
from graphshap.sanitize import RefEntry, make_pointer_stub, stub_messages_in_place
from graphshap.tokens import (
    DefaultTokenCounter,
    PricingModel,
    TokenUsage,
    _extract_single_message_usage,
    extract_llm_token_usage,
    payload_byte_size,
)
from graphshap.vcr import (
    reset_active_invocation_key,
    reset_active_tool_call_occ,
    set_active_invocation_key,
    set_active_tool_call_occ,
)


class _NodeUsageCallback(BaseCallbackHandler):
    """Captures real provider TokenUsage from on_llm_end even when nodes return plain strings."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.cache_creation_tokens = 0
        self.reasoning_tokens = 0
        self.calls = 0
        self._lock = threading.Lock()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        gens = getattr(response, "generations", None) or []
        found_usage = False
        for batch in gens:
            for gen in batch:
                msg = getattr(gen, "message", None)
                usage = _extract_single_message_usage(msg) if msg is not None else None
                if usage is not None:
                    with self._lock:
                        self.input_tokens += usage.input_tokens
                        self.output_tokens += usage.output_tokens
                        self.cache_read_tokens += usage.cache_read_tokens
                        self.cache_creation_tokens += usage.cache_creation_tokens
                        self.reasoning_tokens += usage.reasoning_tokens
                        self.calls += 1
                    found_usage = True
        if not found_usage:
            llm_out = getattr(response, "llm_output", None)
            if isinstance(llm_out, dict):
                tu = llm_out.get("token_usage") or llm_out.get("usage")
                if isinstance(tu, dict):
                    inp = tu.get("prompt_tokens", tu.get("input_tokens", 0))
                    out = tu.get("completion_tokens", tu.get("output_tokens", 0))
                    if isinstance(inp, int) and not isinstance(inp, bool) and isinstance(out, int) and not isinstance(out, bool):
                        with self._lock:
                            self.input_tokens += inp
                            self.output_tokens += out
                            self.calls += 1

    def to_usage(self) -> TokenUsage | None:
        with self._lock:
            if self.calls == 0:
                return None
            return TokenUsage(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                cache_read_tokens=self.cache_read_tokens,
                cache_creation_tokens=self.cache_creation_tokens,
                reasoning_tokens=self.reasoning_tokens,
                source="provider_usage",
            )


def _attach_callback(config: Any, cb: BaseCallbackHandler) -> dict[str, Any]:
    """Clone RunnableConfig (including configurable) before attaching a per-invocation callback."""
    cfg = dict(config) if isinstance(config, dict) else {}
    if isinstance(cfg.get("configurable"), dict):
        cfg["configurable"] = dict(cfg["configurable"])
    if isinstance(cfg.get("metadata"), dict):
        cfg["metadata"] = dict(cfg["metadata"])
    if isinstance(cfg.get("tags"), list):
        cfg["tags"] = list(cfg["tags"])
    existing = cfg.get("callbacks")
    if existing is None:
        cfg["callbacks"] = [cb]
    elif isinstance(existing, list):
        cfg["callbacks"] = list(existing) + [cb]
    elif hasattr(existing, "copy"):
        try:
            copied = existing.copy()
            copied.add_handler(cb, inherit=True)
            cfg["callbacks"] = copied
        except Exception:
            cfg["callbacks"] = [cb]
    else:
        cfg["callbacks"] = [cb]
    return cfg


def unwrap_proxy(value: Any) -> Any:
    """Recursively unwrap TrackedState and _TrackedModelProxy before returning updates to LangGraph."""
    if isinstance(value, _TrackedModelProxy):
        return object.__getattribute__(value, "_obj")
    if isinstance(value, TrackedState):
        return {k: unwrap_proxy(v) for k, v in dict.items(value)}
    if isinstance(value, Command):
        return Command(
            graph=value.graph,
            update=unwrap_proxy(value.update),
            resume=unwrap_proxy(value.resume),
            goto=unwrap_proxy(value.goto),
        )
    if isinstance(value, Overwrite):
        return Overwrite(unwrap_proxy(value.value))
    if isinstance(value, Send):
        return Send(value.node, unwrap_proxy(value.arg))
    if isinstance(value, (BaseMessage, RemoveMessage)):
        return value
    if isinstance(value, dict):
        return {k: unwrap_proxy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unwrap_proxy(x) for x in value]
    if isinstance(value, tuple):
        return tuple(unwrap_proxy(x) for x in value)
    return value


def preassign_tool_call_indices(state: Any, messages_key: str = "messages") -> dict[str, int]:
    """Assign deterministic tool_call_id -> occ_idx from the latest AIMessage.tool_calls order."""
    if not isinstance(state, dict):
        return {}
    messages = state.get(messages_key)
    if not isinstance(messages, (list, tuple)) or not messages:
        return {}
    latest_ai = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            latest_ai = msg
            break
    if latest_ai is None:
        return {}
    per_tool_count: dict[str, int] = {}
    mapping: dict[str, int] = {}
    for tc in latest_ai.tool_calls:
        if isinstance(tc, dict):
            tname = str(tc.get("name", ""))
            tcid = tc.get("id")
        else:
            tname = str(getattr(tc, "name", ""))
            tcid = getattr(tc, "id", None)
        idx = per_tool_count.get(tname, 0)
        per_tool_count[tname] = idx + 1
        if tcid is not None:
            mapping[str(tcid)] = idx
    return mapping


def _detect_add_messages_keys(state_schema: Any) -> frozenset[str]:
    """Inspect a LangGraph state schema for Annotated[..., add_messages] reducer channels."""
    keys: set[str] = set()
    if state_schema is None:
        return frozenset()
    try:
        hints = get_type_hints(state_schema, include_extras=True)
    except Exception:
        return frozenset()
    for field_name, ann in hints.items():
        if get_origin(ann) is Annotated:
            for meta in get_args(ann)[1:]:
                mname = getattr(meta, "__name__", "")
                if mname in {"_add_messages", "add_messages"}:
                    keys.add(field_name)
    return frozenset(keys)

MaskStyle = Literal["empty", "pointer_stub", "empirical_swap"]
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")
_MAX_MEMO_ENTRIES = 2048


class TrackedState(dict[str, Any]):
    """Dict proxy recording top-level state key reads across nested dicts, methods, and iteration."""

    def __init__(self, data: dict[str, Any], accessed: set[str], top_key: str | None = None) -> None:
        super().__init__(data)
        self._accessed = accessed
        self._top_key = top_key

    def _mark(self, key: str) -> None:
        self._accessed.add(self._top_key if self._top_key is not None else key)

    def _wrap(self, key: str, value: Any) -> Any:
        if isinstance(value, dict) and not isinstance(value, TrackedState):
            return TrackedState(value, self._accessed, top_key=self._top_key or key)
        if isinstance(value, BaseModel):
            return _TrackedModelProxy(value, self._accessed, self._top_key or key)
        return value

    def __getitem__(self, key: str) -> Any:
        self._mark(key)
        return self._wrap(key, super().__getitem__(key))

    def get(self, key: str, default: Any = None) -> Any:
        self._mark(key)
        if super().__contains__(key):
            return self._wrap(key, super().__getitem__(key))
        return default

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            self._mark(key)
        return super().__contains__(key)

    def pop(self, key: str, *args: Any) -> Any:
        self._mark(key)
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:
        self._mark(key)
        return self._wrap(key, super().setdefault(key, default))

    def items(self):  # type: ignore[override]
        for k in super().keys():
            self._mark(k)
        return [(k, self._wrap(k, v)) for k, v in super().items()]

    def values(self):  # type: ignore[override]
        for k in super().keys():
            self._mark(k)
        return [self._wrap(k, v) for k, v in super().items()]

    def keys(self):  # type: ignore[override]
        return super().keys()

    def copy(self) -> dict[str, Any]:
        for k in super().keys():
            self._mark(k)
        return dict(super().items())


class _TrackedModelProxy:
    """Attribute-read proxy for Pydantic BaseModel / dataclass graph states."""

    def __init__(self, obj: Any, accessed: set[str], top_key: str | None = None) -> None:
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_accessed", accessed)
        object.__setattr__(self, "_top_key", top_key)

    def __getattr__(self, name: str) -> Any:
        obj = object.__getattribute__(self, "_obj")
        accessed: set[str] = object.__getattribute__(self, "_accessed")
        top_key: str | None = object.__getattribute__(self, "_top_key")
        if not name.startswith("_"):
            accessed.add(top_key if top_key is not None else name)
        val = getattr(obj, name)
        if isinstance(val, dict) and not isinstance(val, TrackedState):
            return TrackedState(val, accessed, top_key=top_key or name)
        return val

    def __repr__(self) -> str:
        return repr(object.__getattribute__(self, "_obj"))


def _safe_copy(value: Any) -> Any:
    """Copy state/deltas safely without crashing on non-deepcopyable handles."""
    try:
        return copy.deepcopy(value)
    except Exception:
        try:
            return copy.copy(value)
        except Exception:
            return value


@dataclass
class MemoEntry:
    """Cached result of a single deterministic node execution for prefix replay."""

    output_delta: Any
    keys_read: list[str]
    keys_written: list[str]
    key_bytes: dict[str, int]
    key_samples: dict[str, str]
    payload_bytes: int
    payload_tokens: int
    token_source: str
    output_terms: list[str]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    reasoning_tokens: int
    cost_usd: float
    duration_ms: float
    output_preview: str
    routed_goto: str | None = None
    routed_graph: str | None = None


@dataclass
class ExecutionContext:
    """Thread-safe per-run controller for masking, key stubs, empirical swaps, memoization, and tracing."""

    masked_nodes: frozenset[str] = field(default_factory=frozenset)
    edge_key_masks: dict[str, set[str]] = field(default_factory=dict)
    baseline_stubs: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = field(default_factory=dict)
    empirical_pool: dict[str, list[Any]] = field(default_factory=dict)
    mask_style: MaskStyle = "empty"
    example_index: int = 0
    recorded_gotos: dict[tuple[str, int, int], Any] = field(default_factory=dict)
    memo_cache: dict[tuple[str, str], MemoEntry] = field(default_factory=dict)
    ref_registry: dict[str, RefEntry] = field(default_factory=dict)
    use_memo: bool = False  # Strict rule: OFF by default for stochastic LLM attribution
    recursion_limit: int = 40
    pricing_model: PricingModel | None = None
    cost_per_1k_input_tokens: float = 0.0005
    cost_per_1k_output_tokens: float = 0.0015
    trace_events: list[TraceEvent] = field(default_factory=list)
    cache_hits: int = 0
    live_executions: int = 0
    tokens_saved: int = 0
    total_cost_usd: float = 0.0
    diverged: bool = False
    error_type: str | None = None
    invocation_key: str | None = None
    add_messages_keys: frozenset[str] = field(default_factory=frozenset)
    vcr_tape: Any = None
    _step_counter: int = 0
    _node_call_counts: dict[str, int] = field(default_factory=dict)
    _overwrite_emitted: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _root: ExecutionContext | None = field(default=None, repr=False)

    @property
    def root(self) -> ExecutionContext:
        return self._root if self._root is not None else self

    def fork_invocation(self, node_name: str, state_input: Any) -> ExecutionContext:
        """Create an isolated per-invocation ExecutionContext sharing root lock-protected state.

        Prevents Send() parallel map-reduce fan-outs from racing on mutable invocation_key or config.
        """
        r = self.root
        inv_digest = canonical_state_hash(unwrap_proxy(state_input))[:12]
        inv_key = f"{node_name}:{inv_digest}"
        return ExecutionContext(
            masked_nodes=r.masked_nodes,
            edge_key_masks=r.edge_key_masks,
            baseline_stubs=r.baseline_stubs,
            empirical_pool=r.empirical_pool,
            mask_style=r.mask_style,
            example_index=r.example_index,
            recorded_gotos=r.recorded_gotos,
            memo_cache=r.memo_cache,
            ref_registry=r.ref_registry,
            use_memo=r.use_memo,
            recursion_limit=r.recursion_limit,
            pricing_model=r.pricing_model,
            cost_per_1k_input_tokens=r.cost_per_1k_input_tokens,
            cost_per_1k_output_tokens=r.cost_per_1k_output_tokens,
            trace_events=r.trace_events,
            invocation_key=inv_key,
            add_messages_keys=r.add_messages_keys,
            vcr_tape=r.vcr_tape,
            _node_call_counts=r._node_call_counts,
            _overwrite_emitted=r._overwrite_emitted,
            _lock=r._lock,
            _root=r,
        )

    def next_step(self) -> int:
        r = self.root
        with r._lock:
            idx = r._step_counter
            r._step_counter += 1
            return idx

    def next_node_call(self, name: str) -> int:
        r = self.root
        with r._lock:
            idx = r._node_call_counts.get(name, 0)
            r._node_call_counts[name] = idx + 1
            return idx

    def begin_attempt(self, scope_key: str) -> dict[str, Any]:
        """Snapshot per-scope counters and VCR cursor so GraphInterrupt rollback is exact."""
        r = self.root
        with r._lock:
            prev_count = r._node_call_counts.get(scope_key)
        tape_snap = None
        if r.vcr_tape is not None and hasattr(r.vcr_tape, "snapshot_cursor"):
            tape_snap = r.vcr_tape.snapshot_cursor()
        return {"scope_key": scope_key, "prev_count": prev_count, "tape_snap": tape_snap}

    def rollback_attempt(self, token: dict[str, Any]) -> None:
        """Restore pre-interrupt counters and VCR cursor when GraphInterrupt bubbles up."""
        r = self.root
        scope_key = str(token["scope_key"])
        prev_count = token["prev_count"]
        with r._lock:
            if prev_count is None:
                r._node_call_counts.pop(scope_key, None)
            else:
                r._node_call_counts[scope_key] = prev_count
        if token["tape_snap"] is not None and r.vcr_tape is not None and hasattr(r.vcr_tape, "restore_cursor"):
            r.vcr_tape.restore_cursor(token["tape_snap"])

    def claim_overwrite_slot(self, channel: str) -> bool:
        """Ensure Overwrite(neutral_value) is emitted by at most one hook per channel (avoids InvalidUpdateError)."""
        r = self.root
        with r._lock:
            if channel in r._overwrite_emitted:
                return False
            r._overwrite_emitted.add(channel)
            return True


_ACTIVE_CTX: ContextVar[ExecutionContext | None] = ContextVar("graphshap_active_ctx", default=None)
_DEFAULT_COUNTER = DefaultTokenCounter(allow_tiktoken=False)


def _type_tagged_normalize(value: Any) -> Any:
    """Encode values with type tags to avoid hash collisions (Decimal vs str, tuple vs list, int vs str keys)."""
    if value is None or isinstance(value, bool):
        return ["b" if isinstance(value, bool) else "n", value]
    if isinstance(value, int):
        return ["i", value]
    if isinstance(value, float):
        return ["f", repr(value)]
    if isinstance(value, Decimal):
        return ["dec", str(value)]
    if isinstance(value, str):
        return ["s", value]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    if isinstance(value, list):
        return ["list", [_type_tagged_normalize(x) for x in value]]
    if isinstance(value, tuple):
        return ["tuple", [_type_tagged_normalize(x) for x in value]]
    if isinstance(value, set):
        items = [_type_tagged_normalize(x) for x in value]
        items.sort(key=lambda x: json.dumps(x, separators=(",", ":")))
        return ["set", items]
    if isinstance(value, dict):
        pairs = [
            [_type_tagged_normalize(k), _type_tagged_normalize(v)]
            for k, v in value.items()
        ]
        pairs.sort(key=lambda pair: json.dumps(pair[0], separators=(",", ":")))
        return ["dict", pairs]
    if isinstance(value, BaseModel):
        return ["model", value.__class__.__qualname__, _type_tagged_normalize(value.model_dump())]
    return ["obj", value.__class__.__qualname__, str(value)]


def canonical_state_hash(state: Any, config: Any = None) -> str:
    """Compute a collision-resistant SHA-256 digest of input state (excluding ephemeral __pregel_* keys)."""
    normalized: dict[str, Any] = {"state": _type_tagged_normalize(state)}
    if isinstance(config, dict) and isinstance(config.get("configurable"), dict):
        user_cfg = {
            k: v
            for k, v in config["configurable"].items()
            if not str(k).startswith(("__pregel_", "checkpoint_"))
            and k not in {"thread_id", "run_id"}
        }
        if user_cfg:
            normalized["configurable"] = _type_tagged_normalize(user_cfg)
    payload = json.dumps(normalized, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _preview_text(value: Any, limit: int = 180) -> str:
    try:
        text = json.dumps(value, default=str, sort_keys=True, ensure_ascii=False)
    except Exception:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _extract_terms(value: Any, limit: int = 160) -> list[str]:
    """Extract informative lowercase terms from untruncated text (ignoring JSON punctuation)."""
    if value is None:
        return []
    if isinstance(value, str):
        raw = value
    elif isinstance(value, dict):
        raw = " ".join(str(v) for v in value.values())
    elif isinstance(value, (list, tuple)):
        raw = " ".join(str(x) for x in value)
    else:
        raw = str(value)
    seen: list[str] = []
    seen_set: set[str] = set()
    for w in _WORD_RE.findall(raw.lower()):
        if w not in seen_set:
            seen_set.add(w)
            seen.append(w)
            if len(seen) >= limit:
                break
    return seen


def _neutral_value_for(existing: Any) -> Any:
    if isinstance(existing, list):
        return []
    if isinstance(existing, dict):
        return {}
    if isinstance(existing, bool):
        return False
    if isinstance(existing, int):
        return 0
    if isinstance(existing, float):
        return 0.0
    if isinstance(existing, str):
        return ""
    return None


def _extract_builder(graph_or_builder: StateGraph | CompiledStateGraph) -> StateGraph:
    if isinstance(graph_or_builder, StateGraph):
        return graph_or_builder
    if isinstance(graph_or_builder, CompiledStateGraph):
        return graph_or_builder.builder
    raise TypeError(
        f"Expected a LangGraph StateGraph or CompiledStateGraph, got {type(graph_or_builder).__name__}"
    )


def extract_topology(
    graph_or_builder: StateGraph | CompiledStateGraph,
    *,
    _ns_prefix: tuple[str, ...] = (),
) -> tuple[list[str], list[TopologyEdge]]:
    """Extract ordered node names (expanding CompiledStateGraphs with '/' prefixes) and edges."""
    stored_topo = getattr(graph_or_builder, "_graphshap_topology", None)
    if stored_topo is not None and not _ns_prefix:
        return list(stored_topo[0]), list(stored_topo[1])

    builder = _extract_builder(graph_or_builder)
    has_subgraph = any(
        isinstance(spec.runnable, CompiledStateGraph) for spec in builder.nodes.values()
    )
    if has_subgraph:
        nodes: list[str] = []
        edges: list[TopologyEdge] = []
        for n, spec in builder.nodes.items():
            fq = "/".join((*_ns_prefix, n))
            if isinstance(spec.runnable, CompiledStateGraph):
                sub_nodes, sub_edges = extract_topology(spec.runnable, _ns_prefix=(*_ns_prefix, n))
                nodes.extend(sub_nodes)
                edges.extend(sub_edges)
            else:
                nodes.append(fq)
        compiled = (
            graph_or_builder
            if isinstance(graph_or_builder, CompiledStateGraph)
            else graph_or_builder.compile()
        )
        for e in compiled.get_graph().edges:
            s = "/".join((*_ns_prefix, e.source)) if e.source not in {"__start__", "__end__"} else e.source
            t = "/".join((*_ns_prefix, e.target)) if e.target not in {"__start__", "__end__"} else e.target
            edges.append(TopologyEdge(source=s, target=t, conditional=bool(e.conditional)))
        return nodes, edges

    compiled = (
        graph_or_builder
        if isinstance(graph_or_builder, CompiledStateGraph)
        else graph_or_builder.compile()
    )
    drawable = compiled.get_graph()
    nodes = [
        "/".join((*_ns_prefix, n))
        for n in drawable.nodes.keys()
        if n not in {"__start__", "__end__"}
    ]
    edges = [
        TopologyEdge(
            source="/".join((*_ns_prefix, e.source)) if e.source not in {"__start__", "__end__"} else e.source,
            target="/".join((*_ns_prefix, e.target)) if e.target not in {"__start__", "__end__"} else e.target,
            conditional=bool(e.conditional),
        )
        for e in drawable.edges
    ]
    return nodes, edges


def _inspect_delta(output_delta: Any) -> tuple[list[str], Any, str | None, str | None]:
    if isinstance(output_delta, Command):
        update = output_delta.update
        keys = list(update.keys()) if isinstance(update, dict) else []
        goto_str = str(output_delta.goto) if output_delta.goto else None
        graph_str = str(output_delta.graph) if output_delta.graph else None
        return keys, update, goto_str, graph_str
    keys = list(output_delta.keys()) if isinstance(output_delta, dict) else []
    return keys, output_delta, None, None


def _is_message_list(val: Any) -> bool:
    return isinstance(val, list) and bool(val) and all(isinstance(x, BaseMessage) for x in val)


def _prepare_effective_state(name: str, state: Any, ctx: ExecutionContext) -> Any:
    masked_keys = ctx.edge_key_masks.get(name)
    if not (masked_keys and isinstance(state, dict)):
        return state
    effective = {k: _safe_copy(v) for k, v in state.items()}
    for k in masked_keys:
        if k not in effective:
            continue
        val = effective[k]
        if (k in ctx.add_messages_keys or _is_message_list(val)) and isinstance(val, list):
            # In-place ToolMessage stubbing keeps id/tool_call_id paired (never raw $ref strings/dicts)
            effective[k] = stub_messages_in_place(
                val,
                key_name=k,
                ref_registry=ctx.root.ref_registry,
                drop_tool_groups=(ctx.mask_style == "empty"),
            )
            continue
        if ctx.mask_style == "pointer_stub":
            stub, _ = make_pointer_stub(val, key_name=k, ref_registry=ctx.root.ref_registry)
            effective[k] = stub
        elif ctx.mask_style == "empirical_swap" and ctx.empirical_pool.get(k):
            pool = ctx.empirical_pool[k]
            effective[k] = _safe_copy(pool[ctx.example_index % len(pool)])
        else:
            effective[k] = _neutral_value_for(val)
    return effective


def _unpack_saved_command(raw: Any) -> tuple[Any, str | None]:
    if isinstance(raw, tuple) and len(raw) == 2:
        return raw[0], raw[1]
    return raw, None


def _execute_masked_node(name: str, effective_state: Any, call_idx: int, ctx: ExecutionContext) -> Any:
    r = ctx.root
    t0 = time.perf_counter()
    inv_key = ctx.invocation_key or name
    with r._lock:
        saved_raw = r.recorded_gotos.get((inv_key, ctx.example_index, call_idx))
        if saved_raw is None:
            saved_raw = r.recorded_gotos.get((name, ctx.example_index, call_idx))
    saved_goto, saved_graph = _unpack_saved_command(saved_raw) if saved_raw is not None else (None, None)
    if name in ctx.baseline_stubs and isinstance(effective_state, dict):
        delta: Any = ctx.baseline_stubs[name](dict(effective_state))
    elif saved_goto is not None:
        cmd_kwargs: dict[str, Any] = {"update": {}, "goto": saved_goto}
        if saved_graph is not None:
            cmd_kwargs["graph"] = saved_graph
        delta = Command(**cmd_kwargs)
    else:
        delta = {}
    delta = unwrap_proxy(delta)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    written, payload, goto_str, graph_str = _inspect_delta(delta)
    event = TraceEvent(
        step_index=ctx.next_step(),
        example_index=ctx.example_index,
        node_name=name,
        keys_read=[],
        keys_written=written,
        output_preview=_preview_text(payload),
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        duration_ms=elapsed_ms,
        masked=True,
        cache_hit=False,
        routed_goto=f"{graph_str}:{goto_str}" if (graph_str and goto_str) else goto_str,
    )
    with r._lock:
        r.trace_events.append(event)
    return delta


def _record_live_result(
    name: str,
    effective_state: Any,
    output_delta: Any,
    accessed_keys: set[str],
    elapsed_ms: float,
    cache_key: tuple[str, str],
    call_idx: int,
    ctx: ExecutionContext,
    cb_usage: TokenUsage | None = None,
) -> Any:
    r = ctx.root
    output_delta = unwrap_proxy(output_delta)
    keys_written, payload, goto_str, graph_str = _inspect_delta(output_delta)
    if isinstance(output_delta, Command) and output_delta.goto:
        inv_key = ctx.invocation_key or name
        entry = (output_delta.goto, output_delta.graph)
        with r._lock:
            r.recorded_gotos[(inv_key, ctx.example_index, call_idx)] = entry
            # Store fallback by base name when unique so masked calls with altered upstream state still route
            r.recorded_gotos.setdefault((name, ctx.example_index, call_idx), entry)

    # Exact untruncated per-key bytes + isolated per-key sample text (prevents cross-key guard bleed)
    key_bytes: dict[str, int] = {}
    key_samples: dict[str, str] = {}
    if isinstance(payload, dict):
        for k, v in payload.items():
            ks = str(k)
            key_bytes[ks] = payload_byte_size(v)
            key_samples[ks] = _preview_text(v, limit=512)
    pbytes = payload_byte_size(payload)
    out_terms = _extract_terms(payload)

    real_usage = cb_usage or extract_llm_token_usage(payload, prior_state=effective_state)
    if real_usage is not None:
        usage = real_usage
    else:
        in_tok, src = _DEFAULT_COUNTER.count(effective_state)
        out_tok, _ = _DEFAULT_COUNTER.count(payload)
        usage = TokenUsage(input_tokens=in_tok, output_tokens=out_tok, source=src)

    if ctx.pricing_model is not None:
        cost = ctx.pricing_model.compute_cost(usage)
    else:
        cost = (usage.input_tokens / 1000.0) * ctx.cost_per_1k_input_tokens + (
            usage.output_tokens + usage.reasoning_tokens
        ) / 1000.0 * ctx.cost_per_1k_output_tokens

    preview = _preview_text(payload)
    keys_read = sorted(accessed_keys)
    goto_label = f"{graph_str}:{goto_str}" if (graph_str and goto_str) else goto_str

    event = TraceEvent(
        step_index=ctx.next_step(),
        example_index=ctx.example_index,
        node_name=name,
        keys_read=keys_read,
        keys_written=keys_written,
        key_bytes=key_bytes,
        key_samples=key_samples,
        output_preview=preview,
        output_terms=out_terms,
        payload_bytes=pbytes,
        payload_tokens=usage.output_tokens,
        token_source=usage.source,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_creation_tokens=usage.cache_creation_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        cost_usd=round(cost, 6),
        duration_ms=elapsed_ms,
        masked=False,
        cache_hit=False,
        routed_goto=goto_label,
    )

    with r._lock:
        r.live_executions += 1
        r.total_cost_usd += cost
        r.trace_events.append(event)
        if ctx.use_memo and len(r.memo_cache) < _MAX_MEMO_ENTRIES:
            r.memo_cache[cache_key] = MemoEntry(
                output_delta=_safe_copy(output_delta),
                keys_read=keys_read,
                keys_written=keys_written,
                key_bytes=dict(key_bytes),
                key_samples=dict(key_samples),
                payload_bytes=pbytes,
                payload_tokens=usage.output_tokens,
                token_source=usage.source,
                output_terms=list(out_terms),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cost_usd=cost,
                duration_ms=elapsed_ms,
                output_preview=preview,
                routed_goto=goto_label,
                routed_graph=graph_str,
            )
    return output_delta


def _replay_memo_hit(name: str, entry: MemoEntry, ctx: ExecutionContext) -> Any:
    r = ctx.root
    event = TraceEvent(
        step_index=ctx.next_step(),
        example_index=ctx.example_index,
        node_name=name,
        keys_read=list(entry.keys_read),
        keys_written=list(entry.keys_written),
        key_bytes=dict(entry.key_bytes),
        key_samples=dict(entry.key_samples),
        output_preview=entry.output_preview,
        output_terms=list(entry.output_terms),
        payload_bytes=entry.payload_bytes,
        payload_tokens=entry.payload_tokens,
        token_source=entry.token_source,
        input_tokens=entry.input_tokens,
        output_tokens=entry.output_tokens,
        cache_read_tokens=entry.cache_read_tokens,
        cache_creation_tokens=entry.cache_creation_tokens,
        reasoning_tokens=entry.reasoning_tokens,
        cost_usd=round(entry.cost_usd, 6),
        duration_ms=entry.duration_ms,
        masked=False,
        cache_hit=True,
        routed_goto=entry.routed_goto,
    )
    with r._lock:
        r.cache_hits += 1
        r.tokens_saved += entry.input_tokens + entry.output_tokens
        r.trace_events.append(event)
    return unwrap_proxy(_safe_copy(entry.output_delta))


def build_instrumented_graph(
    graph_or_builder: StateGraph | CompiledStateGraph,
    *,
    _ns_prefix: tuple[str, ...] = (),
) -> CompiledStateGraph:
    """Clone a LangGraph without mutating it, recursing into CompiledStateGraphs and preserving checkpointers."""
    builder = _extract_builder(graph_or_builder)
    cloned = copy.copy(builder)
    cloned.edges = set(builder.edges)
    cloned.waiting_edges = set(builder.waiting_edges)
    cloned.branches = copy.copy(builder.branches)
    cloned.compiled = False

    add_msg_keys = _detect_add_messages_keys(getattr(builder, "state_schema", None))
    raw_topo = extract_topology(graph_or_builder, _ns_prefix=_ns_prefix) if not _ns_prefix else None

    wrapped_nodes: dict[str, Any] = {}
    for node_name, spec in builder.nodes.items():
        original_runnable = spec.runnable
        fq_name = "/".join((*_ns_prefix, node_name))

        # Recursively instrument embedded CompiledStateGraphs while preserving checkpointer (None | True | False | saver)
        if isinstance(original_runnable, CompiledStateGraph):
            sub_instrumented = build_instrumented_graph(
                original_runnable, _ns_prefix=(*_ns_prefix, node_name)
            )
            wrapped_nodes[node_name] = dataclasses.replace(spec, runnable=sub_instrumented)
            continue

        is_tool_node = isinstance(original_runnable, ToolNode)
        tool_msgs_key = getattr(original_runnable, "messages_key", "messages") if is_tool_node else "messages"

        def _make_wrapper(name: str, runnable: Any, use_tool_order: bool, msgs_key: str):
            def _wrapped(state: Any, config: Any = None) -> Any:
                ctx = _ACTIVE_CTX.get()
                if ctx is None:
                    return runnable.invoke(state, config=config)
                inv_ctx = ctx.fork_invocation(name, state)
                inv_key = inv_ctx.invocation_key or name
                attempt_tok = inv_ctx.begin_attempt(inv_key)
                ctx_tok = _ACTIVE_CTX.set(inv_ctx)
                inv_tok = set_active_invocation_key(inv_key)
                pre_occ = preassign_tool_call_indices(state, msgs_key) if use_tool_order else {}
                occ_tok = set_active_tool_call_occ(pre_occ or None)
                try:
                    call_idx = inv_ctx.next_node_call(inv_key)
                    effective = _prepare_effective_state(name, state, inv_ctx)
                    if name in inv_ctx.masked_nodes:
                        return _execute_masked_node(name, effective, call_idx, inv_ctx)
                    cache_key = (inv_key, canonical_state_hash(effective, config))
                    if inv_ctx.use_memo:
                        with inv_ctx.root._lock:
                            cached = inv_ctx.root.memo_cache.get(cache_key)
                        if cached is not None:
                            return _replay_memo_hit(name, cached, inv_ctx)
                    accessed: set[str] = set()
                    tracked: Any = (
                        TrackedState(effective, accessed)
                        if isinstance(effective, dict)
                        else (_TrackedModelProxy(effective, accessed) if isinstance(effective, BaseModel) else effective)
                    )
                    usage_cb = _NodeUsageCallback()
                    cb_config = _attach_callback(config, usage_cb)
                    cfg_tok = var_child_runnable_config.set(cb_config)
                    t0 = time.perf_counter()
                    try:
                        output_delta = runnable.invoke(tracked, config=cb_config)
                    except (GraphInterrupt, GraphBubbleUp):
                        inv_ctx.rollback_attempt(attempt_tok)
                        raise
                    finally:
                        var_child_runnable_config.reset(cfg_tok)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return _record_live_result(
                        name, effective, output_delta, accessed, elapsed_ms, cache_key, call_idx, inv_ctx, cb_usage=usage_cb.to_usage()
                    )
                finally:
                    reset_active_tool_call_occ(occ_tok)
                    reset_active_invocation_key(inv_tok)
                    _ACTIVE_CTX.reset(ctx_tok)

            async def _awrapped(state: Any, config: Any = None) -> Any:
                ctx = _ACTIVE_CTX.get()
                if ctx is None:
                    return await runnable.ainvoke(state, config=config)
                inv_ctx = ctx.fork_invocation(name, state)
                inv_key = inv_ctx.invocation_key or name
                attempt_tok = inv_ctx.begin_attempt(inv_key)
                ctx_tok = _ACTIVE_CTX.set(inv_ctx)
                inv_tok = set_active_invocation_key(inv_key)
                pre_occ = preassign_tool_call_indices(state, msgs_key) if use_tool_order else {}
                occ_tok = set_active_tool_call_occ(pre_occ or None)
                try:
                    call_idx = inv_ctx.next_node_call(inv_key)
                    effective = _prepare_effective_state(name, state, inv_ctx)
                    if name in inv_ctx.masked_nodes:
                        return _execute_masked_node(name, effective, call_idx, inv_ctx)
                    cache_key = (inv_key, canonical_state_hash(effective, config))
                    if inv_ctx.use_memo:
                        with inv_ctx.root._lock:
                            cached = inv_ctx.root.memo_cache.get(cache_key)
                        if cached is not None:
                            return _replay_memo_hit(name, cached, inv_ctx)
                    accessed: set[str] = set()
                    tracked: Any = (
                        TrackedState(effective, accessed)
                        if isinstance(effective, dict)
                        else (_TrackedModelProxy(effective, accessed) if isinstance(effective, BaseModel) else effective)
                    )
                    usage_cb = _NodeUsageCallback()
                    cb_config = _attach_callback(config, usage_cb)
                    cfg_tok = var_child_runnable_config.set(cb_config)
                    t0 = time.perf_counter()
                    try:
                        output_delta = await runnable.ainvoke(tracked, config=cb_config)
                    except (GraphInterrupt, GraphBubbleUp):
                        inv_ctx.rollback_attempt(attempt_tok)
                        raise
                    finally:
                        var_child_runnable_config.reset(cfg_tok)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return _record_live_result(
                        name, effective, output_delta, accessed, elapsed_ms, cache_key, call_idx, inv_ctx, cb_usage=usage_cb.to_usage()
                    )
                finally:
                    reset_active_tool_call_occ(occ_tok)
                    reset_active_invocation_key(inv_tok)
                    _ACTIVE_CTX.reset(ctx_tok)

            return RunnableLambda(_wrapped, afunc=_awrapped)

        wrapped_nodes[node_name] = dataclasses.replace(
            spec, runnable=_make_wrapper(fq_name, original_runnable, is_tool_node, tool_msgs_key)
        )

    cloned.nodes = wrapped_nodes
    compile_kwargs: dict[str, Any] = {}
    if isinstance(graph_or_builder, CompiledStateGraph):
        if hasattr(graph_or_builder, "checkpointer"):
            # Explicitly preserve None | True | False | BaseCheckpointSaver
            compile_kwargs["checkpointer"] = graph_or_builder.checkpointer
        for attr in ("store", "interrupt_before_nodes", "interrupt_after_nodes", "debug"):
            val = getattr(graph_or_builder, attr, None)
            if val is not None:
                key = attr.replace("_nodes", "")
                compile_kwargs[key] = val
    compiled = cloned.compile(**compile_kwargs)
    if raw_topo is not None:
        object.__setattr__(compiled, "_graphshap_topology", raw_topo)
    object.__setattr__(compiled, "_graphshap_add_messages_keys", add_msg_keys)
    return compiled


def _build_run_config(
    instrumented_app: CompiledStateGraph,
    ctx: ExecutionContext,
    thread_id: str | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {"recursion_limit": ctx.recursion_limit}
    has_cp = getattr(instrumented_app, "checkpointer", None) not in (None, False)
    if thread_id is not None or has_cp:
        cfg["configurable"] = {"thread_id": thread_id or f"graphshap-{uuid4().hex[:12]}"}
    return cfg


def run_with_context(
    instrumented_app: CompiledStateGraph,
    input_state: dict[str, Any] | Command,
    ctx: ExecutionContext,
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Execute an instrumented LangGraph synchronously under a scoped ExecutionContext."""
    if not ctx.add_messages_keys:
        detected = getattr(instrumented_app, "_graphshap_add_messages_keys", frozenset())
        if detected:
            ctx.add_messages_keys = detected
    cfg = _build_run_config(instrumented_app, ctx, thread_id=thread_id)
    token = _ACTIVE_CTX.set(ctx)
    try:
        payload = input_state if isinstance(input_state, Command) else _safe_copy(input_state)
        out = instrumented_app.invoke(payload, config=cfg)
        if out is None:
            return {} if isinstance(input_state, Command) else _safe_copy(input_state)
        return out
    except (GraphInterrupt, GraphBubbleUp):
        raise
    except GraphRecursionError:
        with ctx.root._lock:
            ctx.root.diverged = True
            ctx.root.error_type = "GraphRecursionError"
        return {} if isinstance(input_state, Command) else _safe_copy(input_state)
    finally:
        _ACTIVE_CTX.reset(token)


async def arun_with_context(
    instrumented_app: CompiledStateGraph,
    input_state: dict[str, Any] | Command,
    ctx: ExecutionContext,
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Execute an instrumented LangGraph asynchronously under a scoped ExecutionContext."""
    if not ctx.add_messages_keys:
        detected = getattr(instrumented_app, "_graphshap_add_messages_keys", frozenset())
        if detected:
            ctx.add_messages_keys = detected
    cfg = _build_run_config(instrumented_app, ctx, thread_id=thread_id)
    token = _ACTIVE_CTX.set(ctx)
    try:
        payload = input_state if isinstance(input_state, Command) else _safe_copy(input_state)
        out = await instrumented_app.ainvoke(payload, config=cfg)
        if out is None:
            return {} if isinstance(input_state, Command) else _safe_copy(input_state)
        return out
    except (GraphInterrupt, GraphBubbleUp):
        raise
    except GraphRecursionError:
        with ctx.root._lock:
            ctx.root.diverged = True
            ctx.root.error_type = "GraphRecursionError"
        return {} if isinstance(input_state, Command) else _safe_copy(input_state)
    finally:
        _ACTIVE_CTX.reset(token)
