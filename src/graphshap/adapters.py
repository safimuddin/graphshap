"""Framework-agnostic GraphAdapter protocol plus LangGraph and generic Python DAG adapters."""

from __future__ import annotations

import inspect
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from graphshap.masking import (
    ExecutionContext,
    TrackedState,
    _execute_masked_node,
    _prepare_effective_state,
    _record_live_result,
    _replay_memo_hit,
    _safe_copy,
    arun_with_context,
    build_instrumented_graph,
    canonical_state_hash,
    extract_topology,
    run_with_context,
    unwrap_proxy,
)
from graphshap.models import TopologyEdge
from graphshap.trace import ClaudeCodeAdapter, ExecutionTrace, TraceStep

__all__ = [
    "ClaudeCodeAdapter",
    "DictDAGAdapter",
    "ExecutionTrace",
    "GraphAdapter",
    "LangGraphAdapter",
    "TraceStep",
    "resolve_adapter",
]


@runtime_checkable
class GraphAdapter(Protocol):
    """Protocol allowing GraphSHAP to profile any multi-agent graph framework."""

    def extract_topology(self) -> tuple[list[str], list[TopologyEdge]]: ...

    def run_once(self, input_state: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]: ...

    async def arun_once(self, input_state: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]: ...


class LangGraphAdapter:
    """Adapter for LangGraph StateGraph and CompiledStateGraph workflows (compiles once)."""

    def __init__(self, graph_or_builder: StateGraph | CompiledStateGraph) -> None:
        self._source = graph_or_builder
        self._instrumented = build_instrumented_graph(graph_or_builder)
        self._nodes, self._edges = extract_topology(self._instrumented)

    def extract_topology(self) -> tuple[list[str], list[TopologyEdge]]:
        return list(self._nodes), list(self._edges)

    def run_once(
        self,
        input_state: dict[str, Any] | Command,
        ctx: ExecutionContext,
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        return run_with_context(self._instrumented, input_state, ctx, thread_id=thread_id)

    async def arun_once(
        self,
        input_state: dict[str, Any] | Command,
        ctx: ExecutionContext,
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        return await arun_with_context(self._instrumented, input_state, ctx, thread_id=thread_id)


class DictDAGAdapter:
    """Framework-agnostic adapter for plain Python, CrewAI, AutoGen, or LlamaIndex DAG callables."""

    def __init__(
        self,
        nodes: dict[str, Callable[[dict[str, Any]], Any]],
        edges: list[tuple[str, str]],
        *,
        append_keys: set[str] | None = None,
    ) -> None:
        if not nodes:
            raise ValueError("DictDAGAdapter requires at least one node.")
        self._nodes = dict(nodes)
        self._edges = list(edges)
        self._append_keys = set(append_keys or set())
        self._order = self._topological_order()

    def _topological_order(self) -> list[str]:
        indeg: dict[str, int] = {n: 0 for n in self._nodes}
        adj: dict[str, list[str]] = {n: [] for n in self._nodes}
        for src, dst in self._edges:
            if src in self._nodes and dst in self._nodes:
                adj[src].append(dst)
                indeg[dst] += 1

        q = deque(n for n, d in indeg.items() if d == 0)
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        if len(order) != len(self._nodes):
            raise ValueError("DictDAGAdapter requires an acyclic graph (cycle detected).")
        return order

    def extract_topology(self) -> tuple[list[str], list[TopologyEdge]]:
        topo_edges = [TopologyEdge(source=s, target=t, conditional=False) for s, t in self._edges]
        return list(self._order), topo_edges

    def _apply_delta(self, state: dict[str, Any], delta: Any) -> None:
        delta = unwrap_proxy(delta)
        if isinstance(delta, Command):
            delta = delta.update
        if not isinstance(delta, dict):
            return
        for k, v in delta.items():
            if k in self._append_keys and isinstance(v, list):
                existing = state.get(k)
                state[k] = (existing + v) if isinstance(existing, list) else list(v)
            else:
                state[k] = v

    async def arun_once(self, input_state: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
        state = _safe_copy(input_state)
        for name in self._order:
            fn = self._nodes[name]
            call_idx = ctx.next_node_call(name)
            effective = _prepare_effective_state(name, state, ctx)
            if name in ctx.masked_nodes:
                delta = _execute_masked_node(name, effective, call_idx, ctx)
                self._apply_delta(state, delta)
                continue
            cache_key = (name, canonical_state_hash(effective))
            if ctx.use_memo:
                with ctx._lock:
                    cached = ctx.memo_cache.get(cache_key)
                if cached is not None:
                    delta = _replay_memo_hit(name, cached, ctx)
                    self._apply_delta(state, delta)
                    continue
            accessed: set[str] = set()
            tracked = TrackedState(effective, accessed)
            t0 = time.perf_counter()
            raw = fn(tracked)
            delta = await raw if inspect.isawaitable(raw) else raw
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            delta = _record_live_result(name, effective, delta, accessed, elapsed_ms, cache_key, call_idx, ctx)
            self._apply_delta(state, delta)
        return state

    def run_once(self, input_state: dict[str, Any], ctx: ExecutionContext) -> dict[str, Any]:
        state = _safe_copy(input_state)
        for name in self._order:
            fn = self._nodes[name]
            call_idx = ctx.next_node_call(name)
            effective = _prepare_effective_state(name, state, ctx)
            if name in ctx.masked_nodes:
                delta = _execute_masked_node(name, effective, call_idx, ctx)
                self._apply_delta(state, delta)
                continue
            cache_key = (name, canonical_state_hash(effective))
            if ctx.use_memo:
                with ctx._lock:
                    cached = ctx.memo_cache.get(cache_key)
                if cached is not None:
                    delta = _replay_memo_hit(name, cached, ctx)
                    self._apply_delta(state, delta)
                    continue
            accessed: set[str] = set()
            tracked = TrackedState(effective, accessed)
            t0 = time.perf_counter()
            delta = fn(tracked)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            delta = _record_live_result(name, effective, delta, accessed, elapsed_ms, cache_key, call_idx, ctx)
            self._apply_delta(state, delta)
        return state


def resolve_adapter(app: StateGraph | CompiledStateGraph | GraphAdapter) -> GraphAdapter:
    """Wrap a LangGraph StateGraph/CompiledStateGraph or pass through a custom GraphAdapter."""
    if isinstance(app, (StateGraph, CompiledStateGraph)):
        return LangGraphAdapter(app)
    if isinstance(app, GraphAdapter):
        return app
    raise TypeError(
        f"Unsupported graph type '{type(app).__name__}'. Pass a LangGraph StateGraph/"
        "CompiledStateGraph, DictDAGAdapter, or a custom GraphAdapter."
    )
