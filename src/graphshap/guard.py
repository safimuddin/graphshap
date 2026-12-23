"""3-tier side-effect protection: explicit tool VCR wrapper, opt-in socket tripwire, and audit logger."""

from __future__ import annotations

import functools
import inspect
import ipaddress
import socket
import threading
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Literal

from graphshap.vcr import (
    ToolEffectClass,
    ToolVCRTape,
    UnstubbedSideEffectError,
)

ReplayMode = Literal["passthrough", "record", "replay"]

_GUARD_CTX: ContextVar[tuple[frozenset[tuple[str, int]], bool] | None] = ContextVar(
    "graphshap_socket_guard_allowlist", default=None
)
_GUARD_LOCK = threading.Lock()
_GUARD_REFCOUNT = 0
_ORIG_CONNECT: Any = None
_ORIG_CONNECT_EX: Any = None


def vcr_tool(
    tape: ToolVCRTape,
    *,
    effect: ToolEffectClass = "WRITE_NON_IDEMPOTENT",
    mode: ReplayMode = "record",
    tool_name: str | None = None,
    node_name: str | Callable[[], str] = "unknown_node",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Tier-1 explicit tool-boundary VCR decorator (default-deny WRITE_NON_IDEMPOTENT).

    Zero monkeypatching — safe across asyncio.gather, threads, Send() fan-outs, uvicorn, and pytest.
    """

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = tool_name or getattr(fn, "__name__", "tool")

        def _get_node() -> str:
            return node_name() if callable(node_name) else node_name

        def _extract_tcid(kwargs: dict[str, Any]) -> str | None:
            tcid = kwargs.get("tool_call_id")
            return str(tcid) if tcid else None

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def _awrapper(*args: Any, **kwargs: Any) -> Any:
                req = {"args": list(args), "kwargs": kwargs}
                cur_node = _get_node()
                tcid = _extract_tcid(kwargs)
                if mode == "passthrough":
                    return await fn(*args, **kwargs)
                if mode == "replay":
                    hit, recorded, _ = tape.lookup(
                        node_name=cur_node,
                        tool_name=resolved_name,
                        args_payload=req,
                        effect_class=effect,
                        tool_call_id=tcid,
                    )
                    if hit:
                        return recorded
                    if effect in {"WRITE_IDEMPOTENT", "WRITE_NON_IDEMPOTENT"}:
                        raise UnstubbedSideEffectError(
                            f"Blocked unrecorded {effect} tool call '{resolved_name}' in node '{cur_node}' during replay."
                        )
                    raise UnstubbedSideEffectError(
                        f"VCR miss for '{resolved_name}' in node '{cur_node}' during strict replay."
                    )

                try:
                    result = await fn(*args, **kwargs)
                except Exception as exc:
                    tape.record(
                        node_name=cur_node,
                        tool_name=resolved_name,
                        args_payload=req,
                        response_payload={"error": str(exc)},
                        effect_class=effect,
                        status="error",
                        exception_type=type(exc).__name__,
                        tool_call_id=tcid,
                    )
                    raise
                tape.record(
                    node_name=cur_node,
                    tool_name=resolved_name,
                    args_payload=req,
                    response_payload=result,
                    effect_class=effect,
                    status="ok",
                    tool_call_id=tcid,
                )
                return result

            return _awrapper

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            req = {"args": list(args), "kwargs": kwargs}
            cur_node = _get_node()
            tcid = _extract_tcid(kwargs)
            if mode == "passthrough":
                return fn(*args, **kwargs)
            if mode == "replay":
                hit, recorded, _ = tape.lookup(
                    node_name=cur_node,
                    tool_name=resolved_name,
                    args_payload=req,
                    effect_class=effect,
                    tool_call_id=tcid,
                )
                if hit:
                    return recorded
                raise UnstubbedSideEffectError(
                    f"Blocked unrecorded {effect} tool call '{resolved_name}' in node '{cur_node}' during replay."
                )

            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                tape.record(
                    node_name=cur_node,
                    tool_name=resolved_name,
                    args_payload=req,
                    response_payload={"error": str(exc)},
                    effect_class=effect,
                    status="error",
                    exception_type=type(exc).__name__,
                    tool_call_id=tcid,
                )
                raise
            tape.record(
                node_name=cur_node,
                tool_name=resolved_name,
                args_payload=req,
                response_payload=result,
                effect_class=effect,
                status="ok",
                tool_call_id=tcid,
            )
            return result

        return _wrapper

    return _decorator


def resolve_pinned_endpoints(endpoints: list[tuple[str, int]]) -> frozenset[tuple[str, int]]:
    """Resolve (host, port) LLM endpoints into pinned (ip, port) tuples before entering a guard."""
    pinned: set[tuple[str, int]] = set()
    for host, port in endpoints:
        try:
            ip = ipaddress.ip_address(host)
            pinned.add((str(ip), int(port)))
            continue
        except ValueError:
            pass
        try:
            for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
                addr = info[4][0]
                pinned.add((str(addr), int(port)))
        except socket.gaierror:
            pinned.add((host, int(port)))
    return frozenset(pinned)


def _normalize_addr(address: Any) -> tuple[str, int] | None:
    if isinstance(address, tuple) and len(address) >= 2:
        host, port = address[0], address[1]
        if isinstance(host, str) and isinstance(port, int):
            return host, port
    return None


def _check_socket_allowed(sock: socket.socket, address: Any) -> None:
    state = _GUARD_CTX.get()
    if state is None:
        return
    allowlist, warn_only = state
    if sock.family == getattr(socket, "AF_UNIX", -1):
        return
    norm = _normalize_addr(address)
    if norm is None:
        return
    host, port = norm
    if host.startswith("::ffff:"):
        host = host[7:]
    if (host, port) in allowlist:
        return
    if not warn_only:
        raise UnstubbedSideEffectError(
            f"SideEffectGuard tripwire blocked outbound socket connection to ({host}, {port}). "
            "Note: use Docker --network=none or PatchGraph sandbox for OS-level isolation."
        )


class SideEffectGuard:
    """Tier-2 opt-in context-scoped socket tripwire for CI diagnostics (NOT an OS sandbox).

    Only intercepts threads/tasks carrying this guard's ContextVar; unrelated threads such as
    uvicorn request handlers pass through untouched. Always allow pinned (ip, port) tuples
    instead of bare loopback hostnames.
    """

    def __init__(
        self,
        allowed_endpoints: list[tuple[str, int]] | None = None,
        *,
        warn_only: bool = False,
    ) -> None:
        self.allowed = resolve_pinned_endpoints(allowed_endpoints or [])
        self.warn_only = warn_only
        self._token: Any = None
        self.blocked_attempts: list[tuple[str, int]] = []

    def __enter__(self) -> SideEffectGuard:
        global _GUARD_REFCOUNT, _ORIG_CONNECT, _ORIG_CONNECT_EX
        with _GUARD_LOCK:
            if _GUARD_REFCOUNT == 0:
                _ORIG_CONNECT = socket.socket.connect
                _ORIG_CONNECT_EX = socket.socket.connect_ex

                def _guarded_connect(sock_self: socket.socket, address: Any) -> Any:
                    _check_socket_allowed(sock_self, address)
                    return _ORIG_CONNECT(sock_self, address)

                def _guarded_connect_ex(sock_self: socket.socket, address: Any) -> Any:
                    _check_socket_allowed(sock_self, address)
                    return _ORIG_CONNECT_EX(sock_self, address)

                socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
                socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
            _GUARD_REFCOUNT += 1
        self._token = _GUARD_CTX.set((self.allowed, self.warn_only))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _GUARD_REFCOUNT
        if self._token is not None:
            _GUARD_CTX.reset(self._token)
            self._token = None
        with _GUARD_LOCK:
            _GUARD_REFCOUNT = max(0, _GUARD_REFCOUNT - 1)
            if _GUARD_REFCOUNT == 0 and _ORIG_CONNECT is not None:
                socket.socket.connect = _ORIG_CONNECT  # type: ignore[method-assign]
                socket.socket.connect_ex = _ORIG_CONNECT_EX  # type: ignore[method-assign]
