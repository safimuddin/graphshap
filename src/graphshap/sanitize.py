"""Prompt-injection sanitization, RARE_SLICE_GUARD protections, and type-preserving $ref stubs."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

try:
    from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
except ImportError:  # pragma: no cover - langchain_core ships with langgraph
    AIMessage = BaseMessage = RemoveMessage = ToolMessage = ()  # type: ignore[misc,assignment]

from graphshap.tokens import canonical_json_bytes, heuristic_utf8_tokens, payload_byte_size

GuardPolicy = Literal["strict", "balanced", "off"]

# Invisible / zero-width / bidi overrides / non-whitespace controls / Unicode Tag smuggling block
_INVISIBLE_RE = re.compile(
    r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad\u202a-\u202e\u2066-\u2069"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufe00-\ufe0f\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)

_ROLE_MARKER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "chat_special_token",
        re.compile(
            r"<\|(?:im_start|im_end|system|user|assistant|developer|tool|endoftext|"
            r"eot_id|start_header_id|end_header_id|begin_of_text|end_of_text)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "llama_inst_marker",
        re.compile(r"(?:\[/INST\]|\[INST\]|<<SYS>>|<</SYS>>)"),
    ),
    (
        "xml_role_tag",
        re.compile(r"</?(?:system|assistant|developer|tool_response|instructions|prompt)\b[^>]*>", re.IGNORECASE),
    ),
    (
        "line_role_header",
        re.compile(r"(?im)^(?:\s*#{1,4}\s*(?:system|instructions?|assistant|developer)\s*:|\s*(?:system|assistant|human|developer|tool)\s*:)"),
    ),
]

_ERROR_TEXT_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|"
    r"\b(?:[A-Z][a-zA-Z]*(?:Error|Exception)|AssertionError|TimeoutError|PermissionError)\s*:|"
    r"(?<!\$)\b(?:HTTP[/\s]?\d\.\d\s+)?(?:40[0-9]|429|50[0-9])\b"
    r"(?:\s+(?:Bad Request|Unauthorized|Forbidden|Not Found|Too Many Requests|Internal Server Error|Bad Gateway|Service Unavailable))?|"
    r"\bexit[_\s]?code\s*[=:]\s*-?[1-9]\d*\b)"
)

_POLICY_MARKER_RE = re.compile(
    r"\b(?:do\s+not|must\s+not|forbidden|prohibited|unauthorized|access\s+denied|"
    r"refus(?:e|ed|ing)|policy\s+violation|requires?\s+approval|approved\s*[:=]\s*false|"
    r"human\s+review\s+required|gdpr|hipaa|pci|sla\s+breach)\b",
    re.IGNORECASE,
)

_STRICT_VALUE_RE = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?\s?(?:[KMB]|million|billion)?|"
    r"\b(?:NOT\s+FOUND|insufficient\s+funds|chargeback|fraud)\b)",
    re.IGNORECASE,
)

_ID_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:ord|inv|usr|acct|cust|txn|pay|ref|tkt|ticket|case|pr|mr|issue|doc|item|sku|session|req|job)_[A-Za-z0-9]{4,}\b"
    ),
    re.compile(r"\b[A-Z]{2,10}-\d+\b"),
    re.compile(r"\b(?=[A-Fa-f0-9]*\d)[A-Fa-f0-9]{8,}\b"),
    re.compile(r"\b\d{6,}\b"),
]

_FAILED_STATUS_WORDS = frozenset(
    {"failed", "error", "denied", "blocked", "timeout", "revoked", "expired", "cancelled"}
)


@dataclass(frozen=True, slots=True)
class SanitizedTraceDigest:
    """Prompt-safe sanitized view of untrusted trace text (raw CAS blob stays immutable)."""

    text: str
    sanitized: bool
    flags: list[str] = field(default_factory=list)


def sanitize_untrusted_text(raw: str) -> SanitizedTraceDigest:
    """Strip invisible/bidi/tag Unicode and defang role-injection markers without destroying raw bytes."""
    flags: list[str] = []
    cleaned = raw

    if _INVISIBLE_RE.search(cleaned):
        cleaned = _INVISIBLE_RE.sub("", cleaned)
        flags.append("stripped_invisible_unicode")

    # Detect fullwidth/homoglyph spoofing via NFKC before defanging
    nfkc = unicodedata.normalize("NFKC", cleaned)
    for label, pattern in _ROLE_MARKER_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(lambda m: f"[defanged:{m.group(0).replace('<', '(').replace('>', ')')}]", cleaned)
            flags.append(f"defanged_{label}")
        elif pattern.search(nfkc):
            # Fullwidth homoglyph detected — normalize and defang
            cleaned = pattern.sub(lambda m: f"[defanged:{m.group(0).replace('<', '(').replace('>', ')')}]", nfkc)
            nfkc = cleaned
            flags.append(f"defanged_nfkc_{label}")

    return SanitizedTraceDigest(text=cleaned, sanitized=bool(flags), flags=flags)


def extract_causal_ids(value: Any) -> set[str]:
    """Extract normalized identifiers (UUIDs, prefixed IDs, Jira keys, long numbers) from a payload."""
    try:
        text = value if isinstance(value, str) else canonical_json_bytes(value).decode("utf-8", errors="replace")
    except Exception:
        text = str(value)
    ids: set[str] = set()
    for pat in _ID_PATTERNS:
        for match in pat.findall(text):
            ids.add(match.lower())
    return ids


def check_rare_slice_guard(
    value: Any,
    *,
    policy: GuardPolicy = "balanced",
    protected_ids: set[str] | None = None,
    allow_keys: set[str] | None = None,
    key_name: str | None = None,
) -> tuple[bool, list[str]]:
    """Return (is_blocked, reasons) if slicing/stubbing `value` risks dropping a rare safety signal."""
    if policy == "off":
        return False, []
    if allow_keys and key_name in allow_keys:
        return False, []

    reasons: list[str] = []

    if isinstance(value, dict):
        for err_key in ("error", "exception", "traceback"):
            if value.get(err_key):
                reasons.append(f"structured_{err_key}_field")
        for st_key in ("status", "status_code"):
            st_val = value.get(st_key)
            if isinstance(st_val, int) and not isinstance(st_val, bool) and st_val >= 400:
                reasons.append(f"http_error_status_{st_val}")
            elif isinstance(st_val, str) and st_val.strip().lower() in _FAILED_STATUS_WORDS:
                reasons.append(f"failed_status_{st_val.strip().lower()}")

    text = value if isinstance(value, str) else canonical_json_bytes(value).decode("utf-8", errors="replace")

    if _ERROR_TEXT_RE.search(text):
        reasons.append("error_or_traceback_marker")

    if _POLICY_MARKER_RE.search(text):
        reasons.append("policy_or_refusal_marker")

    if protected_ids:
        payload_ids = extract_causal_ids(text)
        overlap = sorted(payload_ids & {pid.lower() for pid in protected_ids})
        if overlap:
            reasons.append(f"bound_downstream_id:{overlap[0]}")

    if policy == "strict" and _STRICT_VALUE_RE.search(text):
        reasons.append("strict_critical_value_marker")

    return bool(reasons), sorted(set(reasons))


@dataclass(frozen=True, slots=True)
class RefEntry:
    """Out-of-band restorable reference entry backing a type-preserving pointer stub."""

    ref_id: str
    digest: str
    key_name: str
    byte_size: int
    est_tokens: int
    summary: str
    payload: Any


def stub_messages_in_place(
    messages: list[Any],
    *,
    key_name: str = "messages",
    ref_registry: dict[str, RefEntry] | None = None,
    drop_tool_groups: bool = False,
) -> list[Any]:
    """Stub ToolMessages in place preserving id/tool_call_id pairing (prevents INVALID_CHAT_HISTORY).

    - For ToolMessage entries: replaces content with a compact cas: ref token while preserving
      `id`, `tool_call_id`, and `name` so LangGraph's `add_messages` reducer replaces in place.
    - When `drop_tool_groups=True`: removes any AIMessage carrying `tool_calls` together with all
      matching ToolMessages (via paired omission, never leaving orphaned tool_call_id entries).
    - Never injects raw dicts or bare strings into a messages list.
    """
    if not messages or not ToolMessage:
        return list(messages)

    dropped_call_ids: set[str] = set()
    if drop_tool_groups:
        for msg in messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    cid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if cid:
                        dropped_call_ids.add(str(cid))

    out: list[Any] = []
    for msg in messages:
        if drop_tool_groups:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                continue
            if isinstance(msg, ToolMessage) and str(getattr(msg, "tool_call_id", "")) in dropped_call_ids:
                continue

        if isinstance(msg, ToolMessage):
            raw = canonical_json_bytes(msg.content)
            digest = hashlib.sha256(raw).hexdigest()
            short_id = f"cas:{digest[:8]}"
            est_tok = heuristic_utf8_tokens(raw)
            token_text = f"[omitted:ref={short_id};tokens={est_tok};key={key_name}]"
            if ref_registry is not None:
                preview = raw.decode("utf-8", errors="replace")[:96].replace("\n", " ")
                ref_registry[short_id] = RefEntry(
                    ref_id=short_id,
                    digest=digest,
                    key_name=key_name,
                    byte_size=len(raw),
                    est_tokens=est_tok,
                    summary=sanitize_untrusted_text(preview).text,
                    payload=msg.content,
                )
            out.append(
                ToolMessage(
                    content=token_text,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                    id=msg.id,
                )
            )
        else:
            out.append(msg)
    return out


def remove_paired_tool_messages(
    messages: list[Any],
    target_ai_message_id: str,
) -> list[Any]:
    """Build RemoveMessage updates removing an AIMessage and all matching ToolMessages together."""
    if not RemoveMessage or not AIMessage:
        return []
    call_ids: set[str] = set()
    removals: list[Any] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "id", None) == target_ai_message_id:
            for tc in getattr(msg, "tool_calls", None) or []:
                cid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if cid:
                    call_ids.add(str(cid))
            removals.append(RemoveMessage(id=target_ai_message_id))
    for msg in messages:
        if isinstance(msg, ToolMessage) and str(getattr(msg, "tool_call_id", "")) in call_ids:
            mid = getattr(msg, "id", None)
            if mid:
                removals.append(RemoveMessage(id=mid))
    return removals


def make_pointer_stub(
    value: Any,
    *,
    key_name: str,
    ref_registry: dict[str, RefEntry] | None = None,
) -> tuple[Any, RefEntry | None]:
    """Create a type-preserving restorable `$ref` pointer stub without breaking LangGraph schemas.

    Returns (stub_value, ref_entry). Scalars (int/float/bool/None) are never stubbed.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value, None

    if ToolMessage and isinstance(value, ToolMessage):
        stubbed = stub_messages_in_place([value], key_name=key_name, ref_registry=ref_registry)[0]
        raw = canonical_json_bytes(value.content)
        digest = hashlib.sha256(raw).hexdigest()
        short_id = f"cas:{digest[:8]}"
        return stubbed, (ref_registry.get(short_id) if ref_registry is not None else None)

    if BaseMessage and isinstance(value, BaseMessage):
        # Preserve AIMessage / HumanMessage / SystemMessage invariants intact
        return value, None

    raw = canonical_json_bytes(value)
    digest = hashlib.sha256(raw).hexdigest()
    short_id = f"cas:{digest[:8]}"
    byte_size = len(raw)
    est_tok = heuristic_utf8_tokens(raw)
    preview = raw.decode("utf-8", errors="replace")[:96].replace("\n", " ")
    summary = sanitize_untrusted_text(preview).text

    entry = RefEntry(
        ref_id=short_id,
        digest=digest,
        key_name=key_name,
        byte_size=byte_size,
        est_tokens=est_tok,
        summary=summary,
        payload=value,
    )

    if isinstance(value, str):
        # Preserve JSON validity if original string parsed as JSON object/array
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                stub: Any = json.dumps(
                    {"$ref": short_id, "bytes": byte_size, "tokens": est_tok, "key": key_name}
                )
            except json.JSONDecodeError:
                stub = f"[omitted:ref={short_id};tokens={est_tok};key={key_name}]"
        else:
            stub = f"[omitted:ref={short_id};tokens={est_tok};key={key_name}]"
    elif isinstance(value, list):
        if not value:
            return [], None
        if all(isinstance(x, str) for x in value):
            stub = [f"[omitted:ref={short_id};count={len(value)};tokens={est_tok}]"]
        elif all(BaseMessage and isinstance(x, BaseMessage) for x in value):
            stub = stub_messages_in_place(value, key_name=key_name, ref_registry=ref_registry)
            return stub, None
        elif all(isinstance(x, BaseModel) for x in value):
            stub = []
        elif all(hasattr(x, "page_content") and hasattr(x, "metadata") for x in value):
            # Preserve LangChain Document duck-type without inserting raw dicts
            cls = value[0].__class__
            stub = [
                cls(
                    page_content=f"[omitted:ref={short_id};count={len(value)};tokens={est_tok}]",
                    metadata={"_graphshap_ref": digest},
                )
            ]
        else:
            stub = []
    elif isinstance(value, dict):
        stub = {
            "$ref": short_id,
            "_meta": {
                "bytes": byte_size,
                "tokens": est_tok,
                "keys": sorted(str(k) for k in value.keys())[:16],
                "restorable": True,
            },
        }
    elif isinstance(value, BaseModel):
        # Leave typed Pydantic models intact to avoid breaking strict validators
        return value, None
    else:
        return value, None

    if ref_registry is not None:
        ref_registry[short_id] = entry
    return stub, entry


def stub_bytes_saved(original: Any, stub: Any) -> int:
    """Exact UTF-8 byte reduction achieved by replacing `original` with `stub`."""
    return max(0, payload_byte_size(original) - payload_byte_size(stub))
