"""Deterministic SQLite-WAL Tool-Boundary VCR Tape with RFC 6962 Merkle digest and drift checks."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import hashlib
import json
import re
import sqlite3
import threading
import zlib
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from graphshap.tokens import canonical_json_bytes

ToolEffectClass = Literal[
    "READ_STATIC",
    "READ_VOLATILE",
    "WRITE_IDEMPOTENT",
    "WRITE_NON_IDEMPOTENT",
    "BROWSER_DOM",
]
MissPolicy = Literal["strict", "warn", "record_miss"]

_REPLAY_CURSOR: ContextVar[dict[tuple[str, str, str], int] | None] = ContextVar(
    "graphshap_vcr_replay_cursor", default=None
)
_ACTIVE_INVOCATION_KEY: ContextVar[str | None] = ContextVar(
    "graphshap_vcr_invocation_key", default=None
)
_ACTIVE_TOOL_CALL_OCC: ContextVar[dict[str, int] | None] = ContextVar(
    "graphshap_vcr_tool_call_occ", default=None
)


def set_active_invocation_key(key: str | None):
    return _ACTIVE_INVOCATION_KEY.set(key)


def reset_active_invocation_key(token: Any) -> None:
    _ACTIVE_INVOCATION_KEY.reset(token)


def get_active_invocation_key() -> str | None:
    return _ACTIVE_INVOCATION_KEY.get()


def set_active_tool_call_occ(mapping: dict[str, int] | None):
    return _ACTIVE_TOOL_CALL_OCC.set(mapping)


def reset_active_tool_call_occ(token: Any) -> None:
    _ACTIVE_TOOL_CALL_OCC.reset(token)


def get_active_tool_call_occ(tool_call_id: str | None) -> int | None:
    if not tool_call_id:
        return None
    mapping = _ACTIVE_TOOL_CALL_OCC.get()
    if not mapping:
        return None
    return mapping.get(str(tool_call_id))

SCRUB_POLICY_VERSION = "v1"

# Conservative transport/ephemeral keys only — NEVER globally strip id/UUID/version
_VOLATILE_KEYS = frozenset(
    {
        "timestamp",
        "created_at",
        "updated_at",
        "request_id",
        "trace_id",
        "span_id",
        "x-request-id",
        "date",
        "etag",
        "nonce",
        "csrf_token",
        "latency_ms",
        "duration_ms",
    }
)

_SECRET_KEYS = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "x-api-key",
        "cookie",
        "set-cookie",
        "password",
        "secret",
        "access_token",
        "refresh_token",
    }
)

_SECRET_VALUE_RE = re.compile(
    r"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r"|sk_(?:live|test)_[A-Za-z0-9]+"
    r"|Bearer\s+[A-Za-z0-9._\-]{12,}"
    r"|sk-[A-Za-z0-9_\-]{12,}"
    r"|ghp_[A-Za-z0-9]{16,}"
    r"|AKIA[0-9A-Z]{16})"
)
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b")
_MEM_ADDR_RE = re.compile(r"0x[0-9a-fA-F]{6,}")


class UnstubbedSideEffectError(RuntimeError):
    """Raised when an unrecorded or unstubbed side-effecting tool/socket executes during replay."""


class ReplayFidelityError(RuntimeError):
    """Raised when live/observed structural response drifts beyond tolerance from the recorded tape."""

    def __init__(self, message: str, drift_score: float = 1.0) -> None:
        super().__init__(message)
        self.drift_score = drift_score


def _redact_string(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        digest = hashlib.sha256(match.group(0).encode("utf-8")).hexdigest()[:8]
        return f"<REDACTED:{digest}>"

    return _SECRET_VALUE_RE.sub(_repl, text)


def scrub_and_redact(
    value: Any,
    *,
    scrub_volatile: bool = True,
    scrubbed_keys: list[str] | None = None,
) -> Any:
    """Redact secrets before SQLite storage and optionally strip conservative volatile keys."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            ks = str(k)
            kl = ks.lower()
            if kl in _SECRET_KEYS:
                digest = hashlib.sha256(canonical_json_bytes(value[k])).hexdigest()[:8]
                out[ks] = f"<REDACTED:{digest}>"
                if scrubbed_keys is not None:
                    scrubbed_keys.append(ks)
                continue
            if scrub_volatile and kl in _VOLATILE_KEYS:
                if scrubbed_keys is not None:
                    scrubbed_keys.append(ks)
                continue
            out[ks] = scrub_and_redact(
                value[k],
                scrub_volatile=scrub_volatile,
                scrubbed_keys=scrubbed_keys,
            )
        return out
    if isinstance(value, list):
        return [
            scrub_and_redact(x, scrub_volatile=scrub_volatile, scrubbed_keys=scrubbed_keys)
            for x in value
        ]
    if isinstance(value, tuple):
        return [
            scrub_and_redact(x, scrub_volatile=scrub_volatile, scrubbed_keys=scrubbed_keys)
            for x in value
        ]
    if isinstance(value, str):
        cleaned = _redact_string(value)
        if scrub_volatile:
            cleaned = _MEM_ADDR_RE.sub("<ADDR>", cleaned)
        return cleaned
    return value


def merkle_leaf_digest(
    seq: int,
    node_name: str,
    tool_name: str,
    effect_class: str,
    args_hash: str,
    resp_hash: str,
    status: str,
) -> str:
    """RFC 6962 domain-separated leaf digest (0x00 prefix) preventing leaf/internal ambiguity."""
    payload = json.dumps(
        [seq, node_name, tool_name, effect_class, args_hash, resp_hash, status],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(b"\x00" + payload).hexdigest()


def compute_merkle_root(leaf_digests: list[str]) -> str:
    """Compute RFC 6962 Merkle root promoting odd trailing nodes without duplication."""
    if not leaf_digests:
        return hashlib.sha256(b"").hexdigest()
    level = [bytes.fromhex(h) for h in leaf_digests]
    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                next_level.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
            else:
                next_level.append(level[i])
        level = next_level
    return level[0].hex()


def _json_schema_paths(value: Any, prefix: str = "$") -> set[str]:
    paths: set[str] = set()
    if isinstance(value, dict):
        if not value:
            paths.add(f"{prefix}:empty_obj")
        for k, v in value.items():
            paths |= _json_schema_paths(v, f"{prefix}.{k}")
    elif isinstance(value, list):
        if not value:
            paths.add(f"{prefix}[]:empty_list")
        else:
            for item in value[:8]:
                paths |= _json_schema_paths(item, f"{prefix}[]")
    elif isinstance(value, bool):
        paths.add(f"{prefix}:bool")
    elif isinstance(value, (int, float)):
        paths.add(f"{prefix}:number")
    elif isinstance(value, str):
        paths.add(f"{prefix}:string")
    elif value is None:
        paths.add(f"{prefix}:null")
    else:
        paths.add(f"{prefix}:{type(value).__name__}")
    return paths


class _StructuralHTMLParser(HTMLParser):
    """Zero-dep HTML structural feature extractor ignoring script/style and volatile classes."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[str] = []
        self._skip_depth = 0
        self.features: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        parent = self._stack[-1] if self._stack else "root"
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        ident = (
            attr_map.get("data-testid")
            or attr_map.get("role")
            or attr_map.get("name")
            or attr_map.get("id")
            or ""
        )
        # Drop likely hashed IDs (long hex/random tokens)
        if len(ident) > 24 and re.search(r"[0-9a-f]{8,}", ident):
            ident = ""
        feat = f"{parent}>{t}" + (f"[{ident}]" if ident else "")
        self.features.add(feat)
        if t not in {"br", "hr", "img", "input", "meta", "link"}:
            self._stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._stack and self._stack[-1] == t:
            self._stack.pop()


def compute_structural_drift(expected: Any, observed: Any) -> tuple[float, list[str]]:
    """Compute Jaccard structural drift in [0.0, 1.0] for JSON objects or HTML documents."""
    if isinstance(expected, str) and isinstance(observed, str):
        e_trim, o_trim = expected.lstrip(), observed.lstrip()
        if e_trim.startswith("<") or o_trim.startswith("<"):
            p1, p2 = _StructuralHTMLParser(), _StructuralHTMLParser()
            p1.feed(expected[:1_048_576])
            p2.feed(observed[:1_048_576])
            s1, s2 = p1.features, p2.features
        else:
            return (0.0, []) if expected == observed else (1.0, ["string_mismatch"])
    else:
        s1, s2 = _json_schema_paths(expected), _json_schema_paths(observed)

    if not s1 and not s2:
        return 0.0, []
    union = s1 | s2
    inter = s1 & s2
    drift = 1.0 - (len(inter) / len(union)) if union else 0.0
    diff_keys = sorted(union - inter)[:16]
    return round(drift, 4), diff_keys


class ToolVCRTape:
    """SQLite WAL-mode content-addressed VCR cassette keyed by node-local occurrence index.

    Proves tamper-evidence / diffability via an RFC 6962 Merkle root over recorded tool calls.
    """

    def __init__(
        self,
        db_path: str | Path = Path(".graphshap") / "vcr.db",
        *,
        run_id: str | None = None,
        source_kind: str = "live_record",
        parent_run_id: str | None = None,
        graph_digest: str = "",
        miss_policy: MissPolicy = "strict",
        drift_threshold: float = 0.15,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid4().hex[:16]
        self.source_kind = source_kind
        self.parent_run_id = parent_run_id
        self.graph_digest = graph_digest
        self.miss_policy = miss_policy
        self.drift_threshold = drift_threshold
        self._lock = threading.Lock()
        self._seq = 0
        self._occ_counts: dict[tuple[str, str, str], int] = {}
        self._replay_occ_counts: dict[tuple[str, str, str], int] = {}
        self._leaf_digests: list[str] = []
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS vcr_runs (
                        run_id TEXT PRIMARY KEY,
                        source_kind TEXT NOT NULL,
                        parent_run_id TEXT,
                        graph_digest TEXT,
                        merkle_root TEXT,
                        scrub_policy_version TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS blobs (
                        blob_hash TEXT PRIMARY KEY,
                        media_type TEXT NOT NULL,
                        encoding TEXT NOT NULL,
                        byte_size INTEGER NOT NULL,
                        content BLOB NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS tool_tape (
                        tape_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        node_name TEXT NOT NULL,
                        invocation_key TEXT,
                        tool_name TEXT NOT NULL,
                        effect_class TEXT NOT NULL,
                        args_hash TEXT NOT NULL,
                        node_occ_idx INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        exception_type TEXT,
                        latency_ms REAL DEFAULT 0.0,
                        request_blob_hash TEXT NOT NULL,
                        response_blob_hash TEXT NOT NULL,
                        scrubbed_keys_json TEXT NOT NULL,
                        leaf_digest TEXT NOT NULL,
                        UNIQUE(run_id, seq),
                        FOREIGN KEY(run_id) REFERENCES vcr_runs(run_id),
                        FOREIGN KEY(request_blob_hash) REFERENCES blobs(blob_hash),
                        FOREIGN KEY(response_blob_hash) REFERENCES blobs(blob_hash)
                    );
                    CREATE INDEX IF NOT EXISTS idx_tape_lookup
                        ON tool_tape(run_id, node_name, tool_name, args_hash, node_occ_idx);
                    CREATE TABLE IF NOT EXISTS fidelity_checks (
                        check_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        replay_run_id TEXT NOT NULL,
                        source_run_id TEXT NOT NULL,
                        tape_id INTEGER,
                        check_kind TEXT NOT NULL,
                        expected_digest TEXT,
                        observed_digest TEXT,
                        drift_score REAL NOT NULL,
                        aborted INTEGER NOT NULL,
                        reason TEXT,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                # Migrate v0.2 databases that lack invocation_key column
                cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(tool_tape)").fetchall()
                }
                if "invocation_key" not in cols:
                    conn.execute("ALTER TABLE tool_tape ADD COLUMN invocation_key TEXT")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_tape_inv_lookup "
                    "ON tool_tape(run_id, invocation_key, tool_name, args_hash, node_occ_idx)"
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO vcr_runs
                    (run_id, source_kind, parent_run_id, graph_digest, merkle_root, scrub_policy_version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        self.source_kind,
                        self.parent_run_id,
                        self.graph_digest,
                        compute_merkle_root([]),
                        SCRUB_POLICY_VERSION,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

    def _put_blob(self, conn: sqlite3.Connection, payload: Any, media_type: str = "application/json") -> tuple[str, int]:
        raw = canonical_json_bytes(payload)
        digest = hashlib.sha256(raw).hexdigest()
        byte_size = len(raw)
        if byte_size > 4096:
            encoding = "zlib"
            stored = zlib.compress(raw)
        else:
            encoding = "raw"
            stored = raw
        conn.execute(
            """
            INSERT OR IGNORE INTO blobs (blob_hash, media_type, encoding, byte_size, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (digest, media_type, encoding, byte_size, stored, datetime.now(timezone.utc).isoformat()),
        )
        return digest, byte_size

    def _get_blob(self, conn: sqlite3.Connection, blob_hash: str) -> Any:
        row = conn.execute("SELECT encoding, content FROM blobs WHERE blob_hash = ?", (blob_hash,)).fetchone()
        if row is None:
            return None
        raw = zlib.decompress(row["content"]) if row["encoding"] == "zlib" else bytes(row["content"])
        return json.loads(raw.decode("utf-8"))

    def reset_replay_cursor(self) -> None:
        """Reset node-local occurrence counters before starting a fresh replay pass."""
        with self._lock:
            self._replay_occ_counts.clear()

    @contextlib.contextmanager
    def replay_scope(self):
        """Isolate replay occurrence counters per rollout/task (safe under asyncio.gather)."""
        token = _REPLAY_CURSOR.set({})
        try:
            yield self
        finally:
            _REPLAY_CURSOR.reset(token)

    def snapshot_cursor(self) -> dict[tuple[str, str, str], int]:
        """Snapshot current occurrence cursor before an interruptible node attempt."""
        with self._lock:
            scoped = _REPLAY_CURSOR.get()
            target = scoped if scoped is not None else self._replay_occ_counts
            return dict(target)

    def restore_cursor(self, snapshot: dict[tuple[str, str, str], int]) -> None:
        """Roll back occurrence counters after GraphInterrupt so resume restarts cleanly."""
        with self._lock:
            scoped = _REPLAY_CURSOR.get()
            if scoped is not None:
                scoped.clear()
                scoped.update(snapshot)
            else:
                self._replay_occ_counts.clear()
                self._replay_occ_counts.update(snapshot)

    def record(
        self,
        *,
        node_name: str,
        tool_name: str,
        args_payload: Any,
        response_payload: Any,
        effect_class: ToolEffectClass = "WRITE_NON_IDEMPOTENT",
        status: Literal["ok", "error", "timeout", "blocked"] = "ok",
        exception_type: str | None = None,
        latency_ms: float = 0.0,
        invocation_key: str | None = None,
        tool_call_id: str | None = None,
        occ_idx_override: int | None = None,
    ) -> str:
        """Record one external tool call with secret redaction and update the RFC 6962 Merkle root."""
        scrubbed_keys: list[str] = []
        clean_args = scrub_and_redact(args_payload, scrub_volatile=True, scrubbed_keys=scrubbed_keys)
        clean_resp = scrub_and_redact(response_payload, scrub_volatile=False)
        args_hash = hashlib.sha256(canonical_json_bytes(clean_args)).hexdigest()
        eff_inv = invocation_key if invocation_key is not None else get_active_invocation_key()
        scope_key = eff_inv or node_name
        pre_occ = occ_idx_override if occ_idx_override is not None else get_active_tool_call_occ(tool_call_id)

        with self._lock:
            occ_key = (scope_key, tool_name, args_hash)
            if pre_occ is not None:
                node_occ = int(pre_occ)
                self._occ_counts[occ_key] = max(self._occ_counts.get(occ_key, 0), node_occ + 1)
            else:
                node_occ = self._occ_counts.get(occ_key, 0)
                self._occ_counts[occ_key] = node_occ + 1
            seq = self._seq
            self._seq += 1

            with contextlib.closing(self._connect()) as conn:
                with conn:
                    req_hash, _ = self._put_blob(conn, clean_args)
                    resp_hash, _ = self._put_blob(conn, clean_resp)
                    leaf = merkle_leaf_digest(
                        seq, node_name, tool_name, effect_class, args_hash, resp_hash, status
                    )
                    self._leaf_digests.append(leaf)
                    root = compute_merkle_root(self._leaf_digests)
                    conn.execute(
                        """
                        INSERT INTO tool_tape
                        (run_id, seq, node_name, invocation_key, tool_name, effect_class, args_hash, node_occ_idx,
                         status, exception_type, latency_ms, request_blob_hash, response_blob_hash,
                         scrubbed_keys_json, leaf_digest)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            self.run_id,
                            seq,
                            node_name,
                            eff_inv,
                            tool_name,
                            effect_class,
                            args_hash,
                            node_occ,
                            status,
                            exception_type,
                            latency_ms,
                            req_hash,
                            resp_hash,
                            json.dumps(sorted(set(scrubbed_keys))),
                            leaf,
                        ),
                    )
                    conn.execute(
                        "UPDATE vcr_runs SET merkle_root = ? WHERE run_id = ?",
                        (root, self.run_id),
                    )
        return leaf

    def lookup(
        self,
        *,
        node_name: str,
        tool_name: str,
        args_payload: Any,
        effect_class: ToolEffectClass = "WRITE_NON_IDEMPOTENT",
        invocation_key: str | None = None,
        tool_call_id: str | None = None,
        occ_idx_override: int | None = None,
    ) -> tuple[bool, Any, str | None]:
        """Look up a recorded tool response by (invocation_key or node_name, tool, args_hash, occ_idx)."""
        clean_args = scrub_and_redact(args_payload, scrub_volatile=True)
        args_hash = hashlib.sha256(canonical_json_bytes(clean_args)).hexdigest()
        eff_inv = invocation_key if invocation_key is not None else get_active_invocation_key()
        scope_key = eff_inv or node_name
        pre_occ = occ_idx_override if occ_idx_override is not None else get_active_tool_call_occ(tool_call_id)
        occ_key = (scope_key, tool_name, args_hash)

        with self._lock:
            scoped_cursor = _REPLAY_CURSOR.get()
            cursor = scoped_cursor if scoped_cursor is not None else self._replay_occ_counts
            if pre_occ is not None:
                node_occ = int(pre_occ)
                cursor[occ_key] = max(cursor.get(occ_key, 0), node_occ + 1)
            else:
                node_occ = cursor.get(occ_key, 0)
                cursor[occ_key] = node_occ + 1

        with contextlib.closing(self._connect()) as conn:
            row = None
            if eff_inv is not None:
                row = conn.execute(
                    """
                    SELECT response_blob_hash, status, exception_type
                    FROM tool_tape
                    WHERE run_id = ? AND invocation_key = ? AND tool_name = ? AND args_hash = ? AND node_occ_idx = ?
                    """,
                    (self.run_id, eff_inv, tool_name, args_hash, node_occ),
                ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT response_blob_hash, status, exception_type
                    FROM tool_tape
                    WHERE run_id = ? AND node_name = ? AND tool_name = ? AND args_hash = ? AND node_occ_idx = ?
                    """,
                    (self.run_id, node_name, tool_name, args_hash, node_occ),
                ).fetchone()
            if row is None:
                return False, None, None
            payload = self._get_blob(conn, row["response_blob_hash"])
            return True, payload, row["status"]

    def verify_fidelity(
        self,
        *,
        node_name: str,
        tool_name: str,
        args_payload: Any,
        observed_response: Any,
        replay_run_id: str | None = None,
    ) -> float:
        """Compare an observed tool output against the recorded tape and log drift."""
        hit, expected, _ = self.lookup(node_name=node_name, tool_name=tool_name, args_payload=args_payload)
        if not hit:
            if self.miss_policy == "strict":
                raise ReplayFidelityError(f"No tape entry for {node_name}.{tool_name}", drift_score=1.0)
            return 1.0

        drift, diff_keys = compute_structural_drift(expected, observed_response)
        aborted = int(drift > self.drift_threshold)
        reason = f"structural_diff={diff_keys}" if diff_keys else "match"
        exp_digest = hashlib.sha256(canonical_json_bytes(expected)).hexdigest()
        obs_digest = hashlib.sha256(canonical_json_bytes(observed_response)).hexdigest()

        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO fidelity_checks
                    (replay_run_id, source_run_id, tape_id, check_kind, expected_digest, observed_digest,
                     drift_score, aborted, reason, created_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        replay_run_id or self.run_id,
                        self.run_id,
                        "structural_drift",
                        exp_digest,
                        obs_digest,
                        drift,
                        aborted,
                        reason,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        if aborted and self.miss_policy == "strict":
            raise ReplayFidelityError(
                f"Replay fidelity drift {drift:.3f} > {self.drift_threshold:.3f} for {node_name}.{tool_name}: {reason}",
                drift_score=drift,
            )
        return drift

    def merkle_root(self) -> str:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT merkle_root FROM vcr_runs WHERE run_id = ?", (self.run_id,)
            ).fetchone()
            return str(row["merkle_root"]) if row and row["merkle_root"] else compute_merkle_root([])

    def verify_integrity(self) -> bool:
        """Recompute RFC 6962 Merkle root from SQLite rows and verify tamper-evidence."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT seq, node_name, tool_name, effect_class, args_hash, response_blob_hash,
                       status, leaf_digest
                FROM tool_tape
                WHERE run_id = ?
                ORDER BY seq ASC
                """,
                (self.run_id,),
            ).fetchall()
            recomputed_leaves: list[str] = []
            for r in rows:
                leaf = merkle_leaf_digest(
                    int(r["seq"]),
                    str(r["node_name"]),
                    str(r["tool_name"]),
                    str(r["effect_class"]),
                    str(r["args_hash"]),
                    str(r["response_blob_hash"]),
                    str(r["status"]),
                )
                if leaf != r["leaf_digest"]:
                    return False
                recomputed_leaves.append(leaf)
            return compute_merkle_root(recomputed_leaves) == self.merkle_root()

    def count_entries(self) -> int:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM tool_tape WHERE run_id = ?", (self.run_id,)
            ).fetchone()
            return int(row["n"]) if row else 0
