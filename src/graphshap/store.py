"""Zero-config SQLite-WAL persistence and invocation-weighted run diffing for GraphSHAP reports."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any

from graphshap.models import ProfileReport

DEFAULT_DB_PATH = Path(".graphshap") / "runs.db"


class RunStore:
    """Stores and retrieves ProfileReport artifacts in a local WAL-mode SQLite database."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        graph_name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        baseline_score REAL NOT NULL,
                        method TEXT NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )

    def save(self, report: ProfileReport) -> str:
        """Persist a ProfileReport and return its run_id."""
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runs
                    (run_id, graph_name, created_at, baseline_score, method, report_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.run_id,
                        report.graph_name,
                        report.created_at,
                        report.baseline_score,
                        report.stats.method,
                        report.model_dump_json(),
                    ),
                )
        return report.run_id

    def get(self, run_id: str) -> ProfileReport | None:
        """Load a ProfileReport by run_id."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT report_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return ProfileReport.model_validate_json(row["report_json"])

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored runs newest-first."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT run_id, graph_name, created_at, baseline_score, method
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def _total_trace_tokens_per_example(report: ProfileReport) -> float:
    """Compute invocation-weighted tokens per example from baseline_trace."""
    non_masked = [ev for ev in report.baseline_trace if not ev.masked]
    if not non_masked:
        return sum(a.avg_tokens for a in report.attributions)
    examples = {ev.example_index for ev in non_masked}
    n_ex = max(1, len(examples))
    return sum(ev.input_tokens + ev.output_tokens for ev in non_masked) / n_ex


def diff_reports(before: ProfileReport, after: ProfileReport) -> dict[str, Any]:
    """Compare two profiling runs using invocation-weighted token totals."""
    before_map = before.node_map()
    after_map = after.node_map()
    all_nodes = sorted(set(before_map) | set(after_map))

    node_deltas: list[dict[str, Any]] = []
    for node in all_nodes:
        b = before_map.get(node)
        a = after_map.get(node)
        status = "kept"
        if b is None:
            status = "added"
        elif a is None:
            status = "pruned"
        node_deltas.append(
            {
                "node_name": node,
                "status": status,
                "before_phi": b.shapley_value if b else None,
                "after_phi": a.shapley_value if a else None,
                "phi_delta": round((a.shapley_value - b.shapley_value), 4) if (a and b) else None,
                "before_tokens": b.avg_tokens if b else 0.0,
                "after_tokens": a.avg_tokens if a else 0.0,
            }
        )

    before_tokens = _total_trace_tokens_per_example(before)
    after_tokens = _total_trace_tokens_per_example(after)
    token_delta_pct = (
        round(((after_tokens - before_tokens) / before_tokens) * 100.0, 1)
        if before_tokens > 0
        else 0.0
    )

    return {
        "before_run_id": before.run_id,
        "after_run_id": after.run_id,
        "before_graph": before.graph_name,
        "after_graph": after.graph_name,
        "score_before": before.baseline_score,
        "score_after": after.baseline_score,
        "score_delta": round(after.baseline_score - before.baseline_score, 4),
        "tokens_before": round(before_tokens, 1),
        "tokens_after": round(after_tokens, 1),
        "token_delta_pct": token_delta_pct,
        "node_deltas": node_deltas,
    }
