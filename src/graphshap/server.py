"""Local FastAPI server for the GraphSHAP interactive causal heat-map UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

from graphshap.store import DEFAULT_DB_PATH, RunStore, diff_reports

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(db_path: str | Path = DEFAULT_DB_PATH) -> FastAPI:
    """Create a FastAPI application backed by a local RunStore SQLite database."""
    try:
        from importlib.metadata import version as _pkg_version

        pkg_ver = _pkg_version("graphshap")
    except Exception:
        pkg_ver = "0.4.5"
    store = RunStore(db_path)
    app = FastAPI(title="GraphSHAP", version=pkg_ver)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return STATIC_INDEX.read_text(encoding="utf-8")

    @app.get("/api/runs")
    def list_runs() -> dict[str, object]:
        return {"runs": store.list_runs()}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, object]:
        report = store.get(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return report.model_dump()

    @app.get("/api/runs/{run_id}/markdown", response_class=PlainTextResponse)
    def get_run_markdown(run_id: str) -> str:
        report = store.get(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return report.to_markdown()

    @app.get("/api/diff/{before_id}/{after_id}")
    def get_diff(before_id: str, after_id: str) -> dict[str, object]:
        before = store.get(before_id)
        after = store.get(after_id)
        if before is None or after is None:
            raise HTTPException(status_code=404, detail="One or both run IDs were not found.")
        return diff_reports(before, after)

    return app
