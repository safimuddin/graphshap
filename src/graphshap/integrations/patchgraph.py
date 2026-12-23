"""Optional lazy bridge to PatchGraph (zero hard coupling in core GraphSHAP)."""

from __future__ import annotations

import importlib
import re
from typing import Any

from graphshap.verify import DoVerStatus, PatchCandidate, VerificationResult

_DIFF_PATH_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:[ab]/)?(.+)$", re.MULTILINE)


def validate_unified_diff_safety(diff_text: str) -> None:
    """Reject unified diffs attempting path traversal, .git writes, or symlink mode injection."""
    if re.search(r"(?m)^new file mode 120000\b|^old mode 120000\b|^new mode 120000\b", diff_text):
        raise ValueError("Refusing unified diff that creates or modifies a symlink (mode 120000).")
    for match in _DIFF_PATH_RE.finditer(diff_text):
        raw_path = match.group(1).strip()
        if raw_path == "/dev/null":
            continue
        if raw_path.startswith("/") or ".." in raw_path.split("/"):
            raise ValueError(f"Refusing unsafe diff path outside repository root: '{raw_path}'")
        if raw_path == ".git" or raw_path.startswith(".git/"):
            raise ValueError(f"Refusing diff targeting .git internals: '{raw_path}'")


def map_patchgraph_status(pg_status: str) -> tuple[DoVerStatus, bool]:
    """Map PatchGraph VerifiedPatchOutcome status to DoVer 4-state VerificationResult status."""
    if pg_status == "verified_pass":
        return "verified_pass", False
    if pg_status == "verified_fail":
        return "verified_fail", False
    if pg_status in {"pruned", "apply_error"}:
        return "invalid", False
    return "inconclusive", True


class PatchGraphVerifier:
    """Lazy adapter delegating unified_diff patch verification to PatchGraph's isolated sandbox."""

    def __init__(self, repo_path: str, test_command: list[str] | None = None) -> None:
        self.repo_path = repo_path
        self.test_command = test_command

    def _load_engine(self) -> Any:
        try:
            return importlib.import_module("patchgraph.engine")
        except ImportError as exc:
            raise ImportError(
                "PatchGraph is not installed. Install it (`pip install patchgraph`) or use "
                "GraphSHAP's built-in InProcessBranchExecutor + DoVerVerifier instead."
            ) from exc

    def verify(
        self,
        candidate: PatchCandidate,
        *,
        dataset: list[dict[str, Any]] | None = None,
        trials: int = 1,
        baseline_trials: int = 1,
        timeout_sec: float = 120.0,
    ) -> VerificationResult:
        if not candidate.unified_diff:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="invalid",
                substatus="missing_unified_diff",
                error="PatchGraphVerifier requires candidate.unified_diff.",
            )
        try:
            validate_unified_diff_safety(candidate.unified_diff)
        except ValueError as exc:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="invalid",
                substatus="unsafe_diff_rejected",
                error=str(exc),
            )

        engine = self._load_engine()
        outcome = engine.verify_patch(
            repo_path=self.repo_path,
            diff=candidate.unified_diff,
            test_command=self.test_command,
            timeout_sec=timeout_sec,
        )
        pg_status = str(getattr(outcome, "status", "runner_error"))
        dover_status, retryable = map_patchgraph_status(pg_status)
        return VerificationResult(
            candidate_id=candidate.candidate_id,
            status=dover_status,
            substatus=pg_status,
            retryable=retryable,
            error=getattr(outcome, "error", None),
        )
