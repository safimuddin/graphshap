"""Decoupled 4-state DoVer verification protocols and standalone in-process verifier."""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from graphshap.adapters import GraphAdapter
from graphshap.masking import ExecutionContext
from graphshap.models import RolloutOutcome
from graphshap.vcr import ReplayFidelityError, UnstubbedSideEffectError

PatchKind = Literal["prune_node", "slice_key", "prompt_edit", "unified_diff", "custom"]
DoVerStatus = Literal["verified_pass", "verified_fail", "inconclusive", "invalid"]


class PatchCandidate(BaseModel):
    """A concrete graph optimization or repair candidate to verify counterfactually."""

    candidate_id: str
    kind: PatchKind
    target_nodes: list[str] = Field(default_factory=list)
    target_keys: list[str] = Field(default_factory=list)
    edge_key_masks: dict[str, list[str]] = Field(default_factory=dict)
    unified_diff: str | None = None
    parent_candidate_id: str | None = None
    rationale: str = ""


class BranchRunOutput(BaseModel):
    """Output of executing one isolated candidate or baseline trial."""

    scores: list[float]
    fulfilled: bool = True
    diverged: bool = False
    cost_usd: float = 0.0
    error: str | None = None
    substatus: str | None = None
    env_failure: bool = False


class VerificationResult(BaseModel):
    """DoVer 4-state verification outcome separating infra/flake errors from real regressions."""

    candidate_id: str
    status: DoVerStatus
    substatus: str = ""
    score_before: float = 0.0
    score_after: float = 0.0
    delta: float = 0.0
    mde: float = 0.0
    fulfillment_rate: float = 1.0
    fidelity_ok: bool = True
    cost_delta_usd: float = 0.0
    retryable: bool = False
    evidence: list[str] = Field(default_factory=list)
    error: str | None = None


@runtime_checkable
class BranchExecutor(Protocol):
    """Abstract execution backend (standalone in-process or external PatchGraph sandbox)."""

    supports_diff: bool
    supports_isolation: bool

    def execute_branch(
        self,
        candidate: PatchCandidate | None,
        *,
        dataset: list[dict[str, Any]],
        timeout_sec: float = 60.0,
    ) -> BranchRunOutput: ...

    def cleanup(self, candidate_id: str) -> None: ...


@runtime_checkable
class Verifier(Protocol):
    def verify(
        self,
        candidate: PatchCandidate,
        *,
        dataset: list[dict[str, Any]],
        trials: int = 3,
        baseline_trials: int = 3,
        timeout_sec: float = 60.0,
    ) -> VerificationResult: ...


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return mean, math.sqrt(max(0.0, var))


class InProcessBranchExecutor:
    """Zero-dependency standalone branch executor supporting prune_node and slice_key candidates."""

    supports_diff = False
    supports_isolation = False

    def __init__(
        self,
        adapter: GraphAdapter,
        scorer: Callable[[dict[str, Any], dict[str, Any]], float | RolloutOutcome],
        *,
        fulfillment_check: Callable[[dict[str, Any]], bool] | None = None,
        use_pointer_stubs: bool = True,
        vcr_tape: Any = None,
    ) -> None:
        self.adapter = adapter
        self.scorer = scorer
        self.fulfillment_check = fulfillment_check
        self.use_pointer_stubs = use_pointer_stubs
        self.vcr_tape = vcr_tape

    async def aexecute_branch(
        self,
        candidate: PatchCandidate | None,
        *,
        dataset: list[dict[str, Any]],
        timeout_sec: float = 60.0,
    ) -> BranchRunOutput:
        masked = frozenset(candidate.target_nodes) if (candidate and candidate.kind == "prune_node") else frozenset()
        edge_masks: dict[str, set[str]] = {}
        if candidate and candidate.edge_key_masks:
            edge_masks = {k: set(v) for k, v in candidate.edge_key_masks.items()}

        scores: list[float] = []
        fulfilled = True
        diverged = False
        total_cost = 0.0

        try:
            for ex in dataset:
                ctx = ExecutionContext(
                    masked_nodes=masked,
                    edge_key_masks=edge_masks,
                    use_memo=False,
                    mask_style="pointer_stub" if self.use_pointer_stubs else "empty",
                    vcr_tape=self.vcr_tape,
                )
                if self.vcr_tape is not None:
                    with self.vcr_tape.replay_scope():
                        out = await self.adapter.arun_once(ex, ctx)
                else:
                    out = await self.adapter.arun_once(ex, ctx)
                total_cost += ctx.total_cost_usd
                if ctx.diverged:
                    diverged = True
                if self.fulfillment_check is not None and not self.fulfillment_check(out):
                    fulfilled = False
                raw_res = self.scorer(ex, out)
                if isinstance(raw_res, RolloutOutcome):
                    if raw_res.status == "environment_failure":
                        return BranchRunOutput(
                            scores=[],
                            fulfilled=False,
                            error=raw_res.reason or "environment_failure",
                            substatus="environment_failure",
                            env_failure=True,
                        )
                    scores.append(raw_res.quality_value())
                else:
                    scores.append(float(raw_res))
        except (ConnectionError, TimeoutError, OSError) as exc:
            return BranchRunOutput(
                scores=[],
                fulfilled=False,
                error=str(exc),
                substatus="environment_failure",
                env_failure=True,
            )
        except (UnstubbedSideEffectError, ValueError, TypeError) as exc:
            return BranchRunOutput(scores=[], fulfilled=False, error=str(exc), substatus="invalid")
        except ReplayFidelityError as exc:
            return BranchRunOutput(
                scores=[], fulfilled=False, error=str(exc), substatus="fidelity_drift"
            )

        return BranchRunOutput(
            scores=scores,
            fulfilled=fulfilled,
            diverged=diverged,
            cost_usd=total_cost,
            substatus="ok",
        )

    def execute_branch(
        self,
        candidate: PatchCandidate | None,
        *,
        dataset: list[dict[str, Any]],
        timeout_sec: float = 60.0,
    ) -> BranchRunOutput:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.aexecute_branch(candidate, dataset=dataset, timeout_sec=timeout_sec)
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                self.aexecute_branch(candidate, dataset=dataset, timeout_sec=timeout_sec),
            ).result()

    def cleanup(self, candidate_id: str) -> None:
        return None


class DoVerVerifier:
    """4-state DoVer verifier comparing N >= 3 candidate trials against M >= 3 null trials."""

    def __init__(
        self,
        executor: BranchExecutor,
        *,
        delta_min: float = 0.02,
        min_fulfillment_rate: float = 0.67,
    ) -> None:
        self.executor = executor
        self.delta_min = delta_min
        self.min_fulfillment_rate = min_fulfillment_rate

    def verify(
        self,
        candidate: PatchCandidate,
        *,
        dataset: list[dict[str, Any]],
        trials: int = 3,
        baseline_trials: int = 3,
        timeout_sec: float = 60.0,
    ) -> VerificationResult:
        if candidate.kind == "unified_diff" and not self.executor.supports_diff:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="invalid",
                substatus="unsupported_diff_executor",
                retryable=False,
                error="Configured BranchExecutor does not support unified_diff patches; attach PatchGraphExecutor.",
            )

        base_scores: list[float] = []
        base_costs: list[float] = []
        base_env_failures = 0
        for _ in range(max(1, baseline_trials)):
            b = self.executor.execute_branch(None, dataset=dataset, timeout_sec=timeout_sec)
            if b.env_failure or b.substatus == "environment_failure":
                base_env_failures += 1
                continue
            if b.error:
                return VerificationResult(
                    candidate_id=candidate.candidate_id,
                    status="inconclusive",
                    substatus="baseline_error",
                    retryable=True,
                    error=b.error,
                )
            base_scores.append(sum(b.scores) / len(b.scores) if b.scores else 0.0)
            base_costs.append(b.cost_usd)

        min_valid_base = 2 if baseline_trials >= 2 else 1
        if len(base_scores) < min_valid_base:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="invalid",
                substatus="environment_failure",
                retryable=True,
                error=f"environment_failure: only {len(base_scores)}/{baseline_trials} valid baseline trials ({base_env_failures} infra failures).",
            )

        mu0, s0 = _mean_std(base_scores)
        mde = max(self.delta_min, 2.0 * s0)
        mean_base_cost = sum(base_costs) / len(base_costs) if base_costs else 0.0

        cand_scores: list[float] = []
        cand_costs: list[float] = []
        fulfilled_count = 0
        diverged_count = 0
        cand_env_failures = 0

        for _ in range(max(1, trials)):
            r = self.executor.execute_branch(candidate, dataset=dataset, timeout_sec=timeout_sec)
            if r.env_failure or r.substatus == "environment_failure":
                cand_env_failures += 1
                continue
            if r.substatus == "invalid":
                return VerificationResult(
                    candidate_id=candidate.candidate_id,
                    status="invalid",
                    substatus="apply_or_guard_error",
                    score_before=round(mu0, 4),
                    mde=round(mde, 4),
                    retryable=False,
                    error=r.error,
                )
            if r.substatus == "fidelity_drift":
                return VerificationResult(
                    candidate_id=candidate.candidate_id,
                    status="inconclusive",
                    substatus="replay_fidelity_error",
                    score_before=round(mu0, 4),
                    mde=round(mde, 4),
                    fidelity_ok=False,
                    retryable=True,
                    error=r.error,
                )
            if r.fulfilled:
                fulfilled_count += 1
            if r.diverged:
                diverged_count += 1
            cand_scores.append(sum(r.scores) / len(r.scores) if r.scores else 0.0)
            cand_costs.append(r.cost_usd)

        self.executor.cleanup(candidate.candidate_id)

        min_valid_cand = 2 if trials >= 2 else 1
        if len(cand_scores) < min_valid_cand:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="invalid",
                substatus="environment_failure",
                score_before=round(mu0, 4),
                mde=round(mde, 4),
                retryable=True,
                error=f"environment_failure: only {len(cand_scores)}/{trials} valid candidate trials ({cand_env_failures} infra failures).",
            )

        f_rate = fulfilled_count / max(1, len(cand_scores))
        mu1, _ = _mean_std(cand_scores)
        delta = mu1 - mu0
        cost_delta = (sum(cand_costs) / len(cand_costs) if cand_costs else 0.0) - mean_base_cost

        evidence = [
            f"baseline={mu0:.4f} (sigma0={s0:.4f}, mde={mde:.4f})",
            f"candidate={mu1:.4f} (delta={delta:+.4f}, cost_delta={cost_delta:+.6f})",
            f"fulfillment_rate={f_rate:.2f}, diverged_trials={diverged_count}/{trials}",
        ]

        if f_rate < self.min_fulfillment_rate:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="inconclusive",
                substatus="intervention_unfulfilled",
                score_before=round(mu0, 4),
                score_after=round(mu1, 4),
                delta=round(delta, 4),
                mde=round(mde, 4),
                fulfillment_rate=round(f_rate, 3),
                cost_delta_usd=round(cost_delta, 6),
                retryable=True,
                evidence=evidence,
            )

        if diverged_count > 0:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="verified_fail",
                substatus="cycle_divergence",
                score_before=round(mu0, 4),
                score_after=round(mu1, 4),
                delta=round(delta, 4),
                mde=round(mde, 4),
                fulfillment_rate=round(f_rate, 3),
                cost_delta_usd=round(cost_delta, 6),
                evidence=evidence,
            )

        if delta >= mde:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="verified_pass",
                substatus="improved_above_mde",
                score_before=round(mu0, 4),
                score_after=round(mu1, 4),
                delta=round(delta, 4),
                mde=round(mde, 4),
                fulfillment_rate=round(f_rate, 3),
                cost_delta_usd=round(cost_delta, 6),
                evidence=evidence,
            )

        # For pruning candidates, preserving quality within MDE while reducing cost also passes
        if candidate.kind in {"prune_node", "slice_key"} and delta >= -mde and cost_delta <= 0:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                status="verified_pass",
                substatus="parity_cost_reduction",
                score_before=round(mu0, 4),
                score_after=round(mu1, 4),
                delta=round(delta, 4),
                mde=round(mde, 4),
                fulfillment_rate=round(f_rate, 3),
                cost_delta_usd=round(cost_delta, 6),
                evidence=evidence,
            )

        return VerificationResult(
            candidate_id=candidate.candidate_id,
            status="verified_fail",
            substatus="refuted_below_mde",
            score_before=round(mu0, 4),
            score_after=round(mu1, 4),
            delta=round(delta, 4),
            mde=round(mde, 4),
            fulfillment_rate=round(f_rate, 3),
            cost_delta_usd=round(cost_delta, 6),
            evidence=evidence,
        )
