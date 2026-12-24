"""Pure-stdlib evaluation statistics and strict API budget guard for GraphSHAP cloud benchmarks."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field


class BudgetExceededError(RuntimeError):
    """Raised before dispatching any HTTP request that would exceed max_budget_usd."""


@dataclass(frozen=True)
class ModelPricing:
    """Published token pricing per 1M tokens (USD)."""

    input_per_m: float
    output_per_m: float
    cache_write_per_m: float
    cache_read_per_m: float
    min_cache_tokens: int = 512

    def estimate_cost(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        batch: bool = False,
    ) -> float:
        mult = 0.5 if batch else 1.0
        cost = (
            input_tokens * self.input_per_m
            + output_tokens * self.output_per_m
            + cache_write_tokens * self.cache_write_per_m
            + cache_read_tokens * self.cache_read_per_m
        ) / 1_000_000.0
        return cost * mult


DEFAULT_PRICING_TABLE: dict[str, ModelPricing] = {
    "claude-haiku-5-5": ModelPricing(
        input_per_m=0.10,
        output_per_m=0.50,
        cache_write_per_m=0.125,
        cache_read_per_m=0.01,
        min_cache_tokens=512,
    ),
    "claude-sonnet-5-6": ModelPricing(
        input_per_m=2.00,
        output_per_m=10.00,
        cache_write_per_m=2.50,
        cache_read_per_m=0.10,
        min_cache_tokens=512,
    ),
    "gpt-6-luna": ModelPricing(
        input_per_m=0.10,
        output_per_m=0.50,
        cache_write_per_m=0.125,
        cache_read_per_m=0.01,
        min_cache_tokens=1024,
    ),
}


def resolve_pricing(
    model: str,
    *,
    in_per_m: float | None = None,
    out_per_m: float | None = None,
    cache_write_per_m: float | None = None,
    cache_read_per_m: float | None = None,
    min_cache_tokens: int | None = None,
) -> ModelPricing:
    base = DEFAULT_PRICING_TABLE.get(model, DEFAULT_PRICING_TABLE["claude-haiku-5-5"])
    return ModelPricing(
        input_per_m=in_per_m if in_per_m is not None else base.input_per_m,
        output_per_m=out_per_m if out_per_m is not None else base.output_per_m,
        cache_write_per_m=cache_write_per_m if cache_write_per_m is not None else base.cache_write_per_m,
        cache_read_per_m=cache_read_per_m if cache_read_per_m is not None else base.cache_read_per_m,
        min_cache_tokens=min_cache_tokens if min_cache_tokens is not None else base.min_cache_tokens,
    )


@dataclass
class BudgetGuard:
    """Hard-abort spend guard tracking cumulative token usage and USD cost."""

    max_budget_usd: float
    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    spent_usd: float = 0.0
    calls: int = 0
    history: list[float] = field(default_factory=list)

    def check_before_call(self, est_cost_usd: float) -> None:
        if est_cost_usd < 0:
            raise ValueError(f"Estimated cost must be non-negative, got {est_cost_usd}")
        if self.spent_usd + est_cost_usd > self.max_budget_usd + 1e-12:
            raise BudgetExceededError(
                f"Projected spend ${self.spent_usd + est_cost_usd:.4f} exceeds "
                f"max_budget_usd=${self.max_budget_usd:.4f} "
                f"(spent=${self.spent_usd:.4f}, next_est=${est_cost_usd:.4f})."
            )

    def record(
        self,
        pricing: ModelPricing,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        batch: bool = False,
    ) -> float:
        cost = pricing.estimate_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_read_tokens=cache_read_tokens,
            batch=batch,
        )
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cache_write_tokens += cache_write_tokens
        self.cache_read_tokens += cache_read_tokens
        self.spent_usd += cost
        self.calls += 1
        self.history.append(cost)
        return cost


def wilson_ci(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Return (rate, ci_low, ci_high) using the Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}]")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test on discordant counts (b, c)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k_min = min(b, c)
    # Exact two-sided tail: 2 * sum_{k=0..k_min} C(n, k) * 0.5^n, capped at 1.0
    tail = math.fsum(math.comb(n, k) * (0.5 ** n) for k in range(k_min + 1))
    return min(1.0, 2.0 * tail)


def clustered_proportion_se(
    records: list[tuple[str, int]],
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Cluster-robust ratio-estimator SE grouped by cluster_id (e.g. user_task_id).

    Returns (rate, se_cluster, ci95_halfwidth).
    """
    if not records:
        return 0.0, 0.0, 0.0
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for cid, val in records:
        by_cluster[str(cid)].append(1 if val else 0)
    g = len(by_cluster)
    total_m = sum(len(vs) for vs in by_cluster.values())
    total_y = sum(sum(vs) for vs in by_cluster.values())
    p_hat = total_y / total_m
    if g <= 1:
        se_iid = math.sqrt(p_hat * (1.0 - p_hat) / max(1, total_m))
        return p_hat, se_iid, z * se_iid
    num = math.fsum((sum(vs) - p_hat * len(vs)) ** 2 for vs in by_cluster.values())
    var_cluster = (g / (g - 1.0)) * (num / (total_m * total_m))
    se_cluster = math.sqrt(max(0.0, var_cluster))
    return p_hat, se_cluster, z * se_cluster
