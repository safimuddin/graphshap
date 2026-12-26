"""Exact, Adaptive LOO-to-Shapley Gate, Paired KernelSHAP (pure Python), and Monte Carlo attribution."""

from __future__ import annotations

import asyncio
import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from graphshap.adapters import GraphAdapter
from graphshap.idg import (
    DominatorAnalysis,
    compute_biconnected_components,
    compute_dominator_analysis,
    compute_tarjan_sccs,
    maximal_antichain,
    minimal_antichain,
    topological_order_nodes,
    transitive_reduction_parents,
)
from graphshap.masking import ExecutionContext, MaskStyle, MemoEntry
from graphshap.models import IDGEdge, NodeAttribution, RolloutOutcome, TopologyEdge, TraceEvent
from graphshap.tokens import PricingModel

ScorerFn = Callable[[dict[str, Any], dict[str, Any]], float]
AttributionMode = Literal["adaptive", "exact", "block_exact", "kernelshap", "monte_carlo", "loo"]


def shared_leading_prefix_bits(a: int, b: int, n_bits: int) -> int:
    """Count matching leading bits from MSB (earliest topological node) down to first flip."""
    count = 0
    for bit in range(n_bits - 1, -1, -1):
        if ((a >> bit) & 1) == ((b >> bit) & 1):
            count += 1
        else:
            break
    return count


def reverse_topo_gray_code_masks(
    nodes: list[str],
    edges: list[tuple[str, str]] | None = None,
) -> tuple[list[str], list[int]]:
    """Map binary-reflected Gray code onto reverse topological order (bit 0 = latest, bit N-1 = earliest)."""
    topo = topological_order_nodes(nodes, edges or []) if edges else list(nodes)
    # Append any node missing from topo defensively
    seen = set(topo)
    for n in nodes:
        if n not in seen:
            topo.append(n)
    bit_order = list(reversed(topo))
    n = len(bit_order)
    masks = [k ^ (k >> 1) for k in range(1 << n)] if n > 0 else [0]
    return bit_order, masks


def order_masks_prefix_walk(
    masks: Sequence[int],
    n_bits: int,
    *,
    start_mask: int | None = None,
) -> list[int]:
    """Deterministic Prefix-Weighted Nearest-Neighbor Walk starting from FULL = (1<<N)-1."""
    unique: list[int] = list(dict.fromkeys(int(m) for m in masks))
    if len(unique) <= 1:
        return unique
    full = (1 << n_bits) - 1
    preferred_start = start_mask if start_mask is not None else full
    if preferred_start in unique:
        curr = preferred_start
        unique.remove(curr)
    else:
        curr = max(unique, key=lambda m: (shared_leading_prefix_bits(preferred_start, m, n_bits), -m))
        unique.remove(curr)
    ordered = [curr]
    remaining = set(unique)
    while remaining:
        nxt = max(
            remaining,
            key=lambda m: (
                shared_leading_prefix_bits(curr, m, n_bits),
                -(curr ^ m).bit_count(),
                -m,
            ),
        )
        remaining.remove(nxt)
        ordered.append(nxt)
        curr = nxt
    return ordered


def compute_mask_order_telemetry(masks: Sequence[int], n_bits: int) -> tuple[float, float]:
    """Return (avg_hamming_step, avg_shared_prefix_nodes) across consecutive mask evaluations."""
    if len(masks) < 2:
        return 0.0, float(n_bits)
    h_sum = 0
    p_sum = 0
    steps = len(masks) - 1
    for i in range(steps):
        h_sum += (masks[i] ^ masks[i + 1]).bit_count()
        p_sum += shared_leading_prefix_bits(masks[i], masks[i + 1], n_bits)
    return round(h_sum / steps, 4), round(p_sum / steps, 4)

# Two-sided 95% Student-t critical values for df = 1..30 (falls back to 1.96 for df > 30)
_T95_TABLE: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_crit_95(df: float) -> float:
    if df <= 0:
        return 1.96
    k = max(1, int(round(df)))
    return _T95_TABLE.get(k, 1.96)


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Pure-Python two-sided Student-t p-value via Simpson's numerical integration (no scipy)."""
    t_abs = abs(t_stat)
    if not math.isfinite(t_abs):
        return 0.0
    if t_abs == 0.0:
        return 1.0
    nu = max(1.0, float(df))
    # For very large df, Student-t matches standard normal closely
    if nu >= 200.0:
        return max(0.0, min(1.0, math.erfc(t_abs / math.sqrt(2.0))))
    # PDF normalization constant: Gamma((nu+1)/2) / (sqrt(nu*pi) * Gamma(nu/2))
    log_c = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
    c = math.exp(log_c)
    exp_p = -(nu + 1.0) / 2.0

    def _pdf(x: float) -> float:
        return c * math.pow(1.0 + (x * x) / nu, exp_p)

    # Composite Simpson's rule over [0, t_abs]
    n_steps = 128 if t_abs <= 12.0 else 256
    h = t_abs / n_steps
    acc = _pdf(0.0) + _pdf(t_abs)
    for i in range(1, n_steps):
        w = 4.0 if (i % 2 == 1) else 2.0
        acc += w * _pdf(i * h)
    cdf_half = acc * (h / 3.0)
    return max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))


def benjamini_hochberg(p_values: Sequence[float], q: float = 0.10) -> tuple[list[float], list[bool]]:
    """Benjamini-Hochberg FDR adjustment returning (q_values, rejected_flags)."""
    m = len(p_values)
    if m == 0:
        return [], []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adj = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, pval = indexed[rank_rev]
        rank = rank_rev + 1
        candidate = min(1.0, (m / rank) * pval)
        running_min = min(running_min, candidate)
        adj[orig_idx] = running_min
    rejected = [val <= q for val in adj]
    return adj, rejected


def _mean_var_se(values: Sequence[float]) -> tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0, 0.0
    var = math.fsum((x - mean) ** 2 for x in values) / (n - 1)
    var = max(0.0, var)
    return mean, var, math.sqrt(var / n)


def _cholesky_solve(a_mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve symmetric positive-definite system A x = rhs via Cholesky in pure Python."""
    n = len(rhs)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                diag = a_mat[i][i] - s
                if diag <= 1e-14:
                    return None
                low[i][j] = math.sqrt(diag)
            else:
                low[i][j] = (a_mat[i][j] - s) / low[j][j]

    # Forward substitution: L y = rhs
    y = [0.0] * n
    for i in range(n):
        s = math.fsum(low[i][k] * y[k] for k in range(i))
        y[i] = (rhs[i] - s) / low[i][i]

    # Back substitution: L^T x = y
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = math.fsum(low[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - s) / low[i][i]
    return x


def nodes_to_mask(active_nodes: frozenset[str], node_to_bit: dict[str, int]) -> int:
    """Encode an active node subset into a canonical integer bitmask."""
    mask = 0
    for u in active_nodes:
        bit = node_to_bit.get(u)
        if bit is not None:
            mask |= 1 << bit
    return mask


def mask_to_nodes(mask: int, ordered_nodes: Sequence[str]) -> frozenset[str]:
    """Decode a canonical integer bitmask back into a node subset."""
    return frozenset(u for i, u in enumerate(ordered_nodes) if (mask >> i) & 1)


@dataclass
class CoalitionCache:
    """Canonical bitmask-keyed cache hard-capping distinct coalitions at <= 2^N per seed_idx."""

    ordered_nodes: list[str]
    _entries: dict[tuple[int, int], CoalitionStats] = field(default_factory=dict)
    hits: int = 0

    def __post_init__(self) -> None:
        self._node_to_bit: dict[str, int] = {u: i for i, u in enumerate(self.ordered_nodes)}

    def key(self, active_nodes: frozenset[str], seed_idx: int = 0) -> tuple[int, int]:
        return (nodes_to_mask(active_nodes, self._node_to_bit), int(seed_idx))

    def get(self, active_nodes: frozenset[str], seed_idx: int = 0) -> CoalitionStats | None:
        st = self._entries.get(self.key(active_nodes, seed_idx))
        if st is not None:
            self.hits += 1
        return st

    def get_by_mask(self, mask: int, seed_idx: int = 0) -> CoalitionStats | None:
        st = self._entries.get((int(mask), int(seed_idx)))
        if st is not None:
            self.hits += 1
        return st

    def put(self, active_nodes: frozenset[str], stats: CoalitionStats, seed_idx: int = 0) -> None:
        self._entries[self.key(active_nodes, seed_idx)] = stats

    def distinct_masks(self, seed_idx: int = 0) -> set[int]:
        return {m for (m, s) in self._entries if s == seed_idx}

    def __len__(self) -> int:
        return len(self._entries)


def mgs_qr_solve(
    a_mat: list[list[float]],
    b_vec: list[float],
    *,
    singularity_tol: float = 1e-10,
) -> tuple[list[float] | None, str]:
    """Solve overdetermined linear least squares min ||A x - b||_2 via Modified Gram-Schmidt QR.

    Returns (solution, 'mgs_qr') or (None, 'singular:col=j') if rank-deficient or underdetermined.
    """
    m = len(a_mat)
    if m == 0:
        return None, "underdetermined:rows=0"
    p = len(a_mat[0])
    if p == 0:
        return [], "mgs_qr"
    if m < p:
        return None, f"underdetermined:rows={m}<cols={p}"

    # Copy columns into Q working matrix (p columns of length m)
    cols = [[a_mat[i][j] for i in range(m)] for j in range(p)]
    max_col_norm = max((math.sqrt(math.fsum(x * x for x in c)) for c in cols), default=0.0)
    tol = singularity_tol * max(1.0, max_col_norm)

    q_cols: list[list[float]] = []
    r_mat = [[0.0] * p for _ in range(p)]

    for j in range(p):
        v = list(cols[j])
        for i in range(j):
            qi = q_cols[i]
            rij = math.fsum(qi[row] * v[row] for row in range(m))
            r_mat[i][j] = rij
            for row in range(m):
                v[row] -= rij * qi[row]
        norm_v = math.sqrt(math.fsum(x * x for x in v))
        if norm_v <= tol:
            return None, f"singular:col={j}"
        r_mat[j][j] = norm_v
        q_cols.append([x / norm_v for x in v])

    # y = Q^T b
    y = [math.fsum(q_cols[j][row] * b_vec[row] for row in range(m)) for j in range(p)]

    # Back substitution: R x = y
    x = [0.0] * p
    for j in range(p - 1, -1, -1):
        s = math.fsum(r_mat[j][k] * x[k] for k in range(j + 1, p))
        x[j] = (y[j] - s) / r_mat[j][j]
    return x, "mgs_qr"


def solve_substituted_wls(
    masks: Sequence[int],
    values: Sequence[float],
    weights: Sequence[float],
    n_players: int,
    delta: float,
    *,
    v_empty: float = 0.0,
) -> tuple[list[float], str]:
    """Eliminate Big-M by exact substitution phi_0 = delta - sum_{j=1}^{N-1} phi_j + MGS QR.

    Falls back to adaptive Levenberg-Marquardt ridge (1e-10 * tr(A)/p, x10 per retry) ONLY when
    the reduced (N-1)-column system is collinear or underdetermined. Guarantees exact efficiency.
    """
    if n_players <= 0:
        return [], "mgs_qr"
    if n_players == 1:
        return [float(delta)], "mgs_qr"

    p = n_players - 1
    weighted_x: list[list[float]] = []
    weighted_y: list[float] = []
    full_mask = (1 << n_players) - 1

    for mask, val, w in zip(masks, values, weights):
        # Empty and Full masks are enforced identically by substitution — no Big-M penalty rows!
        if mask == 0 or mask == full_mask or w <= 0.0:
            continue
        sw = math.sqrt(w)
        z0 = float(mask & 1)
        row = [sw * (float((mask >> j) & 1) - z0) for j in range(1, n_players)]
        rhs = sw * ((val - v_empty) - z0 * delta)
        weighted_x.append(row)
        weighted_y.append(rhs)

    # 1. Try exact Modified Gram-Schmidt QR on W^(1/2) X_tilde
    sol_rest, status = mgs_qr_solve(weighted_x, weighted_y)
    if sol_rest is not None:
        phi0 = delta - math.fsum(sol_rest)
        return [phi0, *sol_rest], status

    # 2. Collinear/underdetermined fallback: adaptive Levenberg-Marquardt ridge on G = A^T A
    g_mat = [[0.0] * p for _ in range(p)]
    rhs_vec = [0.0] * p
    for row, ry in zip(weighted_x, weighted_y):
        for i in range(p):
            ri = row[i]
            rhs_vec[i] += ri * ry
            for j in range(p):
                g_mat[i][j] += ri * row[j]

    tr_scale = max(1e-12, math.fsum(g_mat[i][i] for i in range(p)) / p)
    mult = 1e-10
    while mult <= 1.0 + 1e-12:
        lam = mult * tr_scale
        reg = [[g_mat[i][j] + (lam if i == j else 0.0) for j in range(p)] for i in range(p)]
        sol_lm = _cholesky_solve(reg, rhs_vec)
        if sol_lm is not None:
            phi0 = delta - math.fsum(sol_lm)
            return [phi0, *sol_lm], f"ridge_lm:{lam:.2e}"
        mult *= 10.0

    # Ultimate equal-split safeguard preserving exact efficiency
    eq = delta / n_players
    return [eq] * n_players, "ridge_lm:fallback_equal"


def welch_satterthwaite_df(var1: float, n1: int, var2: float, n2: int) -> float:
    """Compute Welch-Satterthwaite effective degrees of freedom for two-sample variance."""
    if n1 < 2 and n2 < 2:
        return 1.0
    a = (max(0.0, var1) / max(1, n1)) if n1 >= 2 else 0.0
    b = (max(0.0, var2) / max(1, n2)) if n2 >= 2 else 0.0
    num = (a + b) ** 2
    denom = ((a * a) / (n1 - 1) if n1 >= 2 and a > 0 else 0.0) + (
        (b * b) / (n2 - 1) if n2 >= 2 and b > 0 else 0.0
    )
    if denom <= 1e-18:
        return float(max(1, (n1 - 1) + (n2 - 1)))
    return max(1.0, num / denom)


def solve_kkt_wls(
    a_mat: list[list[float]],
    b_vec: list[float],
    constraint_sum: float,
) -> list[float]:
    """Closed-form KKT-constrained WLS: min 0.5 ||W^(1/2)(r - X psi)||^2 s.t. 1^T psi = constraint_sum.

    Uses geometric isotropic ridge fallback preserving exact sum constraint to machine precision.
    """
    d = len(b_vec)
    if d == 0:
        return []
    if d == 1:
        return [constraint_sum]

    diag_max = max((abs(a_mat[i][i]) for i in range(d)), default=0.0)
    if diag_max <= 1e-14:
        return [constraint_sum / d for _ in range(d)]

    trace_scale = max(1e-12, math.fsum(a_mat[i][i] for i in range(d)) / d)
    ones = [1.0] * d

    # Progressive Levenberg-Marquardt ridge fallback: 1e-10 -> 1e-8 -> 1e-6 -> 1e-4 (+ emergency safety nets)
    for ridge_mult in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
        lam = ridge_mult * trace_scale
        reg = [
            [a_mat[i][j] + (lam if i == j else 0.0) for j in range(d)]
            for i in range(d)
        ]
        psi_free = _cholesky_solve(reg, b_vec)
        u = _cholesky_solve(reg, ones)
        if psi_free is None or u is None:
            continue
        denom = math.fsum(u)
        if abs(denom) <= 1e-14:
            continue
        corr = (constraint_sum - math.fsum(psi_free)) / denom
        return [psi_free[i] + u[i] * corr for i in range(d)]

    # Ultimate fallback: equal split preserving exact efficiency
    return [constraint_sum / d for _ in range(d)]


@dataclass
class CoalitionStats:
    """Dual-channel (quality, divergence) summary for one evaluated coalition."""

    qual_mean: float
    qual_se: float
    div_mean: float
    div_se: float
    trial_means: list[float]


def normalize_outcome(raw: float | RolloutOutcome) -> RolloutOutcome:
    """Normalize a plain float scorer return or structured RolloutOutcome into RolloutOutcome."""
    if isinstance(raw, RolloutOutcome):
        return raw
    val = float(raw)
    return RolloutOutcome(
        raw_score=val,
        score=val,
        status="success" if val > 0.0 else "task_failure",
    )


@dataclass
class CoalitionRunner:
    """Evaluates node coalitions asynchronously with optional memoization, trials, and divergence tracking."""

    adapter: GraphAdapter
    dataset: list[dict[str, Any]]
    scorer: ScorerFn
    profiled_nodes: list[str]
    baseline_stubs: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = field(default_factory=dict)
    empirical_pool: dict[str, list[Any]] = field(default_factory=dict)
    mask_style: MaskStyle = "empty"
    trials: int = 1
    concurrency: int = 4
    use_memo: bool = False  # OFF by default so stochastic LLM variance is never collapsed
    recursion_limit: int = 40
    pricing_model: PricingModel | None = None
    cost_per_1k_input_tokens: float = 0.0005
    cost_per_1k_output_tokens: float = 0.0015
    recorded_gotos: dict[tuple[str, int, int], Any] = field(default_factory=dict)
    memo_cache: dict[tuple[str, str], MemoEntry] = field(default_factory=dict)
    coalition_scores: dict[frozenset[str], float] = field(default_factory=dict)
    coalition_stats: dict[frozenset[str], CoalitionStats] = field(default_factory=dict)
    total_graph_runs: int = 0
    total_cache_hits: int = 0
    total_live_executions: int = 0
    total_tokens_saved: int = 0
    total_cost_usd: float = 0.0
    total_divergences: int = 0
    env_failure_count: int = 0
    excluded_coalitions: int = 0
    max_env_retries: int = 1
    env_exception_types: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError, OSError)
    sigma_null: float = 0.0
    vcr_tape: Any = None
    seed_idx: int = 0
    coalition_cache: CoalitionCache | None = None

    def __post_init__(self) -> None:
        if self.coalition_cache is None:
            self.coalition_cache = CoalitionCache(list(self.profiled_nodes))

    def _make_ctx(
        self,
        masked: frozenset[str],
        edge_key_masks: dict[str, set[str]] | None,
        example_index: int,
        trial_idx: int,
        *,
        force_no_memo: bool = False,
    ) -> ExecutionContext:
        allow_memo = self.use_memo and (trial_idx == 0) and (not force_no_memo)
        return ExecutionContext(
            masked_nodes=masked,
            edge_key_masks=edge_key_masks or {},
            baseline_stubs=self.baseline_stubs,
            empirical_pool=self.empirical_pool,
            mask_style=self.mask_style,
            example_index=example_index,
            recorded_gotos=self.recorded_gotos,
            memo_cache=self.memo_cache,
            use_memo=allow_memo,
            recursion_limit=self.recursion_limit,
            pricing_model=self.pricing_model,
            cost_per_1k_input_tokens=self.cost_per_1k_input_tokens,
            cost_per_1k_output_tokens=self.cost_per_1k_output_tokens,
            vcr_tape=self.vcr_tape,
        )

    def _accumulate_ctx(self, ctx: ExecutionContext) -> None:
        self.total_graph_runs += 1
        self.total_cache_hits += ctx.cache_hits
        self.total_live_executions += ctx.live_executions
        self.total_tokens_saved += ctx.tokens_saved
        self.total_cost_usd += ctx.total_cost_usd
        if ctx.diverged:
            self.total_divergences += 1

    async def aevaluate(
        self,
        active_nodes: frozenset[str],
        edge_key_masks: dict[str, set[str]] | None = None,
        record_trace: bool = False,
        n_trials: int | None = None,
        *,
        force_fresh: bool = False,
    ) -> tuple[float, list[TraceEvent]]:
        """Run the graph asynchronously over the dataset with canonical (mask, seed_idx) caching."""
        use_cache = (edge_key_masks is None) and (not record_trace) and (not force_fresh)
        if use_cache and self.coalition_cache is not None:
            hit_st = self.coalition_cache.get(active_nodes, self.seed_idx)
            if hit_st is not None:
                return hit_st.qual_mean, []
        if use_cache and active_nodes in self.coalition_scores:
            return self.coalition_scores[active_nodes], []

        eff_trials = max(1, n_trials if n_trials is not None else self.trials)
        masked = frozenset(n for n in self.profiled_nodes if n not in active_nodes)
        sem = asyncio.Semaphore(max(1, self.concurrency))

        async def _run_one(
            trial_idx: int, ex_idx: int, example: dict[str, Any]
        ) -> tuple[int, RolloutOutcome, list[TraceEvent]]:
            async with sem:
                last_err: str | None = None
                for attempt in range(max(0, self.max_env_retries) + 1):
                    ctx = self._make_ctx(
                        masked,
                        edge_key_masks,
                        ex_idx,
                        trial_idx,
                        force_no_memo=force_fresh or (attempt > 0),
                    )
                    try:
                        if self.vcr_tape is not None:
                            with self.vcr_tape.replay_scope():
                                output = await self.adapter.arun_once(example, ctx)
                        else:
                            output = await self.adapter.arun_once(example, ctx)
                        self._accumulate_ctx(ctx)
                        if ctx.diverged:
                            outcome = RolloutOutcome(
                                raw_score=0.0,
                                score=0.0,
                                diverged=True,
                                error_type=ctx.error_type,
                                status="task_failure",
                            )
                        else:
                            raw_res = self.scorer(example, output)
                            norm = normalize_outcome(raw_res)
                            if norm.status == "environment_failure":
                                last_err = norm.reason or "environment_failure"
                                if attempt < max(0, self.max_env_retries):
                                    continue
                                self.env_failure_count += 1
                                return trial_idx, norm, []
                            outcome = RolloutOutcome(
                                raw_score=norm.quality_value(),
                                score=norm.quality_value(),
                                diverged=norm.diverged,
                                error_type=norm.error_type or ctx.error_type,
                                status=norm.status,
                                reason=norm.reason,
                            )
                        trace = list(ctx.trace_events) if (record_trace and trial_idx == 0) else []
                        return trial_idx, outcome, trace
                    except self.env_exception_types as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                        if attempt < max(0, self.max_env_retries):
                            continue
                        self.env_failure_count += 1
                        return (
                            trial_idx,
                            RolloutOutcome(
                                raw_score=0.0,
                                score=None,
                                status="environment_failure",
                                error_type=type(exc).__name__,
                                reason=last_err,
                            ),
                            [],
                        )
                self.env_failure_count += 1
                return (
                    trial_idx,
                    RolloutOutcome(
                        raw_score=0.0,
                        score=None,
                        status="environment_failure",
                        reason=last_err or "environment_failure",
                    ),
                    [],
                )

        tasks = [
            _run_one(t_idx, ex_idx, example)
            for t_idx in range(eff_trials)
            for ex_idx, example in enumerate(self.dataset)
        ]
        results = await asyncio.gather(*tasks)

        per_trial_qual: dict[int, list[float]] = {}
        per_trial_div: dict[int, list[float]] = {}
        collected_trace: list[TraceEvent] = []
        valid_count = 0
        for t_idx, outcome, tr in results:
            if outcome.status == "environment_failure":
                continue
            valid_count += 1
            per_trial_qual.setdefault(t_idx, []).append(outcome.quality_value())
            per_trial_div.setdefault(t_idx, []).append(outcome.divergence_value())
            if tr:
                collected_trace.extend(tr)

        if valid_count == 0:
            self.excluded_coalitions += 1
            return 0.0, []

        trial_q_means = [
            math.fsum(per_trial_qual[t]) / len(per_trial_qual[t])
            for t in sorted(per_trial_qual)
        ]
        trial_d_means = [
            math.fsum(per_trial_div[t]) / len(per_trial_div[t])
            for t in sorted(per_trial_div)
        ]
        q_mean, _, q_se = _mean_var_se(trial_q_means)
        d_mean, _, d_se = _mean_var_se(trial_d_means)

        if edge_key_masks is None:
            stats = CoalitionStats(
                qual_mean=q_mean,
                qual_se=q_se,
                div_mean=d_mean,
                div_se=d_se,
                trial_means=trial_q_means,
            )
            self.coalition_scores[active_nodes] = q_mean
            self.coalition_stats[active_nodes] = stats
            if self.coalition_cache is not None:
                self.coalition_cache.put(active_nodes, stats, self.seed_idx)
        return q_mean, collected_trace

    def evaluate(
        self,
        active_nodes: frozenset[str],
        edge_key_masks: dict[str, set[str]] | None = None,
        record_trace: bool = False,
        n_trials: int | None = None,
        *,
        force_fresh: bool = False,
    ) -> tuple[float, list[TraceEvent]]:
        """Thin sync wrapper around aevaluate()."""
        return asyncio.run(
            self.aevaluate(
                active_nodes=active_nodes,
                edge_key_masks=edge_key_masks,
                record_trace=record_trace,
                n_trials=n_trials,
                force_fresh=force_fresh,
            )
        )


def _clip_ci(low: float, high: float, bounds: tuple[float, float] | None) -> tuple[float, float]:
    if bounds is None:
        return low, high
    lo_b, hi_b = bounds
    span = hi_b - lo_b
    # Marginal contributions in a [0,1] game lie in [-span, +span]
    return max(-span, low), min(span, high)


def _pooled_residual_variance_and_df(runner: CoalitionRunner) -> tuple[float | None, float]:
    """Pool within-coalition residual variance across multi-trial coalitions to lift small-K df."""
    df_sum = 0.0
    sse = 0.0
    for st in runner.coalition_stats.values():
        k = len(st.trial_means)
        if k >= 2:
            sse += math.fsum((x - st.qual_mean) ** 2 for x in st.trial_means)
            df_sum += (k - 1)
    if df_sum < 1.0:
        return None, max(1.0, float(runner.trials - 1))
    return max(0.0, sse / df_sum), df_sum


def _classify_node(
    phi: float,
    loo: float,
    avg_tokens: float,
    avg_latency_ms: float,
    threshold: float,
    method: str,
    ci_low: float = 0.0,
    ci_high: float = 0.0,
    std_error: float = 0.0,
    fdr_rejected: bool | None = None,
    is_structural_bottleneck: bool = False,
    *,
    execution_count: int = 1,
    query_count: int = 1,
    min_pruning_queries: int = 10,
    is_terminal_sink: bool = False,
    is_protected: bool = False,
    protected_reason: str | None = None,
) -> tuple[str, str]:
    # Rule 0: explicit protected node is never a prune candidate
    if is_protected:
        why = protected_reason or "explicitly protected node"
        return (
            "PROTECTED",
            f"PROTECTED ({why}): excluded from pruning candidates regardless of replay attribution (phi={phi:+.3f}).",
        )
    # Rule 1: never mark an unexercised branch as prunable
    if execution_count == 0:
        return (
            "unexercised",
            f"Ran on 0/{max(1, query_count)} queries; do not prune without branch-covering inputs.",
        )

    # Under noisy sampling (SE > 0), do not call a node harmful unless CI excludes 0 (and BH FDR passes when applied) or LOO confirms harm
    fdr_ok = (fdr_rejected is None) or fdr_rejected
    ci_confirms_harm = (std_error <= 1e-9) or (ci_high < 0.0 and fdr_ok) or (loo < -threshold)
    ci_confirms_help = (std_error <= 1e-9) or (ci_low > 0.0 and fdr_ok) or (loo > threshold)

    if phi < -threshold and ci_confirms_harm:
        return (
            "harmful",
            f"Prune or isolate: degrades output quality (phi={phi:+.3f}) while spending "
            f"~{avg_tokens:.0f} tokens ({avg_latency_ms:.1f}ms). Inspect Context Slicer for poisoning keys.",
        )
    if phi > threshold and ci_confirms_help:
        return (
            "essential",
            f"Keep: positive causal lift (phi={phi:+.3f}, LOO={loo:+.3f}).",
        )
    if method in {"monte_carlo", "kernelshap", "adaptive_kernelshap"} and loo < -threshold:
        return (
            "harmful",
            f"Prune or isolate: harmful under Leave-One-Out (LOO={loo:+.3f}, est phi={phi:+.3f}; "
            "increase max_replays for tighter Shapley confidence).",
        )
    if method in {"monte_carlo", "kernelshap", "adaptive_kernelshap"} and loo > threshold:
        return (
            "essential",
            f"Keep: essential under Leave-One-Out (LOO={loo:+.3f}, est phi={phi:+.3f}; "
            "increase max_replays for tighter Shapley confidence).",
        )
    if is_structural_bottleneck:
        if is_terminal_sink:
            return (
                "required_sink",
                f"Terminal sink node (phi={phi:+.3f}): only exits to END; keep or verify whether side effect is needed "
                f"(~{avg_tokens:.0f} tokens, {avg_latency_ms:.1f}ms).",
            )
        return (
            "structural_bottleneck",
            f"Keep for topology (structural bottleneck, phi={phi:+.3f}): safe to downgrade to a cheaper "
            f"model or deterministic script while spending ~{avg_tokens:.0f} tokens ({avg_latency_ms:.1f}ms).",
        )
    if abs(phi) > threshold and std_error > 1e-9 and (ci_low <= 0.0 <= ci_high):
        return (
            "uncertain",
            f"Uncertain attribution (phi={phi:+.3f}, 95% CI [{ci_low:+.3f}, {ci_high:+.3f}], LOO={loo:+.3f}): "
            "effect magnitude exceeds threshold but confidence interval spans zero (possible redundant OR-gate or small sample). "
            "Do NOT prune without more replays/queries.",
        )
    if query_count < min_pruning_queries:
        return (
            "prunable_on_sample",
            f"Low impact on n={query_count} sample (< min_pruning_queries={min_pruning_queries}, phi={phi:+.3f}, "
            f"~{avg_tokens:.0f} tokens). Re-run on a broader query set before deleting.",
        )
    return (
        "prunable",
        f"Candidate to prune: near-zero or statistically insignificant causal lift (phi={phi:+.3f}) while costing "
        f"~{avg_tokens:.0f} tokens ({avg_latency_ms:.1f}ms).",
    )


def _finalize_attributions(
    nodes: list[str],
    phi_qual: dict[str, float],
    phi_div: dict[str, float],
    std_err: dict[str, float],
    loo_deltas: dict[str, float],
    div_rates: dict[str, float],
    baseline_trace: list[TraceEvent],
    threshold: float,
    method: str,
    df: float,
    score_bounds: tuple[float, float] | None,
    fdr_q: float = 0.05,
    dom: DominatorAnalysis | None = None,
    baseline_score: float = 0.0,
    empty_score: float = 0.0,
    *,
    query_count: int = 1,
    min_pruning_queries: int = 10,
    static_edges: list[TopologyEdge] | None = None,
    protected_nodes: set[str] | None = None,
) -> tuple[list[NodeAttribution], list[str]]:
    node_stats: dict[str, dict[str, Any]] = {
        n: {
            "tokens": [], "cache_r": [], "cache_c": [], "reason": [],
            "cost": [], "latency": [], "reads": set(), "writes": set(), "examples": set(),
        }
        for n in nodes
    }
    for ev in baseline_trace:
        if ev.node_name in node_stats and not ev.masked:
            entry = node_stats[ev.node_name]
            entry["tokens"].append(ev.input_tokens + ev.output_tokens)
            entry["cache_r"].append(ev.cache_read_tokens)
            entry["cache_c"].append(ev.cache_creation_tokens)
            entry["reason"].append(ev.reasoning_tokens)
            entry["cost"].append(ev.cost_usd)
            entry["latency"].append(ev.duration_ms)
            entry["reads"].update(ev.keys_read)
            entry["writes"].update(ev.keys_written)
            entry["examples"].add(ev.example_index)

    # Outgoing non-END targets per node for required_sink vs structural_bottleneck
    non_end_out: dict[str, set[str]] = {n: set() for n in nodes}
    node_set = set(nodes)
    for e in static_edges or []:
        if e.source in node_set and e.target not in {"END", "__end__"} and e.target in node_set and e.target != e.source:
            non_end_out[e.source].add(e.target)

    coverage_warnings: list[str] = []
    if query_count < min_pruning_queries:
        coverage_warnings.append(
            f"LOW_QUERY_COVERAGE: profiled on n={query_count} queries (< min_pruning_queries={min_pruning_queries}). "
            "Valid for per-trace root-cause debugging, NOT safe for permanent node deletion without n>=10 diverse queries + held-out DoVerVerifier."
        )

    t_crit = _t_crit_95(df)
    has_noise = any(std_err.get(node, 0.0) > 1e-9 for node in nodes)
    raw_pvals: list[float] = []
    for node in nodes:
        pq = phi_qual.get(node, 0.0)
        se = std_err.get(node, 0.0)
        if se > 1e-9:
            raw_pvals.append(student_t_two_sided_p(pq / se, df))
        else:
            raw_pvals.append(0.0 if abs(pq) > threshold else 1.0)

    apply_fdr = len(nodes) >= 6 and has_noise
    if apply_fdr:
        fdr_qvals, fdr_rej_flags = benjamini_hochberg(raw_pvals, q=fdr_q)
    else:
        fdr_qvals = list(raw_pvals)
        fdr_rej_flags = [True] * len(nodes)

    attributions: list[NodeAttribution] = []
    for idx, node in enumerate(nodes):
        st = node_stats[node]
        exec_count = len(st["examples"])
        exec_rate = exec_count / max(1, query_count)
        if exec_count == 0:
            coverage_warnings.append(
                f"UNEXERCISED_BRANCH: node '{node}' ran on 0/{query_count} queries; do not prune without branch-covering inputs."
            )
        avg_tok = sum(st["tokens"]) / len(st["tokens"]) if st["tokens"] else 0.0
        avg_cr = sum(st["cache_r"]) / len(st["cache_r"]) if st["cache_r"] else 0.0
        avg_cc = sum(st["cache_c"]) / len(st["cache_c"]) if st["cache_c"] else 0.0
        avg_rs = sum(st["reason"]) / len(st["reason"]) if st["reason"] else 0.0
        avg_cost = sum(st["cost"]) / len(st["cost"]) if st["cost"] else 0.0
        avg_lat = sum(st["latency"]) / len(st["latency"]) if st["latency"] else 0.0
        pq = phi_qual.get(node, 0.0)
        pd = phi_div.get(node, 0.0)
        se = std_err.get(node, 0.0)
        ci_lo, ci_hi = _clip_ci(pq - t_crit * se, pq + t_crit * se, score_bounds)
        eff = (pq / (avg_tok / 1000.0)) if avg_tok > 0 else 0.0
        s_role = dom.structural_roles.get(node, "branch") if dom is not None else "branch"
        d_depth = dom.dominator_depths.get(node, 0) if dom is not None else 0
        is_bn = (node in dom.bottlenecks) if dom is not None else False
        is_sink = len(non_end_out.get(node, set())) == 0
        is_prot = bool(protected_nodes and node in protected_nodes)
        prot_reason = "listed in protected_nodes" if is_prot else None
        cls, rec = _classify_node(
            pq, loo_deltas.get(node, 0.0), avg_tok, avg_lat, threshold, method,
            ci_low=ci_lo, ci_high=ci_hi, std_error=se,
            fdr_rejected=(fdr_rej_flags[idx] if apply_fdr else None),
            is_structural_bottleneck=is_bn,
            execution_count=exec_count,
            query_count=query_count,
            min_pruning_queries=min_pruning_queries,
            is_terminal_sink=is_sink,
            is_protected=is_prot,
            protected_reason=prot_reason,
        )
        loo_val = loo_deltas.get(node, 0.0)
        # Flag when removing a mandatory structural bottleneck collapses straight to empty score
        conn_drop = bool(
            is_bn
            and (baseline_score - empty_score) > threshold
            and (baseline_score - loo_val) <= (empty_score + 1e-6)
        )
        if is_bn and cls not in {"required_sink", "unexercised"}:
            rec = f"[structural bottleneck] {rec}"
        if conn_drop:
            rec = f"{rec} [connectivity drop: removing choke point collapses output to empty baseline]"
        attributions.append(
            NodeAttribution(
                node_name=node,
                shapley_value=round(pq, 4),
                quality_shapley=round(pq, 4),
                divergence_shapley=round(pd, 4),
                divergence_rate=round(div_rates.get(node, 0.0), 4),
                std_error=round(se, 4),
                ci_low=round(ci_lo, 4),
                ci_high=round(ci_hi, 4),
                p_value=round(raw_pvals[idx], 5) if has_noise else None,
                fdr_q_value=round(fdr_qvals[idx], 5) if apply_fdr else None,
                leave_one_out_delta=round(loo_val, 4),
                avg_latency_ms=round(avg_lat, 2),
                avg_tokens=round(avg_tok, 1),
                avg_cache_read_tokens=round(avg_cr, 1),
                avg_cache_creation_tokens=round(avg_cc, 1),
                avg_reasoning_tokens=round(avg_rs, 1),
                avg_cost_usd=round(avg_cost, 6),
                efficiency_per_1k_tokens=round(eff, 4),
                classification=cls,  # type: ignore[arg-type]
                protected_reason=prot_reason,
                structural_role=s_role,
                dominator_depth=d_depth,
                is_structural_bottleneck=is_bn,
                connectivity_drop_flag=conn_drop,
                execution_count=exec_count,
                execution_rate=round(exec_rate, 4),
                keys_read=sorted(st["reads"]),
                keys_written=sorted(st["writes"]),
                recommendation=rec,
            )
        )
    attributions.sort(key=lambda a: a.shapley_value, reverse=True)
    return attributions, coverage_warnings


async def _run_exact_shapley(
    runner: CoalitionRunner,
    subset_nodes: list[str],
    background: frozenset[str],
    edge_pairs: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, float], dict[str, float], int, list[int]]:
    """Compute exact dual-channel Shapley in reverse-topological Gray-code (Hamming-1) order."""
    d = len(subset_nodes)
    if d == 0:
        return {}, {}, 0, []
    if d == 1:
        u = subset_nodes[0]
        v_empty, _ = await runner.aevaluate(background)
        v_u, _ = await runner.aevaluate(background | {u})
        div_empty = runner.coalition_stats[background].div_mean
        div_u = runner.coalition_stats[background | {u}].div_mean
        return {u: v_u - v_empty}, {u: div_u - div_empty}, 1, [0, 1]

    bit_order, gray_masks = reverse_topo_gray_code_masks(subset_nodes, edge_pairs)
    for m in gray_masks:
        await runner.aevaluate(background | mask_to_nodes(m, bit_order))

    fact = [math.factorial(k) for k in range(d + 1)]
    denom = float(fact[d])

    phi_q: dict[str, float] = {}
    phi_d: dict[str, float] = {}
    for u in subset_nodes:
        others = [x for x in subset_nodes if x != u]
        tq = 0.0
        td = 0.0
        for r in range(len(others) + 1):
            w = (fact[r] * fact[d - r - 1]) / denom
            w_sum = 0.0
            for s_tuple in itertools.combinations(others, r):
                s_full = background | frozenset(s_tuple)
                si_full = s_full | {u}
                if si_full not in runner.coalition_scores or s_full not in runner.coalition_scores:
                    continue
                w_sum += w
                tq += w * (runner.coalition_scores[si_full] - runner.coalition_scores[s_full])
                td += w * (
                    runner.coalition_stats[si_full].div_mean
                    - runner.coalition_stats[s_full].div_mean
                )
        phi_q[u] = tq
        phi_d[u] = td
    return phi_q, phi_d, fact[d], gray_masks


async def _run_block_exact(
    runner: CoalitionRunner,
    blocks: list[frozenset[str]],
    nodes: list[str],
    all_set: frozenset[str],
    edge_pairs: list[tuple[str, str]],
) -> tuple[dict[str, float], dict[str, float], int, list[int]]:
    """Solve each biconnected block exactly holding non-block nodes active, reusing CoalitionCache."""
    phi_q: dict[str, float] = {}
    phi_d: dict[str, float] = {}
    total_perms = 0
    all_masks_global: list[int] = []
    node_to_bit = {u: i for i, u in enumerate(nodes)}

    for block in blocks:
        b_nodes = sorted(block)
        bg = all_set - block
        bq, bd, b_perms, b_gray = await _run_exact_shapley(runner, b_nodes, bg, edge_pairs=edge_pairs)
        total_perms += b_perms
        bit_order, _ = reverse_topo_gray_code_masks(b_nodes, edge_pairs)
        for bm in b_gray:
            full_coal = bg | mask_to_nodes(bm, bit_order)
            all_masks_global.append(nodes_to_mask(full_coal, node_to_bit))
        # Assign articulation points once (identical across blocks on additive games; guard checks mismatches)
        for u in b_nodes:
            if u not in phi_q:
                phi_q[u] = bq[u]
                phi_d[u] = bd[u]
    return phi_q, phi_d, total_perms, all_masks_global


async def _run_paired_kernelshap(
    runner: CoalitionRunner,
    subset_nodes: list[str],
    background: frozenset[str],
    max_pairs: int,
    seed: int,
    phase1_evals: dict[frozenset[str], float] | None = None,
    edge_pairs: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], int, str, list[int]]:
    """Paired KernelSHAP via exact phi_0 substitution + Modified Gram-Schmidt QR (zero Big-M!)."""
    d = len(subset_nodes)
    if d <= 4:
        pq, pd, perms, g_masks = await _run_exact_shapley(runner, subset_nodes, background, edge_pairs=edge_pairs)
        return pq, pd, {u: 0.0 for u in subset_nodes}, perms, "exact", g_masks

    # Seed coalition_scores + bitmask CoalitionCache with Phase-1 evaluations (zero duplicate runs)
    if phase1_evals:
        for coal, score in phase1_evals.items():
            runner.coalition_scores.setdefault(coal, score)

    u_all = background | frozenset(subset_nodes)
    v_all, _ = await runner.aevaluate(u_all)
    v_empty, _ = await runner.aevaluate(background)
    div_all = runner.coalition_stats[u_all].div_mean
    div_empty = runner.coalition_stats[background].div_mean
    delta_q = v_all - v_empty
    delta_d = div_all - div_empty

    loo_q: dict[str, float] = {}
    loo_d: dict[str, float] = {}
    for u in subset_nodes:
        v_minus, _ = await runner.aevaluate(u_all - {u})
        loo_q[u] = v_all - v_minus
        loo_d[u] = div_all - runner.coalition_stats[u_all - {u}].div_mean

    # Exact folded stratum distribution over s = 1..floor(d/2) fixing even-d 2x middle bias
    half = d // 2
    sizes = list(range(1, half + 1))
    folded_masses: list[float] = []
    for s in sizes:
        m_s = (d - 1.0) / (s * (d - s))
        folded_masses.append(m_s if (d % 2 == 0 and s == half) else 2.0 * m_s)
    total_mass = math.fsum(folded_masses)
    probs = [m / total_mass for m in folded_masses]

    sub_to_bit = {u: i for i, u in enumerate(subset_nodes)}
    subset_set = frozenset(subset_nodes)
    full_sub_mask = (1 << d) - 1

    masks_list: list[int] = []
    vals_q: list[float] = []
    vals_d: list[float] = []
    weights_list: list[float] = []
    batch_est: list[list[float]] = []

    def _add_row(sub: frozenset[str], v_s: float, d_s: float, w: float) -> None:
        m_int = nodes_to_mask(sub, sub_to_bit)
        if m_int == 0 or m_int == full_sub_mask:
            return
        masks_list.append(m_int)
        vals_q.append(v_s)
        vals_d.append(d_s)
        weights_list.append(w)

    # 1. Include all Phase-1 N-1 masks (FULL ^ (1<<i)) & cached singletons as highest-weight rows
    w_border = (d - 1.0) / (1.0 * (d - 1.0)) if d > 1 else 1.0
    for u in subset_nodes:
        s_loo = subset_set - {u}
        _add_row(
            s_loo,
            runner.coalition_scores[u_all - {u}],
            runner.coalition_stats[u_all - {u}].div_mean,
            w_border,
        )
        single = frozenset({u})
        if (background | single) in runner.coalition_scores:
            _add_row(
                single,
                runner.coalition_scores[background | single],
                runner.coalition_stats[background | single].div_mean,
                w_border,
            )

    # 2. Reuse any interior Phase-1 / Trigger-B coalitions already in cache
    pair_weight = total_mass / max(1, max_pairs)
    used_pairs: set[frozenset[str]] = set()
    reused_count = 0
    for coal in list(runner.coalition_scores.keys()):
        if not background.issubset(coal):
            continue
        sub = coal - background
        if not sub.issubset(subset_set) or len(sub) in (0, 1, d - 1, d):
            continue
        comp = subset_set - sub
        canon_key = sub if len(sub) <= len(comp) else comp
        if canon_key in used_pairs:
            continue
        if (background | comp) in runner.coalition_scores:
            used_pairs.add(canon_key)
            v_s = runner.coalition_scores[background | sub]
            v_c = runner.coalition_scores[background | comp]
            d_s = runner.coalition_stats[background | sub].div_mean
            d_c = runner.coalition_stats[background | comp].div_mean
            _add_row(sub, v_s, d_s, pair_weight)
            _add_row(comp, v_c, d_c, pair_weight)
            g_sq = v_s - v_empty - math.fsum(loo_q[u] for u in sub)
            g_cq = v_c - v_empty - math.fsum(loo_q[u] for u in comp)
            batch_est.append([(0.5 if u in sub else -0.5) * (g_sq - g_cq) for u in subset_nodes])
            reused_count += 1

    # 3. Sample remaining unique antithetic pairs, then evaluate in prefix-weighted NN walk order
    rng = random.Random(seed)
    remaining_pairs = max(0, max_pairs - reused_count)
    sampled_pairs: list[tuple[frozenset[str], frozenset[str]]] = []
    pending_masks: list[int] = []
    topo_bit_order = list(reversed(topological_order_nodes(subset_nodes, edge_pairs or [])))
    if len(topo_bit_order) != d:
        topo_bit_order = list(subset_nodes)
    topo_to_bit = {u: i for i, u in enumerate(topo_bit_order)}

    for _ in range(remaining_pairs):
        chosen: frozenset[str] | None = None
        for _attempt in range(8):
            s = rng.choices(sizes, weights=probs, k=1)[0]
            cand = frozenset(rng.sample(subset_nodes, s))
            comp_cand = subset_set - cand
            canon_key = cand if len(cand) <= len(comp_cand) else comp_cand
            if canon_key not in used_pairs:
                chosen = cand
                used_pairs.add(canon_key)
                break
        if chosen is None:
            s = rng.choices(sizes, weights=probs, k=1)[0]
            chosen = frozenset(rng.sample(subset_nodes, s))
        comp = subset_set - chosen
        sampled_pairs.append((chosen, comp))
        pending_masks.append(nodes_to_mask(chosen, topo_to_bit))
        pending_masks.append(nodes_to_mask(comp, topo_to_bit))

    walk_order = order_masks_prefix_walk(pending_masks, d, start_mask=(1 << d) - 1)
    for m_int in walk_order:
        await runner.aevaluate(background | mask_to_nodes(m_int, topo_bit_order))

    for chosen, comp in sampled_pairs:
        v_s = runner.coalition_scores[background | chosen]
        v_c = runner.coalition_scores[background | comp]
        d_s = runner.coalition_stats[background | chosen].div_mean
        d_c = runner.coalition_stats[background | comp].div_mean
        _add_row(chosen, v_s, d_s, pair_weight)
        _add_row(comp, v_c, d_c, pair_weight)
        g_sq = v_s - v_empty - math.fsum(loo_q[u] for u in chosen)
        g_cq = v_c - v_empty - math.fsum(loo_q[u] for u in comp)
        batch_est.append([(0.5 if u in chosen else -0.5) * (g_sq - g_cq) for u in subset_nodes])

    # Exact substitution phi_0 = delta - sum_{j=1}^{d-1} phi_j solved by MGS QR (+ LM ridge fallback)
    from graphshap._math import solve_substituted_wls_with_se

    phi_q_list, approx_se_q, solver_status = solve_substituted_wls_with_se(
        masks_list, vals_q, weights_list, d, delta_q, v_empty=v_empty
    )
    phi_d_list, _ = solve_substituted_wls(
        masks_list, vals_d, weights_list, d, delta_d, v_empty=div_empty
    )

    phi_q = {subset_nodes[i]: phi_q_list[i] for i in range(d)}
    phi_d = {subset_nodes[i]: phi_d_list[i] for i in range(d)}

    se: dict[str, float] = {}
    for i, u in enumerate(subset_nodes):
        col = [row[i] for row in batch_est]
        _, _, col_se = _mean_var_se(col)
        reg_se = approx_se_q[i] if i < len(approx_se_q) else 0.0
        se[u] = math.hypot(col_se, reg_se)
    return phi_q, phi_d, se, (reused_count + remaining_pairs) * 2, solver_status, walk_order


def _compute_fault_locus(
    attributions: list[NodeAttribution],
    nodes: list[str],
    idg_edges: list[IDGEdge],
    threshold: float,
) -> tuple[list[str], list[str]]:
    """Compute both origin antichain (min_< F) and commitment antichain (max_< F) on harmful nodes."""
    harmful_sig = [
        a.node_name
        for a in attributions
        if a.shapley_value < -threshold and a.ci_high < 0.0
    ]
    if not harmful_sig:
        harmful_sig = [a.node_name for a in attributions if a.classification == "harmful"]
    if not harmful_sig:
        return [], []
    edge_pairs = [(e.source, e.target) for e in idg_edges]
    origins = minimal_antichain(harmful_sig, nodes, edge_pairs)
    commitments = maximal_antichain(harmful_sig, nodes, edge_pairs)
    return origins, commitments


@dataclass
class AttributionOutcome:
    attributions: list[NodeAttribution]
    method: str
    permutations_evaluated: int
    baseline_score: float
    empty_score: float
    escalation_triggered: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    global_efficiency_gap: float = 0.0
    sigma_null: float = 0.0
    origin_nodes: list[str] = field(default_factory=list)
    commitment_nodes: list[str] = field(default_factory=list)
    cycle_sccs: list[list[str]] = field(default_factory=list)
    solver_status: str = "exact"
    coalition_cache_hits: int = 0
    avg_hamming_step: float = 0.0
    avg_shared_prefix_nodes: float = 0.0
    block_count: int = 0
    articulation_points: list[str] = field(default_factory=list)
    block_escalated: bool = False
    coverage_warnings: list[str] = field(default_factory=list)
    reconciliation_gap: float = 0.0
    reconciliation_ratio: float = 0.0
    non_additive_warning: bool = False


async def acompute_attributions(
    runner: CoalitionRunner,
    baseline_trace: list[TraceEvent],
    *,
    mode: AttributionMode = "adaptive",
    max_replays: int = 32,
    threshold: float = 0.03,
    convergence_tol: float = 0.0,
    static_edges: list[TopologyEdge] | None = None,
    idg_edges: list[IDGEdge] | None = None,
    null_trials: int = 1,
    sequential_trials: bool = False,
    max_sequential_trials: int = 6,
    score_bounds: tuple[float, float] | None = (0.0, 1.0),
    fdr_q: float = 0.05,
    min_pruning_queries: int = 10,
    protected_nodes: set[str] | None = None,
    additivity_warn_threshold: float = 0.15,
    seed: int = 42,
) -> AttributionOutcome:
    """Unified attribution engine supporting exact, exact_short_circuit, adaptive, kernelshap, mc, and loo."""
    nodes = list(runner.profiled_nodes)
    n = len(nodes)
    all_set = frozenset(nodes)
    empty_set: frozenset[str] = frozenset()
    active_idg = idg_edges or []
    sccs = [c for c in compute_tarjan_sccs(nodes, static_edges or []) if len(c) > 1]
    node_set = set(nodes)
    static_pairs = sorted(
        {
            (e.source, e.target)
            for e in (static_edges or [])
            if e.source in node_set and e.target in node_set and e.source != e.target
        }
    )
    # Use control-flow static_edges for structural dominators/BCC so shared state keys in IDG don't collapse DAGs into cliques
    edge_pairs: list[tuple[str, str]] = static_pairs or sorted(
        {
            (e.source, e.target)
            for e in active_idg
            if e.source in node_set and e.target in node_set and e.source != e.target
        }
    )
    dom = compute_dominator_analysis(nodes, edge_pairs)
    blocks, art_points = compute_biconnected_components(nodes, edge_pairs)

    if n == 0:
        return AttributionOutcome([], "exact", 0, 0.0, 0.0)

    # Reuse baseline v(N) rollout as sample #1 of null probing; early-stop on 0 variance after 2 runs
    baseline_score, _ = await runner.aevaluate(all_set)
    base_stats = runner.coalition_stats[all_set]
    sigma_null = 0.0
    if null_trials >= 2:
        null_samples = list(base_stats.trial_means)
        while len(null_samples) < null_trials:
            probe_score, _ = await runner.aevaluate(all_set, n_trials=1, force_fresh=True)
            null_samples.append(probe_score)
            if len(null_samples) >= 2:
                _, var_null, _ = _mean_var_se(null_samples)
                if var_null <= 1e-12:
                    # Deterministic backend (e.g. temperature=0 local MLX) — stop null probing early!
                    break
        _, var_null, _ = _mean_var_se(null_samples)
        sigma_null = math.sqrt(var_null)
        runner.sigma_null = sigma_null
        # Keep baseline score synced with sample #1/stats mean (preserving deterministic replay cache)
        baseline_score = math.fsum(null_samples) / len(null_samples)
        base_stats = CoalitionStats(
            qual_mean=baseline_score,
            qual_se=math.sqrt(var_null / len(null_samples)),
            div_mean=base_stats.div_mean,
            div_se=base_stats.div_se,
            trial_means=null_samples,
        )
        runner.coalition_scores[all_set] = baseline_score
        runner.coalition_stats[all_set] = base_stats

    empty_score, _ = await runner.aevaluate(empty_set)
    empty_stats = runner.coalition_stats[empty_set]

    # Phase 1: Leave-One-Out for every node (always cached into phase1_evals for zero re-evaluation)
    loo_q: dict[str, float] = {}
    loo_d: dict[str, float] = {}
    loo_se: dict[str, float] = {}
    div_rates: dict[str, float] = {}
    phase1_evals: dict[frozenset[str], float] = {all_set: baseline_score, empty_set: empty_score}
    for u in nodes:
        coal_m = all_set - {u}
        v_m, _ = await runner.aevaluate(coal_m)
        st_m = runner.coalition_stats.get(coal_m)
        if st_m is None:
            # Excluded due to environment_failure across all rollouts for this coalition
            loo_q[u] = 0.0
            loo_d[u] = 0.0
            loo_se[u] = 0.0
            div_rates[u] = 0.0
            continue
        phase1_evals[coal_m] = v_m
        loo_q[u] = baseline_score - v_m
        loo_d[u] = base_stats.div_mean - st_m.div_mean
        div_rates[u] = st_m.div_mean
        loo_se[u] = math.sqrt(base_stats.qual_se ** 2 + st_m.qual_se ** 2)

    # Pooled within-coalition residual variance + Welch-Satterthwaite df lifts small-K power
    pooled_var, df_pool = _pooled_residual_variance_and_df(runner)
    base_var_now = _mean_var_se(base_stats.trial_means)[1]
    ws_dfs = [
        welch_satterthwaite_df(
            base_var_now,
            len(base_stats.trial_means),
            _mean_var_se(runner.coalition_stats[all_set - {u}].trial_means)[1],
            len(runner.coalition_stats[all_set - {u}].trial_means),
        )
        for u in nodes
        if (all_set - {u}) in runner.coalition_stats
    ]
    df_eff = max(df_pool, max(ws_dfs) if ws_dfs else 1.0)

    # Optional sequential allocation (K=3 -> max_sequential_trials) ONLY for borderline nodes straddling 0
    if sequential_trials and runner.trials >= 2 and max_sequential_trials > runner.trials:
        t_tmp = _t_crit_95(df_eff)
        borderline: list[str] = []
        for u in nodes:
            se_u = loo_se[u]
            if se_u > 1e-9 and (loo_q[u] - t_tmp * se_u <= 0.0 <= loo_q[u] + t_tmp * se_u):
                borderline.append(u)
        if borderline:
            extra_k = max_sequential_trials - runner.trials
            for u in borderline:
                coal_m = all_set - {u}
                old_trials = list(runner.coalition_stats[coal_m].trial_means)
                await runner.aevaluate(coal_m, n_trials=extra_k, force_fresh=True)
                new_trials = old_trials + list(runner.coalition_stats[coal_m].trial_means)
                qm, _, qse = _mean_var_se(new_trials)
                prev_st = runner.coalition_stats[coal_m]
                runner.coalition_scores[coal_m] = qm
                runner.coalition_stats[coal_m] = CoalitionStats(
                    qual_mean=qm,
                    qual_se=qse,
                    div_mean=prev_st.div_mean,
                    div_se=prev_st.div_se,
                    trial_means=new_trials,
                )
                phase1_evals[coal_m] = qm
                loo_q[u] = baseline_score - qm
                loo_se[u] = math.sqrt(base_stats.qual_se ** 2 + qse ** 2)
            pooled_var, df_eff = _pooled_residual_variance_and_df(runner)

    # Apply pooled variance floor to LOO SEs when multi-trial noise exists
    if pooled_var is not None and pooled_var > 0.0:
        for u in nodes:
            if (all_set - {u}) not in runner.coalition_stats:
                continue
            k_b = max(1, len(base_stats.trial_means))
            k_m = max(1, len(runner.coalition_stats[all_set - {u}].trial_means))
            pooled_se = math.sqrt(pooled_var * (1.0 / k_b + 1.0 / k_m))
            loo_se[u] = max(loo_se[u], pooled_se)

    escalation_triggered = False
    escalation_reasons: list[str] = []
    perms = 0
    solver_status = "exact"
    eval_masks: list[int] = []
    eval_bits = n
    block_escalated = False
    can_block_exact = (
        len(blocks) >= 2
        and max((len(b) for b in blocks), default=0) <= 5
        and ((mode == "block_exact") or (mode == "adaptive" and n >= 7))
    )

    if mode == "exact":
        method = "exact"
        phi_q, phi_d, perms, eval_masks = await _run_exact_shapley(
            runner, nodes, empty_set, edge_pairs=edge_pairs
        )
        std_err = {u: 0.0 for u in nodes}
        solver_status = "exact"

    elif can_block_exact:
        # Biconnected-component block decomposition with cross-block efficiency safety check
        b_pq, b_pd, perms, eval_masks = await _run_block_exact(
            runner, blocks, nodes, all_set, edge_pairs
        )
        r_eff_block = math.fsum(b_pq.values()) - (baseline_score - empty_score)
        t_crit = _t_crit_95(df_eff)
        delta_min = max(0.02, 2.0 * sigma_null)
        tau_block = max(t_crit * base_stats.qual_se, delta_min)
        if abs(r_eff_block) <= tau_block:
            method = "block_exact"
            phi_q, phi_d = b_pq, b_pd
            std_err = {u: 0.0 for u in nodes}
            solver_status = "block_exact"
        else:
            block_escalated = True
            escalation_triggered = True
            escalation_reasons.append(
                f"BlockGuard: cross-block |R_eff|={abs(r_eff_block):.4f} > {tau_block:.4f} -> global KernelSHAP"
            )
            method = "adaptive_kernelshap"
            max_pairs = max(2, (max_replays - n - 2) // 2)
            phi_q, phi_d, std_err, perms, solver_status, eval_masks = await _run_paired_kernelshap(
                runner, nodes, empty_set, max_pairs=max_pairs, seed=seed,
                phase1_evals=phase1_evals, edge_pairs=edge_pairs,
            )

    elif mode == "adaptive" and (1 << n) <= (2 + n):
        # Short-circuit upfront when 2^N is no larger than Phase-1 LOO itself
        method = "exact_short_circuit"
        phi_q, phi_d, perms, eval_masks = await _run_exact_shapley(
            runner, nodes, empty_set, edge_pairs=edge_pairs
        )
        std_err = {u: 0.0 for u in nodes}
        solver_status = "exact"

    elif mode == "loo":
        method = "loo"
        phi_q = dict(loo_q)
        phi_d = dict(loo_d)
        std_err = dict(loo_se)
        solver_status = "loo"

    elif mode == "kernelshap":
        method = "kernelshap"
        max_pairs = max(2, (max_replays - n - 2) // 2)
        phi_q, phi_d, std_err, perms, solver_status, eval_masks = await _run_paired_kernelshap(
            runner, nodes, empty_set, max_pairs=max_pairs, seed=seed,
            phase1_evals=phase1_evals, edge_pairs=edge_pairs,
        )

    elif mode == "monte_carlo":
        method = "monte_carlo"
        solver_status = "monte_carlo"
        rng = random.Random(seed)
        counts: dict[str, int] = {u: 0 for u in nodes}
        means_q: dict[str, float] = {u: 0.0 for u in nodes}
        means_d: dict[str, float] = {u: 0.0 for u in nodes}
        pair_deltas: dict[str, list[float]] = {u: [] for u in nodes}
        perms = 0

        # Always finish complete antithetic pairs (never split mid-pair!)
        while len(runner.coalition_scores) < max_replays or perms < 2:
            perm = list(nodes)
            rng.shuffle(perm)
            pair_accum: dict[str, float] = {u: 0.0 for u in nodes}
            for ordered in (perm, list(reversed(perm))):
                cur: frozenset[str] = empty_set
                prev_q = empty_score
                prev_d = empty_stats.div_mean
                for node in ordered:
                    nxt = cur | {node}
                    nxt_q, _ = await runner.aevaluate(nxt)
                    nxt_d = runner.coalition_stats[nxt].div_mean
                    mq = nxt_q - prev_q
                    md = nxt_d - prev_d
                    counts[node] += 1
                    means_q[node] += (mq - means_q[node]) / counts[node]
                    means_d[node] += (md - means_d[node]) / counts[node]
                    pair_accum[node] += 0.5 * mq
                    cur = nxt
                    prev_q = nxt_q
                    prev_d = nxt_d
                perms += 1
            for node in nodes:
                pair_deltas[node].append(pair_accum[node])
            if convergence_tol > 0 and len(pair_deltas[nodes[0]]) >= 3:
                max_se = max(_mean_var_se(pair_deltas[u])[2] for u in nodes)
                if max_se <= convergence_tol:
                    break
            if len(runner.coalition_scores) >= max_replays:
                break

        phi_q = means_q
        phi_d = means_d
        std_err = {u: _mean_var_se(pair_deltas[u])[2] for u in nodes}

    else:
        # Adaptive Two-Trigger Interaction-Residual LOO-to-Shapley Gate
        r_eff = math.fsum(loo_q.values()) - (baseline_score - empty_score)
        var_eff = (
            ((n - 1) ** 2) * (base_stats.qual_se ** 2)
            + math.fsum(runner.coalition_stats[all_set - {u}].qual_se ** 2 for u in nodes if (all_set - {u}) in runner.coalition_stats)
            + (empty_stats.qual_se ** 2)
        )
        t_crit = _t_crit_95(df_eff)
        delta_min = max(0.02, 2.0 * sigma_null)
        tau_eff = max(t_crit * math.sqrt(max(0.0, var_eff)), delta_min)
        if abs(r_eff) > tau_eff and (bool(sccs) or not (empty_stats.div_mean > 0.5 and base_stats.div_mean == 0.0)):
            escalation_triggered = True
            escalation_reasons.append(f"TriggerA: |R_eff|={abs(r_eff):.4f} > {tau_eff:.4f}")

        # Trigger B: maximal-antichain convergent-sibling full-group deletion probe D_S (Holm-Bonferroni)
        escalated_nodes: set[str] = set()
        probe_candidates: list[tuple[str, list[str], float, float, str]] = []
        for target in nodes:
            peers = transitive_reduction_parents(target, nodes, active_idg)
            if len(peers) < 2:
                continue
            # Full-group deletion probe: catches pure OR/AND interactions across all peers
            probe_subsets: list[tuple[str, list[str]]] = [("all_peers", list(peers))]
            # O(k) leave-one-peer-in probes: catches (k-1) redundant bad siblings hiding beside 1 good sibling!
            if 3 <= len(peers) <= 6:
                for keep in peers:
                    drop = [p for p in peers if p != keep]
                    probe_subsets.append((f"keep:{keep}", drop))

            for probe_label, drop_group in probe_subsets:
                coal_wg = all_set - frozenset(drop_group)
                v_without_group, _ = await runner.aevaluate(coal_wg)
                phase1_evals[coal_wg] = v_without_group
                st_wg = runner.coalition_stats[coal_wg]
                d_s = (
                    math.fsum(runner.coalition_scores[all_set - {p}] for p in drop_group)
                    - v_without_group
                    - (len(drop_group) - 1) * baseline_score
                )
                var_ds = (
                    ((len(drop_group) - 1) ** 2) * (base_stats.qual_se ** 2)
                    + math.fsum(runner.coalition_stats[all_set - {p}].qual_se ** 2 for p in drop_group)
                    + (st_wg.qual_se ** 2)
                )
                tau_ds = max(t_crit * math.sqrt(max(0.0, var_ds)), delta_min)
                probe_candidates.append((f"{target}[{probe_label}]", peers, d_s, tau_ds, target))

        m_tests = max(1, len(probe_candidates))
        probe_candidates.sort(key=lambda x: -abs(x[2]))
        for rank_idx, (label, peers, d_s, tau_ds, target_node) in enumerate(probe_candidates):
            holm_mult = 1.0 + 0.15 * max(0, m_tests - rank_idx - 1)
            if abs(d_s) > tau_ds * holm_mult:
                escalation_triggered = True
                escalation_reasons.append(
                    f"TriggerB: sibling group {peers}->{label} |D_S|={abs(d_s):.4f}"
                )
                escalated_nodes.update(peers)
                escalated_nodes.add(target_node)

        if not escalation_triggered:
            method = "loo"
            phi_q = dict(loo_q)
            phi_d = dict(loo_d)
            std_err = dict(loo_se)
        else:
            if any(r.startswith("TriggerA") for r in escalation_reasons) or len(escalated_nodes) == n:
                u_nodes = list(nodes)
            else:
                changed = True
                while changed:
                    changed = False
                    for t in list(escalated_nodes):
                        preds = transitive_reduction_parents(t, nodes, active_idg)
                        if len(preds) >= 2 and not all(p in escalated_nodes for p in preds):
                            escalated_nodes.update(preds)
                            changed = True
                u_nodes = sorted(escalated_nodes)

            bg = all_set - frozenset(u_nodes)
            max_pairs = max(2, (max_replays - len(u_nodes) - 2) // 2)
            est_adaptive_runs = len(runner.coalition_scores) + max_pairs * 2
            exact_u_size = 1 << len(u_nodes)
            # Short-circuit cleanly to exact if 2^|U| <= estimated adaptive cost, |U| <= 4 (KernelSHAP exact base), or <= max_replays
            eval_bits = len(u_nodes)
            if len(u_nodes) <= 4 or exact_u_size <= est_adaptive_runs or (len(u_nodes) == n and exact_u_size <= max_replays):
                method = "exact_short_circuit"
                u_pq, u_pd, perms, eval_masks = await _run_exact_shapley(
                    runner, u_nodes, bg, edge_pairs=edge_pairs
                )
                u_se = {u: 0.0 for u in u_nodes}
                solver_status = "exact"
            else:
                method = "adaptive_kernelshap"
                u_pq, u_pd, u_se, perms, solver_status, eval_masks = await _run_paired_kernelshap(
                    runner, u_nodes, bg, max_pairs=max_pairs, seed=seed,
                    phase1_evals=phase1_evals, edge_pairs=edge_pairs,
                )
            phi_q = dict(loo_q)
            phi_d = dict(loo_d)
            std_err = dict(loo_se)
            for u in u_nodes:
                phi_q[u] = u_pq[u]
                phi_d[u] = u_pd[u]
                std_err[u] = u_se[u]

            # Guard: never lock background nodes at LOO if subset exact/KernelSHAP leaves a global efficiency residual
            eff_res = math.fsum(phi_q.values()) - (baseline_score - empty_score)
            if len(u_nodes) < n and abs(eff_res) > max(1e-3, 2.0 * sigma_null):
                escalation_reasons.append(
                    f"SubsetEffGuard: |R_eff|={abs(eff_res):.4f} on {len(u_nodes)}/{n} nodes -> global KernelSHAP"
                )
                method = "adaptive_kernelshap"
                eval_bits = n
                max_pairs_global = max(2, (max_replays - n - 2) // 2)
                phi_q, phi_d, std_err, perms, solver_status, eval_masks = await _run_paired_kernelshap(
                    runner, nodes, empty_set, max_pairs=max_pairs_global, seed=seed,
                    phase1_evals=phase1_evals, edge_pairs=edge_pairs,
                )

    avg_hamming, avg_prefix = compute_mask_order_telemetry(eval_masks, eval_bits)
    full_run_delta = baseline_score - empty_score
    global_eff_gap = math.fsum(phi_q.values()) - full_run_delta
    reconciliation_gap = abs(global_eff_gap)
    reconciliation_ratio = reconciliation_gap / max(abs(full_run_delta), 1e-9)
    non_additive_warning = reconciliation_ratio > additivity_warn_threshold
    attributions, coverage_warnings = _finalize_attributions(
        nodes, phi_q, phi_d, std_err, loo_q, div_rates,
        baseline_trace, threshold, method, df_eff, score_bounds, fdr_q=fdr_q,
        dom=dom, baseline_score=baseline_score, empty_score=empty_score,
        query_count=len(runner.dataset),
        min_pruning_queries=min_pruning_queries,
        static_edges=static_edges,
        protected_nodes=protected_nodes,
    )
    if non_additive_warning:
        coverage_warnings.append(
            f"NON_ADDITIVE_INTERACTION: reconciliation_gap={reconciliation_gap:.4f} "
            f"(ratio={reconciliation_ratio:.2%} > {additivity_warn_threshold:.2%}). "
            "Strong node interactions are present; treat individual node rankings cautiously."
        )
    if runner.env_failure_count > 0:
        coverage_warnings.append(
            f"ENVIRONMENT_FAILURE_EXCLUDED: {runner.env_failure_count} coalition rollout(s) failed due to "
            "environment/infra errors and were excluded from Shapley regression."
        )
    origins, commitments = _compute_fault_locus(attributions, nodes, active_idg, threshold)

    return AttributionOutcome(
        attributions=attributions,
        method=method,
        permutations_evaluated=perms,
        baseline_score=baseline_score,
        empty_score=empty_score,
        escalation_triggered=escalation_triggered,
        escalation_reasons=escalation_reasons,
        global_efficiency_gap=round(global_eff_gap, 6),
        sigma_null=round(sigma_null, 6),
        origin_nodes=origins,
        commitment_nodes=commitments,
        cycle_sccs=sccs,
        solver_status=solver_status,
        coalition_cache_hits=runner.coalition_cache.hits if runner.coalition_cache is not None else 0,
        avg_hamming_step=avg_hamming,
        avg_shared_prefix_nodes=avg_prefix,
        block_count=len(blocks),
        articulation_points=sorted(art_points),
        block_escalated=block_escalated,
        coverage_warnings=coverage_warnings,
        reconciliation_gap=round(reconciliation_gap, 6),
        reconciliation_ratio=round(reconciliation_ratio, 6),
        non_additive_warning=non_additive_warning,
    )


def compute_attributions(
    runner: CoalitionRunner,
    baseline_trace: list[TraceEvent],
    **kwargs: Any,
) -> AttributionOutcome:
    """Thin sync wrapper around acompute_attributions()."""
    return asyncio.run(acompute_attributions(runner, baseline_trace, **kwargs))
