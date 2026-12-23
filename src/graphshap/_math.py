"""Pure Python 3.12 stdlib numerical linear algebra and hypercube mask utilities (zero LangGraph/numpy)."""

from __future__ import annotations

import math
from collections.abc import Sequence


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


def shared_leading_prefix_bits(a: int, b: int, n_bits: int) -> int:
    """Count matching leading bits from MSB (earliest topological node) down to first flip."""
    count = 0
    for bit in range(n_bits - 1, -1, -1):
        if ((a >> bit) & 1) == ((b >> bit) & 1):
            count += 1
        else:
            break
    return count


def gray_code_sequence(n_bits: int) -> list[int]:
    """Canonical binary-reflected Gray-code masks where adjacent items differ by exactly 1 bit."""
    if n_bits <= 0:
        return [0]
    return [k ^ (k >> 1) for k in range(1 << n_bits)]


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


def cholesky_solve(a_mat: list[list[float]], rhs: list[float]) -> list[float] | None:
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

    y = [0.0] * n
    for i in range(n):
        s = math.fsum(low[i][k] * y[k] for k in range(i))
        y[i] = (rhs[i] - s) / low[i][i]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = math.fsum(low[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (y[i] - s) / low[i][i]
    return x


def mgs_qr_solve(
    a_mat: list[list[float]],
    b_vec: list[float],
    *,
    singularity_tol: float = 1e-10,
) -> tuple[list[float] | None, str]:
    """Solve overdetermined least squares min ||A x - b||_2 via Modified Gram-Schmidt QR."""
    m = len(a_mat)
    if m == 0:
        return None, "underdetermined:rows=0"
    p = len(a_mat[0])
    if p == 0:
        return [], "mgs_qr"
    if m < p:
        return None, f"underdetermined:rows={m}<cols={p}"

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

    y = [math.fsum(q_cols[j][row] * b_vec[row] for row in range(m)) for j in range(p)]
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
    """Eliminate Big-M by exact substitution phi_0 = delta - sum_{j=1}^{N-1} phi_j + MGS QR."""
    if n_players <= 0:
        return [], "mgs_qr"
    if n_players == 1:
        return [float(delta)], "mgs_qr"

    p = n_players - 1
    weighted_x: list[list[float]] = []
    weighted_y: list[float] = []
    full_mask = (1 << n_players) - 1

    for mask, val, w in zip(masks, values, weights):
        if mask == 0 or mask == full_mask or w <= 0.0:
            continue
        sw = math.sqrt(w)
        z0 = float(mask & 1)
        row = [sw * (float((mask >> j) & 1) - z0) for j in range(1, n_players)]
        rhs = sw * ((val - v_empty) - z0 * delta)
        weighted_x.append(row)
        weighted_y.append(rhs)

    sol_rest, status = mgs_qr_solve(weighted_x, weighted_y)
    if sol_rest is not None:
        phi0 = delta - math.fsum(sol_rest)
        return [phi0, *sol_rest], status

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
        sol_lm = cholesky_solve(reg, rhs_vec)
        if sol_lm is not None:
            phi0 = delta - math.fsum(sol_lm)
            return [phi0, *sol_lm], f"ridge_lm:{lam:.2e}"
        mult *= 10.0

    eq = delta / n_players
    return [eq] * n_players, "ridge_lm:fallback_equal"
