"""Batched IRLS for Poisson (log link) and binomial (logit link) GLMs.

Ports the algorithm behind R's `stats::glm.fit`: iteratively reweighted
least squares on the working response, with deviance-based convergence
(`epsilon = 1e-8`, `maxit = 25`, matching R's defaults). Because both models
have concave, canonical-link log-likelihoods, IRLS converges to the unique
MLE regardless of implementation details -- exact line-for-line replication
of R's algorithm is not required for the fitted coefficients to match R's
`glm.fit` output to numerical precision.

Vectorized across a batch of response columns (k genes/targets) sharing one
design matrix X, since that's the actual batching opportunity in sceptre's
"complement" control-group mode (see pipeline/discovery.py): the p x p
weighted normal-equations system differs per column (because the IRLS
weights depend on that column's own fitted mu), but can be solved for all
k columns at once via a batched `numpy.linalg.solve`.

The per-iteration matmuls here are "thin" (p is a handful of covariates, so
every matmul has a tiny inner/output dimension even though n is large) and
called many times in a tight loop. Profiling showed multi-threaded OpenBLAS
is a net *loss* for this shape/call-pattern in this environment -- thread
coordination overhead per call dominates the actual (small) amount of work
each call does (measured: a 150-column batch over 100k cells went from
68.7s to 17.7s just by forcing BLAS to one thread). `threadpoolctl` scopes
that restriction to this module's own matmuls rather than clobbering BLAS
threading process-wide (which would also affect any other numpy/scipy work
happening in the same process outside pysceptre).

A second route, `fit_*_glm_structured`, fits one response on a
`glm.design.StructuredDesign`, forming the normal equations from the
design's 0/1 indicator columns by per-level sums instead of from
`x_outer_flat`. See docs/design.md, "Indicator columns in the IRLS".
"""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from threadpoolctl import ThreadpoolController

from .design import StructuredDesign

_LOG1M_BLOCK = 2048
_POISSON_BLOCK = 2048
# log(j) for small integer counts; entry 0 is never read.
_LOG_TABLE = np.log(np.maximum(np.arange(1024.0), 1.0))

try:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _indicator_sums_compiled(codes, levels, offsets, wXd, w, wz, pair_g, pair_h, pair_off):
        """The per-level sums of `_indicator_sums_numpy`, in one pass over the cells.

        Each sum adds the cells in index order, as `np.bincount` does, so the
        two routes agree bit for bit; the reference level's sums are skipped.
        """
        n_groups, n = codes.shape
        d = wXd.shape[1]
        total = offsets[n_groups]
        diag = np.zeros(total)
        bsum = np.zeros(total)
        S = np.zeros((d, total))
        cross = np.zeros(pair_off[pair_g.shape[0]])
        for i in range(n):
            wi = w[i]
            for g in range(n_groups):
                c = codes[g, i]
                if c < levels[g]:
                    o = offsets[g] + c
                    diag[o] += wi
                    bsum[o] += wz[i]
                    for k in range(d):
                        S[k, o] += wXd[i, k]
            for q in range(pair_g.shape[0]):
                g = pair_g[q]
                h = pair_h[q]
                ch = codes[h, i]
                cg = codes[g, i]
                if cg < levels[g] and ch < levels[h]:
                    cross[pair_off[q] + cg * levels[h] + ch] += wi
        return diag, bsum, S, cross

    @njit(cache=True, nogil=True)
    def _binomial_working_compiled(y, eta, mu, w, wz):
        """The binomial IRLS weights `w` and `w * z` for the current `mu`, in one pass:
        the numpy route's values with its divisions cancelled, `w = d` and
        `w * z = d * eta + (y - mu)` for `d = mu * (1 - mu)`, so equal up to rounding."""
        k, n = y.shape
        for r in range(k):
            for i in range(n):
                m = mu[r, i]
                d = m * (1.0 - m)
                w[r, i] = d
                wz[r, i] = d * eta[r, i] + (y[r, i] - m)

    @njit(cache=True, nogil=True)
    def _binomial_working_neg(yv, nz, nnz, neta, mu, w, wz):
        """`_binomial_working_compiled` from `neta = -eta`, with `y` given at each row's
        nonzero positions only: `yv[r, j]` at `nz[r, j]` for `j < nnz[r]`."""
        k, n = mu.shape
        for r in range(k):
            for i in range(n):
                m = mu[r, i]
                d = m * (1.0 - m)
                w[r, i] = d
                wz[r, i] = -m - d * neta[r, i]
            for j in range(nnz[r]):
                i = nz[r, j]
                m = mu[r, i]
                wz[r, i] = (yv[r, j] - m) - (m * (1.0 - m)) * neta[r, i]

    @njit(cache=True, nogil=True)
    def _row_dot_at(yv, nz, nnz, v):
        """Per row, `sum(y * v)` from `y` given at its nonzero positions (as
        `_binomial_working_neg` takes it), added in position order."""
        k = v.shape[0]
        out = np.zeros(k)
        for r in range(k):
            s = 0.0
            for j in range(nnz[r]):
                s += yv[r, j] * v[r, nz[r, j]]
            out[r] = s
        return out

    @njit(cache=True, nogil=True)
    def _binary_row_counts(y, nz, yv):
        """Each row's count of ones and whether every entry is 0 or 1, in one pass, and
        each row's nonzero positions and values written to `nz` and `yv` (k, cap) with
        their count, -1 for a row with more than cap."""
        k, n = y.shape
        cap = nz.shape[1]
        counts = np.empty(k, dtype=np.int64)
        nnz = np.empty(k, dtype=np.int64)
        bad = 0
        for r in range(k):
            c = 0
            z = 0
            for i in range(n):
                v = y[r, i]
                c += v == 1.0
                bad |= (v != 0.0) & (v != 1.0)
                if v != 0.0:
                    if z < cap:
                        nz[r, z] = i
                        yv[r, z] = v
                    z += 1
            counts[r] = c
            nnz[r] = z if z <= cap else -1
        return counts, bad == 0, nnz

    @njit(inline="always")
    def _log1m_series(m):
        """`m + m^2/2 + ... + m^8/8`, the series of `-log(1 - m)` cut after 8 terms."""
        m2 = m * m
        m4 = m2 * m2
        a = (1.0 + 0.5 * m) + m2 * (1.0 / 3.0 + 0.25 * m)
        b = (0.2 + (1.0 / 6.0) * m) + m2 * (1.0 / 7.0 + 0.125 * m)
        return m * (a + m4 * b)

    @njit(inline="always")
    def _mu_from_exp(s):
        """`np.clip(1.0 / (1.0 + s), _MU_FLOOR, 1 - _MU_FLOOR)` for one value, NaN kept."""
        m = 1.0 / (1.0 + s)
        return _MU_FLOOR if m < _MU_FLOOR else ((1 - _MU_FLOOR) if m > (1 - _MU_FLOOR) else m)

    @njit(cache=True, nogil=True, error_model="numpy")
    def _mu_log1m_compiled(s, mu, out):
        """`mu = _mu_from_exp(s)` per cell, and per row `out[r, 0]` = the sum of
        `_log1m_series` over the row's `mu`, in blocks of `_LOG1M_BLOCK`, and
        `out[r, 1]` = its largest value."""
        k, n = s.shape
        for r in range(k):
            total = 0.0
            top = 0.0
            for b0 in range(0, n, _LOG1M_BLOCK):
                b1 = min(b0 + _LOG1M_BLOCK, n)
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                s3 = 0.0
                x0 = 0.0
                x1 = 0.0
                i = b0
                while i + 3 < b1:
                    a0 = _mu_from_exp(s[r, i])
                    a1 = _mu_from_exp(s[r, i + 1])
                    a2 = _mu_from_exp(s[r, i + 2])
                    a3 = _mu_from_exp(s[r, i + 3])
                    mu[r, i] = a0
                    mu[r, i + 1] = a1
                    mu[r, i + 2] = a2
                    mu[r, i + 3] = a3
                    s0 += _log1m_series(a0)
                    s1 += _log1m_series(a1)
                    s2 += _log1m_series(a2)
                    s3 += _log1m_series(a3)
                    x0 = max(x0, max(a0, a1))
                    x1 = max(x1, max(a2, a3))
                    i += 4
                while i < b1:
                    a0 = _mu_from_exp(s[r, i])
                    mu[r, i] = a0
                    s0 += _log1m_series(a0)
                    x0 = max(x0, a0)
                    i += 1
                total += (s0 + s1) + (s2 + s3)
                top = max(top, max(x0, x1))
            out[r, 0] = total
            out[r, 1] = top

    @njit(cache=True, nogil=True, error_model="numpy")
    def _poisson_y_sums(y, log_table, out):
        """Per row of `y`, `out[r]` = (sum of `y log y` over `y > 0`, its absolute sum,
        sum of `y`, 1.0 if every `y` is finite and >= 0 else 0.0, smallest positive
        `y`, largest `y`), each sum in blocks of `_POISSON_BLOCK`. `log y` comes from
        `log_table` for integers below its length."""
        k, n = y.shape
        m = log_table.shape[0]
        for r in range(k):
            c = 0.0
            ca = 0.0
            s = 0.0
            ok = 1.0
            lo = np.inf
            hi = 0.0
            for b0 in range(0, n, _POISSON_BLOCK):
                b1 = min(b0 + _POISSON_BLOCK, n)
                bc = 0.0
                bca = 0.0
                bs = 0.0
                for i in range(b0, b1):
                    v = y[r, i]
                    if not (v >= 0.0 and v < np.inf):
                        ok = 0.0
                    elif v > 0.0:
                        lv = 0.0
                        if v < m and v == int(v):
                            lv = log_table[int(v)]
                        else:
                            lv = np.log(v)
                        t = v * lv
                        bc += t
                        bca += abs(t)
                        bs += v
                        lo = min(lo, v)
                        hi = max(hi, v)
                c += bc
                ca += bca
                s += bs
            out[r, 0] = c
            out[r, 1] = ca
            out[r, 2] = s
            out[r, 3] = ok
            out[r, 4] = lo
            out[r, 5] = hi

    @njit(cache=True, nogil=True, error_model="numpy")
    def _poisson_eta_sums(y, eta, mu, out):
        """Per row, `out[r]` = (sum of `y * eta`, sum of `mu`, smallest and largest
        `eta` where `y > 0`), each sum in blocks of `_POISSON_BLOCK`."""
        k, n = y.shape
        for r in range(k):
            p = 0.0
            s = 0.0
            lo = np.inf
            hi = -np.inf
            for b0 in range(0, n, _POISSON_BLOCK):
                b1 = min(b0 + _POISSON_BLOCK, n)
                p0 = 0.0
                p1 = 0.0
                p2 = 0.0
                p3 = 0.0
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                s3 = 0.0
                i = b0
                while i + 3 < b1:
                    y0 = y[r, i]
                    y1 = y[r, i + 1]
                    y2 = y[r, i + 2]
                    y3 = y[r, i + 3]
                    e0 = eta[r, i]
                    e1 = eta[r, i + 1]
                    e2 = eta[r, i + 2]
                    e3 = eta[r, i + 3]
                    p0 += y0 * e0
                    p1 += y1 * e1
                    p2 += y2 * e2
                    p3 += y3 * e3
                    s0 += mu[r, i]
                    s1 += mu[r, i + 1]
                    s2 += mu[r, i + 2]
                    s3 += mu[r, i + 3]
                    lo = min(lo, min(e0 if y0 > 0.0 else np.inf, e1 if y1 > 0.0 else np.inf))
                    lo = min(lo, min(e2 if y2 > 0.0 else np.inf, e3 if y3 > 0.0 else np.inf))
                    hi = max(hi, max(e0 if y0 > 0.0 else -np.inf, e1 if y1 > 0.0 else -np.inf))
                    hi = max(hi, max(e2 if y2 > 0.0 else -np.inf, e3 if y3 > 0.0 else -np.inf))
                    i += 4
                while i < b1:
                    y0 = y[r, i]
                    e0 = eta[r, i]
                    p0 += y0 * e0
                    s0 += mu[r, i]
                    if y0 > 0.0:
                        lo = min(lo, e0)
                        hi = max(hi, e0)
                    i += 1
                p += (p0 + p1) + (p2 + p3)
                s += (s0 + s1) + (s2 + s3)
            out[r, 0] = p
            out[r, 1] = s
            out[r, 2] = lo
            out[r, 3] = hi

    @njit(cache=True, nogil=True)
    def _wls_sums(X, w, wz, out):
        """One response's normal equations straight from `X`: `out` holds the upper
        triangle of X^T diag(w) X row by row, then X^T wz, each summed four cells at a
        time in blocks of `_POISSON_BLOCK`. See docs/design.md, "Gene fits sum from X"."""
        n, p = X.shape
        m = p * (p + 1) // 2
        acc = np.empty(m + p)
        out[:] = 0.0
        for b0 in range(0, n, _POISSON_BLOCK):
            b1 = min(b0 + _POISSON_BLOCK, n)
            acc[:] = 0.0
            i = b0
            while i + 3 < b1:
                w0 = w[i]
                w1 = w[i + 1]
                w2 = w[i + 2]
                w3 = w[i + 3]
                k = 0
                for j in range(p):
                    x0 = X[i, j]
                    x1 = X[i + 1, j]
                    x2 = X[i + 2, j]
                    x3 = X[i + 3, j]
                    a0 = w0 * x0
                    a1 = w1 * x1
                    a2 = w2 * x2
                    a3 = w3 * x3
                    for col in range(j, p):
                        acc[k] += (a0 * X[i, col] + a1 * X[i + 1, col]) + (
                            a2 * X[i + 2, col] + a3 * X[i + 3, col]
                        )
                        k += 1
                    acc[m + j] += (wz[i] * x0 + wz[i + 1] * x1) + (wz[i + 2] * x2 + wz[i + 3] * x3)
                i += 4
            while i < b1:
                k = 0
                for j in range(p):
                    xj = X[i, j]
                    a0 = w[i] * xj
                    for col in range(j, p):
                        acc[k] += a0 * X[i, col]
                        k += 1
                    acc[m + j] += wz[i] * xj
                i += 1
            for k in range(m + p):
                out[k] += acc[k]

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    _HAVE_NUMBA = False

_EPS = 1e-8
_MAXIT = 25
_MU_FLOOR = 1e-10

_FIT_STATE = threading.local()


@contextlib.contextmanager
def fitted_values_only():
    """Within this block, binomial fits on this thread may return NaN deviance
    for rows whose convergence the deviance bounds decided; fitted values,
    coefficients, iterations and convergence are unchanged."""
    previous = getattr(_FIT_STATE, "values_only", False)
    _FIT_STATE.values_only = True
    try:
        yield
    finally:
        _FIT_STATE.values_only = previous


@dataclass
class GlmFitBatchResult:
    coefs: np.ndarray  # (k, p)
    fitted_values: np.ndarray  # (k, n)
    deviance: np.ndarray  # (k,)
    n_iter: np.ndarray  # (k,)
    converged: np.ndarray  # (k,) bool


def _as_2d(Y: np.ndarray) -> tuple[np.ndarray, bool]:
    """Promote a single response vector to a batch of one.

    Shapes here are batch-axis-first -- `(k, n)`, k responses of n
    observations -- matching numpy's own batched-linalg convention
    (`np.linalg.solve` takes `(k, p, p)`), keeping each response contiguous,
    and letting the normal equations be assembled with no transposes at all.
    """
    if Y.ndim == 1:
        return Y[None, :], True
    return Y, False


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    # 2 * sum(y*log(y/mu) - (y - mu)), with the convention y*log(y/mu) = 0 at y = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * np.sum(term - (y - mu), axis=-1)


def _binomial_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(y > 0, y * np.log(y / mu), 0.0)
        t2 = np.where(y < 1, (1 - y) * np.log((1 - y) / (1 - mu)), 0.0)
    return 2.0 * np.sum(t1 + t2, axis=-1)


def _binomial_saturated(y: np.ndarray) -> np.ndarray:
    """The `y`-only half of the binomial deviance, which the IRLS loop never
    changes.

    `2 * sum(y log y + (1-y) log(1-y))`. Exactly zero for 0/1 responses, which
    is every binomial fit in this package -- gRNA target indicators -- but
    computed rather than assumed so the deviance stays correct for
    proportions.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y), 0.0) + np.where(y < 1, (1 - y) * np.log1p(-y), 0.0)
    return 2.0 * np.sum(t, axis=-1)


def _binomial_deviance_from_eta(
    y: np.ndarray, mu: np.ndarray, eta: np.ndarray, saturated: np.ndarray
) -> np.ndarray:
    """The same deviance, rearranged around quantities the loop already holds.

    `y log(y/mu) + (1-y) log((1-y)/(1-mu))` expands to a saturated term in
    `y` alone plus `-(log(1-mu) + y * logit(mu))`, and `logit(mu)` is `eta`,
    which IRLS carries as loop state. So one `log1p` and a dot product
    replace two logs, two divisions and two `np.where`s over a `(k, n)`
    array, every iteration.

    Measured 45.3 ms -> 26.0 ms at day0's shape, 1.74x, on a term that was
    107.6 s of a 673.5 s serial CRT profile -- the largest single piece of
    the target fit.

    **`eta` is the unclipped logit while `mu` is clipped at `_MU_FLOOR`**, so
    the two disagree for any entry that clipped. That is 1 in 7.9M at day0's
    scale, and where it happens this form uses the unclipped value, which is
    the better-conditioned one. Agreement with the direct form was 1.66e-16
    relative.
    """
    return saturated - 2.0 * (np.sum(np.log1p(-mu), axis=-1) + np.sum(y * eta, axis=-1))


_LOG1M_SERIES_MAX = 1.0 / 16


def _log1m_sum_bounds(buf: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row of `mu` (k, n), bounds `(lo, hi)` on `np.sum(np.log1p(-mu), axis=-1)` as
    numpy computes it, from `buf` (k, 2), `_mu_log1m_compiled`'s `out` for that `mu`;
    NaN for a row it cannot bound.

    The bounds cover the series' truncation, the rounding of numpy's sum in any
    order and of the compiled sum, and `log1p` within 8 ulp. See
    docs/design.md, "Convergence from deviance bounds".
    """
    total, top = buf[:, 0], buf[:, 1]
    rel = 2.0 * (n + 64 + _LOG1M_BLOCK + n // _LOG1M_BLOCK) * 2.0**-53
    with np.errstate(invalid="ignore", divide="ignore"):
        err = (rel + top**8 / (9.0 * (1.0 - top))) * total
        ok = top <= _LOG1M_SERIES_MAX
        return np.where(ok, -(total + err), np.nan), np.where(ok, -(total - err), np.nan)


def _poisson_deviance_bounds(
    y: np.ndarray,
    eta: np.ndarray,
    mu: np.ndarray,
    ysums: np.ndarray,
    eta_lo: float,
    buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per row, bounds `(lo, hi)` on `_poisson_deviance(y, mu)` as numpy computes it,
    for `mu = clip(exp(eta), mu_floor)`, without a log per cell; NaN for a row it
    cannot bound. `ysums` is `_poisson_y_sums(y)`, `eta_lo` the smallest `eta` a
    cell with `y > 0` may take, `buf` (k, 4) scratch. See docs/design.md,
    "Convergence from deviance bounds".
    """
    _poisson_eta_sums(y, eta, mu, buf)
    p, m, emin, emax = buf[:, 0], buf[:, 1], buf[:, 2], buf[:, 3]
    c, cabs, ysum, ok, ymin, ymax = (ysums[:, j] for j in range(6))
    n = y.shape[1]
    u = 2.0**-53
    with np.errstate(all="ignore"):
        half = c - p - ysum + m
        mag = cabs + ysum * np.maximum(np.abs(emin), np.abs(emax)) + ysum + m
        err_sums = ((_POISSON_BLOCK + n // _POISSON_BLOCK + 41) * u) * mag
        err_cells = u * (20.0 * mag + 2.0 * (np.abs(half) + err_sums))
        err = (
            1.01 * (err_sums + err_cells + (1.01 * n * u) * (np.abs(half) + err_sums + err_cells))
            + 2.0 * u * np.abs(half)
            + n * 1e-300
        )
        good = (
            (ok > 0)
            & (ymax < 1e300)
            & (emin > eta_lo)
            & (emax < 700.0)
            & (np.log(ymax) - emin < 700.0)
            & (np.log(ymin) - emax > -700.0)
        )
        return (
            np.where(good, 2.0 * (half - err), np.nan),
            np.where(good, 2.0 * (half + err), np.nan),
        )


def _decided(
    lo: np.ndarray, hi: np.ndarray, old_lo: np.ndarray, old_hi: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """`(yes, no)`: rows where `abs(new - old) / (abs(new) + 0.1) < eps` is True, or
    False, for every `new` in `[lo, hi]` and `old` in `[old_lo, old_hi]`, the
    expression evaluated as `_fit_batch` evaluates it. Neither where a bound is NaN."""
    with np.errstate(invalid="ignore"):
        a = lo - old_hi
        b = hi - old_lo
        diff_lo = np.where(a >= 0, a, np.where(b <= 0, -b, 0.0))
        diff_hi = np.maximum(np.abs(a), np.abs(b))
        abs_lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        abs_hi = np.maximum(np.abs(lo), np.abs(hi))
        valid = ~(np.isnan(a) | np.isnan(b) | np.isnan(lo) | np.isnan(hi))
        yes = valid & (diff_hi / (abs_lo + 0.1) < eps)
        no = valid & (diff_lo / (abs_hi + 0.1) >= eps)
    return yes, no


def _batched_wls_solve(
    X: np.ndarray, X_outer_flat: np.ndarray, w: np.ndarray, wz: np.ndarray
) -> np.ndarray:
    """Solve, for each of k columns, (X^T diag(w_k) X) beta_k = X^T diag(w_k) z_k.

    X: (n, p) shared design matrix. X_outer_flat: (n, p*p), the precomputed
    (and iteration-independent) per-row outer product X[n,:] outer X[n,:],
    flattened -- passed in rather than recomputed every IRLS iteration.
    w, wz: (k, n) per-response IRLS weights, and weights times working response.
    Returns beta: (k, p).

    Deliberately expressed as two plain matmuls (BLAS-backed) rather than a
    per-iteration `einsum` building a (k, p, n) intermediate: for realistic
    problem sizes (k in the hundreds to thousands of genes/targets, n in the
    hundreds of thousands of cells, p a handful of covariates), materializing
    a (k, p, n) tensor every one of up to 25 IRLS iterations dominated
    runtime by orders of magnitude (profiled: ~36s for a 292-gene x
    100k-cell batch) -- p is small, so there's no need to ever allocate
    anything of size k*p*n.
    """
    p = X.shape[1]
    if X_outer_flat.shape[1] == p * p:
        # Batch-axis-first means both products come out already batched, and the
        # reshape below is a view rather than a copy -- with (n, k) inputs the
        # same computation needs a transpose on each of A and b.
        A = (w @ X_outer_flat).reshape(-1, p, p)  # (k, n) @ (n, p*p) -> (k, p, p)
    else:  # `x_outer_triu`: the upper triangle, mirrored
        i, j = np.triu_indices(p)
        T = w @ X_outer_flat
        A = np.empty((T.shape[0], p, p))
        A[:, i, j] = T
        A[:, j, i] = T
    b = wz @ X  # (k, n) @ (n, p) -> (k, p)
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]  # (k, p)


def _direct_wls_solve(X: np.ndarray, w: np.ndarray, wz: np.ndarray) -> np.ndarray:
    """`_batched_wls_solve` for one response (`w`, `wz` of shape (1, n)), with the
    normal equations summed from `X` by `_wls_sums` instead of read from `x_outer_flat`."""
    p = X.shape[1]
    m = p * (p + 1) // 2
    sums = np.empty(m + p)
    _wls_sums(X, w[0], wz[0], sums)
    A = np.empty((p, p))
    rows, cols = np.triu_indices(p)
    A[rows, cols] = sums[:m]
    A[cols, rows] = sums[:m]
    return np.linalg.solve(A[None], sums[None, m:, None])[:, :, 0]


def x_outer_flat(X: np.ndarray) -> np.ndarray:
    """`(n, p*p)` of per-row outer products of `X`, the one input to the IRLS
    that depends on nothing but the design matrix.

    Hoisted to a function so a caller can build it **once per run** and hand
    the same array to every fit. It was already hoisted out of the IRLS
    iteration -- the loop never changes it -- but not out of the call, so a
    day0 CRT run rebuilt it about 454 times: 237 gene fits at one gene each,
    plus 217 target chunks. At 567,690 cells and 11 covariates that is a
    550 MB array and a 550 MB temporary every time, for a matrix that is
    identical on every call.

    Sharing it is also what makes splitting a fit across workers affordable:
    sub-batches read one array instead of each constructing its own.
    """
    n, p = X.shape
    return (X[:, :, None] * X[:, None, :]).reshape(n, p * p)


def x_outer_triu(X: np.ndarray) -> np.ndarray:
    """`(n, p*(p+1)/2)`: the upper triangle of each row's outer product, in
    `np.triu_indices` order. Any fit takes it in place of `x_outer_flat(X)` and
    reads about half the bytes per iteration; a one-response (k = 1) fit then
    rounds differently, so the gene fits keep `x_outer_flat`."""
    i, j = np.triu_indices(X.shape[1])
    return X[:, i] * X[:, j]


_WARM_STRIDE = 10
_WARM_STEPS = 2  # docs/design.md, "Target fits start from a subsample fit"


def _sigmoid(eta):
    return np.clip(1.0 / (1.0 + np.exp(-eta)), _MU_FLOOR, 1 - _MU_FLOOR)


def _binomial_warm_start(rows, n, Ts, nz, nnz, rate, stride, steps, beta0=None):
    """(k, p) coefficients after `steps` Newton steps of each row's logistic fit on a
    subsample: every `stride`-th cell weighted `stride`, plus the row's ones
    `nz[r, :nnz[r]]` weighted 1 (a stride cell among them counted once), started from
    `beta0` or, when None, from the marginal `rate`. No convergence test: the full fit
    needs a start within subsample noise. NaN for a row whose coefficients are not
    finite or whose `nnz` is -1.

    `rows(idx)` returns the design matrix's rows `idx` (any shape) as `idx.shape + (p,)`;
    `Ts`, the stride rows of `x_outer_flat` or `x_outer_triu`, or None to build them."""
    k = nz.shape[0]
    Xs = rows(np.arange(0, n, stride))
    p = Xs.shape[1]
    if Ts is None:
        Ts = x_outer_triu(Xs)
    full = Ts.shape[1] == p * p
    if not full:
        ti, tj = np.triu_indices(p)
    ns = Xs.shape[0]
    L = max(int(nnz.max()), 1)
    mask = np.arange(L) < nnz[:, None]
    idx = np.where(mask, nz[:, :L], 0)
    Xt = rows(idx)  # (k, L, p)
    tw = mask.astype(np.float64)
    pw = np.full((k, ns), float(stride))
    on = mask & (idx % stride == 0)
    pw[np.nonzero(on)[0], idx[on] // stride] = 0.0
    logit = np.log(rate / (1 - rate))
    if beta0 is None:
        eta_s = eta_t = logit  # (k, 1), broadcast
    else:  # a row without a finite beta0 starts from its marginal rate
        ok = np.isfinite(beta0).all(axis=1)[:, None]
        b0 = np.where(ok, beta0, 0.0)
        eta_s = np.where(ok, b0 @ Xs.T, logit)
        eta_t = np.where(ok, np.einsum("kp,klp->kl", b0, Xt), logit)
    mu_s, mu_t = _sigmoid(eta_s), _sigmoid(eta_t)
    beta = np.full((k, p), np.nan)
    for step in range(steps):
        d_s = mu_s * (1.0 - mu_s)
        d_t = mu_t * (1.0 - mu_t)
        T = (pw * d_s) @ Ts
        if full:
            A = T.reshape(-1, p, p)
        else:
            A = np.empty((k, p, p))
            A[:, ti, tj] = T
            A[:, tj, ti] = T
        A += np.einsum("kl,klp,klq->kpq", tw * d_t, Xt, Xt)
        b = (pw * (d_s * eta_s - mu_s)) @ Xs
        b += np.einsum("kl,klp->kp", tw * (d_t * eta_t + 1.0 - mu_t), Xt)
        try:
            beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            return np.full((k, p), np.nan)
        if step + 1 < steps:
            eta_s = beta @ Xs.T
            eta_t = np.einsum("kp,klp->kl", beta, Xt)
            mu_s, mu_t = _sigmoid(eta_s), _sigmoid(eta_t)
    beta[~np.isfinite(beta).all(axis=1) | (nnz < 0)] = np.nan
    return beta


def _binomial_start(rows, n, p, Ts, nz, nnz, rate):
    """The binomial fits' warm start (see `_binomial_warm_start`): `_WARM_STEPS` steps
    on every `10 * _WARM_STRIDE`-th cell, then `_WARM_STEPS` on every `_WARM_STRIDE`-th;
    `2 * _WARM_STEPS` on the latter alone when the former are fewer than `100 p` or
    give no row finite coefficients."""
    if n // (10 * _WARM_STRIDE) >= 100 * p:
        pre = None if Ts is None else Ts[::10]
        beta0 = _binomial_warm_start(rows, n, pre, nz, nnz, rate, 10 * _WARM_STRIDE, _WARM_STEPS)
        if np.isfinite(beta0).any():
            return _binomial_warm_start(
                rows, n, Ts, nz, nnz, rate, _WARM_STRIDE, _WARM_STEPS, beta0
            )
    return _binomial_warm_start(rows, n, Ts, nz, nnz, rate, _WARM_STRIDE, 2 * _WARM_STEPS)


def _design_rows(design: StructuredDesign, idx: np.ndarray) -> np.ndarray:
    """`design.to_matrix()[idx]` without building the whole matrix."""
    out = np.zeros(idx.shape + (design.p,))
    out[..., design.dense] = design.X_dense[idx]
    for g in design.groups:
        c = g.codes[idx]
        on = c < g.n_levels
        out[np.nonzero(on) + (g.columns[c[on]],)] = 1.0
    return out


def _fit_batch(
    X: np.ndarray,
    Y: np.ndarray,
    family: str,
    *,
    eps: float = _EPS,
    maxit: int = _MAXIT,
    X_outer_flat: np.ndarray | None = None,
    mu_floor: float = _MU_FLOOR,
    direct_sums: bool = False,
    warm_start: bool = False,
) -> GlmFitBatchResult:
    n, p = X.shape
    sparse_y = sparse.issparse(Y)
    if sparse_y:
        Y = sparse.csr_matrix(Y)
        Y.sum_duplicates()
        # Kept sparse only where the bounded binomial route below takes it.
        sparse_y = (
            family == "binomial"
            and _HAVE_NUMBA
            and maxit >= 1
            and Y.shape[0] > 0
            and bool(np.all(Y.data == 1.0))
            and np.diff(Y.indptr).max() / Y.shape[1] <= _LOG1M_SERIES_MAX / 4
        )
        if not sparse_y:
            Y = Y.toarray()
        was_1d = False
    else:
        Y, was_1d = _as_2d(Y)
    k, n_y = Y.shape
    if n_y != n:
        raise ValueError(f"X has {n} rows but Y has {n_y} columns")

    if family == "poisson":
        mu = Y + 0.1
        deviance_fn = _poisson_deviance
    elif family == "binomial":
        # **Started at the marginal rate, not the textbook `(y + 0.5) / 2`.**
        # That default puts every cell at mu = 0.25 for a 0/1 response, so
        # eta starts at -1.10; the gRNA-target fits this package runs have a
        # true rate near 0.001, so eta* is about -6.9 and IRLS spends most of
        # its nine iterations simply travelling there. Starting from the
        # intercept-only fit -- the marginal rate of each response -- begins
        # essentially at eta*, and only the covariate structure is left to
        # solve for.
        #
        # This is a starting point, not a change of estimand: IRLS converges
        # to the same MLE either way, to the same tolerance.
        # The compiled route reads Y once: a 0/1 row's sum is an exact integer,
        # so its count over n is Y.mean's value.
        fast_start = sparse_y or (
            _HAVE_NUMBA and maxit >= 1 and k > 0 and Y.dtype == np.float64 and Y.flags.c_contiguous
        )
        if fast_start:
            # Room for every nonzero of a row whose rate allows the bounds (at most 1/64).
            nz = np.empty((k, n // 64 + 1), dtype=np.int64)
            yv = np.empty((k, n // 64 + 1))
            if sparse_y:
                counts = nnz = np.diff(Y.indptr).astype(np.int64)
                binary = True
                for r in range(k):
                    nz[r, : nnz[r]] = Y.indices[Y.indptr[r] : Y.indptr[r + 1]]
                    yv[r, : nnz[r]] = 1.0
            else:
                counts, binary, nnz = _binary_row_counts(Y, nz, yv)
            mean = (counts / n)[:, None] if binary else Y.mean(axis=1, keepdims=True)
        else:
            mean = Y.mean(axis=1, keepdims=True)
        rate = np.clip(mean, _MU_FLOOR, 1.0 - _MU_FLOOR)
        # Each row of mu is one value, so its logit is taken once per row.
        eta = np.broadcast_to(np.log(rate / (1 - rate)), (k, n))
        mu = np.broadcast_to(rate, (k, n))
        if fast_start:
            # Iteration 1 reads the read-only views and writes its clip into mu_buf.
            mu_buf = np.empty((k, n))
        else:
            mu = mu_buf = mu.copy()
            eta = eta.copy()
        deviance_fn = _binomial_deviance
    else:
        raise ValueError(f"unsupported family: {family}")

    if family == "poisson":
        eta = np.log(mu)
        saturated = None
    else:
        # Every term of a 0/1 response is exactly 0.0, so only another Y is summed.
        if not fast_start:
            binary = not np.any((Y != 0) & (Y != 1))
        saturated = np.zeros(k) if binary else _binomial_saturated(Y)
    dev_old = np.full(k, np.inf)
    converged = np.zeros(k, dtype=bool)
    n_iter = np.zeros(k, dtype=int)
    beta = np.zeros((k, p))
    # Depends only on X, so a caller that fits repeatedly against the same
    # design matrix should build it once with `x_outer_flat` and pass it in.
    # One Poisson response sums its normal equations from X, not X_outer_flat.
    direct = (
        direct_sums
        and family == "poisson"
        and _HAVE_NUMBA
        and k == 1
        and X.dtype == np.float64
        and Y.dtype == np.float64
    )
    if X_outer_flat is None and not direct:
        X_outer_flat = x_outer_flat(X)
    # The binomial weights run compiled when numba is there; same values up to rounding.
    fused = family == "binomial" and _HAVE_NUMBA
    if fused:
        if not sparse_y:
            Y = np.ascontiguousarray(Y, dtype=np.float64)
        w_buf = np.empty((k, n))
        wz_buf = np.empty((k, n))
    # Sparse responses decide convergence from deviance bounds; dev_old then holds
    # each row's lower bound, dev_up its upper, equal where dev_exact.
    # fast_start: float64 mu, so the bounds' rounding is float64's.
    # Every row's nonzeros listed, as the bounded route reads y only through them.
    bounded = (
        fused
        and fast_start
        and bool(np.max(rate) <= _LOG1M_SERIES_MAX / 4)
        and bool(np.all(nnz >= 0))
    )
    values_only = bounded and getattr(_FIT_STATE, "values_only", False)
    if family == "poisson":
        # Float64 Y, so mu and the deviance are float64 too.
        bounded = _HAVE_NUMBA and k > 0 and Y.dtype == np.float64 and bool(Y.flags.c_contiguous)
        if bounded:
            ysums = np.empty((k, 6))
            _poisson_y_sums(Y, _LOG_TABLE, ysums)
            eta_lo = (max(math.log(mu_floor), -700.0) if mu_floor > 0 else -700.0) + 1e-6
    if bounded and family == "binomial":
        # This path carries eta negated, so np.exp reads it as is; two buffers in turn
        # keep the previous one for the rebuild branch.
        eta = np.broadcast_to(-np.log(rate / (1 - rate)), (k, n))
        eta_bufs = (np.empty((k, n)), np.empty((k, n)))
    if warm_start and fused and fast_start and binary and n // _WARM_STRIDE >= 100 * p:
        beta0 = _binomial_start(X.__getitem__, n, p, X_outer_flat[::_WARM_STRIDE], nz, nnz, rate)
        ok = np.isfinite(beta0).all(axis=1)
        if ok.any():
            b0 = np.where(ok[:, None], beta0, 0.0)
            if bounded:  # eta negated
                start = np.matmul(-b0, X.T, out=eta_bufs[0])
                start[~ok] = eta[~ok]
                _mu_log1m_compiled(np.exp(start, out=w_buf), mu_buf, np.empty((k, 2)))
            else:
                start = b0 @ X.T
                start[~ok] = eta[~ok]
                np.clip(1.0 / (1.0 + np.exp(-start)), _MU_FLOOR, 1 - _MU_FLOOR, out=mu_buf)
            eta, mu = start, mu_buf
    if bounded:
        bound_buf = np.empty((k, 2 if family == "binomial" else 4))
        dev_up = np.full(k, np.inf)
        dev_exact = np.ones(k, dtype=bool)

    # `mu` is carried forward as loop state (rather than recomputed via exp(eta)
    # at the top of every iteration) and every elementwise op below is
    # restricted to the not-yet-converged columns -- at real dataset scale
    # (hundreds of genes/targets x hundreds of thousands of cells), each full
    # (k, n) elementwise pass costs real wall-clock time, and IRLS otherwise
    # redundantly recomputes exp(eta) == mu twice per iteration.
    for it in range(1, maxit + 1):
        active = ~converged
        n_active = int(np.sum(active))
        if n_active == 0:
            break
        all_active = n_active == k  # avoid a full-array fancy-index *copy* in
        # the (extremely common) case where every column is still active --
        # a boolean-indexing copy of the whole (k, n) array every iteration
        # was measured to cost more than the work it saves once most/all
        # columns converge together, which is the typical case here since
        # every gene/target shares the same design matrix.

        # Row slices: each response is contiguous, so this copy is sequential.
        # The bounded binomial route reads y only through nz, nnz and yv.
        Y_a = None if bounded and fused else Y if all_active else Y[active]
        eta_a = eta if all_active else eta[active]
        mu_a = mu if all_active else mu[active]

        if fused:
            w_a = w_buf[:n_active]
            wz_a = wz_buf[:n_active]
            if bounded:  # eta_a holds -eta
                nz_a, nnz_a, yv_a = (
                    (nz, nnz, yv) if all_active else (nz[active], nnz[active], yv[active])
                )
                _binomial_working_neg(yv_a, nz_a, nnz_a, eta_a, mu_a, w_a, wz_a)
            else:
                _binomial_working_compiled(Y_a, eta_a, mu_a, w_a, wz_a)
            beta_a = _batched_wls_solve(X, X_outer_flat, w_a, wz_a)
            sat_a = saturated if all_active else saturated[active]
            if bounded:
                nb = eta_bufs[1] if eta is eta_bufs[0] else eta_bufs[0]
                eta_new_a = np.matmul(-beta_a, X.T, out=nb if all_active else nb[:n_active])
                # w_a and wz_a are free once solved; all active, mu_a is mu, already read.
                mu_new_a = mu_buf if all_active else np.empty((n_active, n))
                _mu_log1m_compiled(np.exp(eta_new_a, out=w_a), mu_new_a, bound_buf[:n_active])
                yd_a = -_row_dot_at(yv_a, nz_a, nnz_a, eta_new_a)
                s1_lo, s1_hi = _log1m_sum_bounds(bound_buf[:n_active], n)
                dev_new_a = sat_a - 2.0 * (s1_hi + yd_a)
                dev_hi_a = sat_a - 2.0 * (s1_lo + yd_a)
                old_lo = dev_old if all_active else dev_old[active]
                old_hi = dev_up if all_active else dev_up[active]
                newly_converged_a, no = _decided(dev_new_a, dev_hi_a, old_lo, old_hi, eps)
                undecided = ~(newly_converged_a | no)
                exact_a = newly_converged_a | undecided if it < maxit else np.ones(n_active, bool)
                skip = None
                if values_only:
                    # Rows that end here without needing their deviance for a test.
                    skip = exact_a & ~undecided
                    exact_a = undecided
                if exact_a.any():
                    rows = slice(None) if exact_a.all() else exact_a
                    dev_new_a[rows] = dev_hi_a[rows] = sat_a[rows] - 2.0 * (
                        np.sum(np.log1p(-mu_new_a[rows]), axis=-1) + yd_a[rows]
                    )
                if undecided.any():
                    old = old_lo.copy()
                    rebuild = undecided & ~(dev_exact if all_active else dev_exact[active])
                    if rebuild.any():
                        # The previous mu: overwritten in place when all rows were active.
                        mu_prev = (
                            mu_a[rebuild]
                            if not all_active
                            else np.clip(1.0 / (1.0 + np.exp(eta_a)), _MU_FLOOR, 1 - _MU_FLOOR)[
                                rebuild
                            ]
                        )
                        old[rebuild] = sat_a[rebuild] - 2.0 * (
                            np.sum(np.log1p(-mu_prev), axis=-1)
                            - _row_dot_at(yv_a, nz_a, nnz_a, eta_a)[rebuild]
                        )
                    ratio = np.abs(dev_new_a - old) / (np.abs(dev_new_a) + 0.1)
                    newly_converged_a[undecided] = (ratio < eps)[undecided]
                if skip is not None and skip.any():
                    dev_new_a[skip] = dev_hi_a[skip] = np.nan
            else:
                eta_new_a = beta_a @ X.T
                # All active: mu_a is mu, already read, so the new values overwrite it.
                mu_new_a = np.clip(
                    1.0 / (1.0 + np.exp(-eta_new_a)),
                    _MU_FLOOR,
                    1 - _MU_FLOOR,
                    out=mu_buf if all_active else None,
                )
                dev_new_a = _binomial_deviance_from_eta(Y_a, mu_new_a, eta_new_a, sat_a)
        else:
            if family == "poisson":
                dmu_deta_a = mu_a
                var_a = mu_a
            else:  # binomial
                dmu_deta_a = mu_a * (1 - mu_a)
                var_a = dmu_deta_a

            w_a = (dmu_deta_a**2) / var_a
            z_a = eta_a + (Y_a - mu_a) / dmu_deta_a

            if direct:
                beta_a = _direct_wls_solve(X, w_a, w_a * z_a)
            else:
                beta_a = _batched_wls_solve(X, X_outer_flat, w_a, w_a * z_a)
            eta_new_a = beta_a @ X.T  # (k_a, p) @ (p, n) -> (k_a, n)

            mu_new_a = (
                np.clip(np.exp(eta_new_a), mu_floor, None)
                if family == "poisson"
                else np.clip(1.0 / (1.0 + np.exp(-eta_new_a)), _MU_FLOOR, 1 - _MU_FLOOR)
            )
            if family == "poisson" and bounded:
                dev_new_a, dev_hi_a = _poisson_deviance_bounds(
                    Y_a,
                    eta_new_a,
                    mu_new_a,
                    ysums if all_active else ysums[active],
                    eta_lo,
                    bound_buf[:n_active],
                )
                old_lo = dev_old if all_active else dev_old[active]
                old_hi = dev_up if all_active else dev_up[active]
                newly_converged_a, no = _decided(dev_new_a, dev_hi_a, old_lo, old_hi, eps)
                undecided = ~(newly_converged_a | no)
                exact_a = newly_converged_a | undecided if it < maxit else np.ones(n_active, bool)
                if exact_a.any():
                    rows = slice(None) if exact_a.all() else exact_a
                    dev_new_a[rows] = dev_hi_a[rows] = deviance_fn(Y_a[rows], mu_new_a[rows])
                if undecided.any():
                    old = old_lo.copy()
                    # mu_a still holds the previous mu: Poisson writes mu after this.
                    rebuild = undecided & ~(dev_exact if all_active else dev_exact[active])
                    if rebuild.any():
                        old[rebuild] = deviance_fn(Y_a[rebuild], mu_a[rebuild])
                    ratio = np.abs(dev_new_a - old) / (np.abs(dev_new_a) + 0.1)
                    newly_converged_a[undecided] = (ratio < eps)[undecided]
            elif family == "poisson":
                dev_new_a = deviance_fn(Y_a, mu_new_a)
            else:
                sat_a = saturated if all_active else saturated[active]
                dev_new_a = _binomial_deviance_from_eta(Y_a, mu_new_a, eta_new_a, sat_a)

        if not bounded:
            dev_old_a = dev_old if all_active else dev_old[active]
            newly_converged_a = np.abs(dev_new_a - dev_old_a) / (np.abs(dev_new_a) + 0.1) < eps

        if all_active:
            beta[:, :] = beta_a
            if fused:  # mu_buf was written in place; eta_new_a is a fresh array
                eta = eta_new_a
                mu = mu_buf
            else:
                eta[:, :] = eta_new_a
                mu[:, :] = mu_new_a
            dev_old[:] = dev_new_a
            if bounded:
                dev_up[:] = dev_hi_a
                dev_exact[:] = exact_a
            n_iter[:] = it
            converged[:] = newly_converged_a
        else:
            beta[active] = beta_a
            eta[active] = eta_new_a
            mu[active] = mu_new_a
            dev_old[active] = dev_new_a
            if bounded:
                dev_up[active] = dev_hi_a
                dev_exact[active] = exact_a
            n_iter[active] = it
            converged[active] = newly_converged_a

    mu_final = mu

    if was_1d:
        return GlmFitBatchResult(
            coefs=beta[0],
            fitted_values=mu_final[0],
            deviance=dev_old[0],
            n_iter=n_iter[0],
            converged=converged[0],
        )
    return GlmFitBatchResult(
        coefs=beta, fitted_values=mu_final, deviance=dev_old, n_iter=n_iter, converged=converged
    )


_CONTROLLER: ThreadpoolController | None = None


def one_blas_thread():
    """`threadpool_limits(limits=1, user_api="blas")`, without rescanning the loaded
    libraries on every call: the scan cost more than a one-pair fit. The limit
    is process-wide, so concurrent fits should run inside one outer limit."""
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = ThreadpoolController()
    return _CONTROLLER.limit(limits=1, user_api="blas")


def fit_poisson_glm_batch(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    eps: float = _EPS,
    maxit: int = _MAXIT,
    X_outer_flat: np.ndarray | None = None,
    mu_floor: float = _MU_FLOOR,
    direct_sums: bool = False,
) -> GlmFitBatchResult:
    """X: (n, p) shared design matrix. Y: (k, n) or (n,) response(s), one per row.

    `X_outer_flat`: optional, from `x_outer_flat(X)`. Pass it when fitting
    repeatedly against the same design matrix; it is rebuilt per call
    otherwise.

    `mu_floor`: lower bound on a fitted mean. R's `glm.fit` bounds it at the
    machine epsilon; the default here is 1e-10. See docs/design.md, "One
    Poisson GLM per gRNA".

    `direct_sums`: with numba, one float64 response and a float64 `X`, sum the
    normal equations from `X` in one compiled pass instead of from
    `X_outer_flat`. The same fit, rounded differently. See docs/design.md,
    "Gene fits sum from X".
    """
    with one_blas_thread():
        return _fit_batch(
            X,
            Y,
            "poisson",
            eps=eps,
            maxit=maxit,
            X_outer_flat=X_outer_flat,
            mu_floor=mu_floor,
            direct_sums=direct_sums,
        )


def fit_binomial_glm_batch(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    eps: float = _EPS,
    maxit: int = _MAXIT,
    X_outer_flat: np.ndarray | None = None,
    warm_start: bool = False,
) -> GlmFitBatchResult:
    """X: (n, p) shared design matrix. Y: (k, n) or (n,) 0/1 indicator(s), one per row;
    a (k, n) scipy sparse matrix is taken as is, without a dense copy where it can be.

    `X_outer_flat`: optional, from `x_outer_flat(X)`. Pass it when fitting
    repeatedly against the same design matrix; it is rebuilt per call
    otherwise.

    `warm_start`: with numba, start each 0/1 row of rate at most 1/64 from a
    few Newton steps of its fit on a cell subsample instead of its marginal
    rate. The same fit and convergence test, ending at another iterate within the tolerance. See
    docs/design.md, "Target fits start from a subsample fit".
    """
    with one_blas_thread():
        return _fit_batch(
            X, Y, "binomial", eps=eps, maxit=maxit, X_outer_flat=X_outer_flat, warm_start=warm_start
        )


def warm_compiled_sums() -> None:
    """Compile the per-level sums now, or load them from numba's cache, if numba is installed.

    A forked worker inherits the compiled function, so calling this before
    forking spares each worker its own compile or cache load.
    """
    if _HAVE_NUMBA:
        none = np.zeros(0, dtype=np.int64)
        _indicator_sums_compiled(
            np.zeros((1, 1), dtype=np.int64),
            np.ones(1, dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.zeros((1, 1)),
            np.zeros(1),
            np.zeros(1),
            none,
            none,
            np.zeros(1, dtype=np.int64),
        )


def _indicator_layout(design: StructuredDesign):
    """Offsets of each group's levels, and the pairs of groups with their table offsets."""
    levels = design.levels
    offsets = np.zeros(levels.size + 1, dtype=np.int64)
    np.cumsum(levels, out=offsets[1:])
    pairs = [(g, h) for g in range(levels.size) for h in range(g + 1, levels.size)]
    pair_g = np.asarray([g for g, _ in pairs], dtype=np.int64)
    pair_h = np.asarray([h for _, h in pairs], dtype=np.int64)
    pair_off = np.zeros(len(pairs) + 1, dtype=np.int64)
    np.cumsum([levels[g] * levels[h] for g, h in pairs], out=pair_off[1:])
    return offsets, pair_g, pair_h, pair_off


def _indicator_sums_numpy(design, offsets, wXd, w, wz, pair_g, pair_h, pair_off):
    """Per-level sums of `w`, `wz` and each column of `wXd`, and each pair of groups'
    table of `w`, by `np.bincount`; the layout `_indicator_sums_compiled` returns."""
    total = int(offsets[-1])
    diag = np.zeros(total)
    bsum = np.zeros(total)
    S = np.zeros((wXd.shape[1], total))
    for g, group in enumerate(design.groups):
        L, codes, o = group.n_levels, group.codes, int(offsets[g])
        diag[o : o + L] = np.bincount(codes, weights=w, minlength=L + 1)[:L]
        bsum[o : o + L] = np.bincount(codes, weights=wz, minlength=L + 1)[:L]
        for k in range(wXd.shape[1]):
            S[k, o : o + L] = np.bincount(codes, weights=wXd[:, k], minlength=L + 1)[:L]
    cross = np.zeros(int(pair_off[-1]))
    for q in range(pair_g.size):
        g, h = design.groups[pair_g[q]], design.groups[pair_h[q]]
        Lg, Lh = g.n_levels, h.n_levels
        table = np.bincount(
            g.codes * (Lh + 1) + h.codes, weights=w, minlength=(Lg + 1) * (Lh + 1)
        ).reshape(Lg + 1, Lh + 1)[:Lg, :Lh]
        cross[pair_off[q] : pair_off[q + 1]] = table.ravel()
    return diag, bsum, S, cross


def structured_normal_equations(
    design: StructuredDesign, w: np.ndarray, wz: np.ndarray, *, compiled: bool | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """`(X^T diag(w) X, X^T wz)` for a `StructuredDesign`, in the design's column order.

    The dense block is two BLAS products; every block that touches an
    indicator group is a sequential per-level sum: the cross products with
    the dense columns, the group's diagonal, and the table of each pair of
    groups. That is `O(n * (d^2 + G*d + G^2))` work for `d` dense columns and
    `G` groups, against `O(n * p^2)` for the full products, and no `(n, p^2)`
    array. Equal to `X.T @ (w[:, None] * X)`
    and `X.T @ wz` in exact arithmetic, not bit for bit.

    `compiled` picks the one-pass numba kernel (the default when numba is
    installed) or `np.bincount`; both add every sum's terms in cell order, so
    they agree bit for bit. See docs/design.md, "Indicator columns in the IRLS".
    """
    p = design.p
    A = np.zeros((p, p))
    b = np.zeros(p)
    D = design.dense
    wXd = design.X_dense * w[:, None]
    if D.size:
        A[np.ix_(D, D)] = design.X_dense.T @ wXd
        b[D] = design.X_dense.T @ wz
    if not design.groups:
        return A, b
    offsets, pair_g, pair_h, pair_off = _indicator_layout(design)
    use_compiled = _HAVE_NUMBA if compiled is None else compiled
    if use_compiled and not _HAVE_NUMBA:
        raise RuntimeError("compiled=True needs numba")
    sums = _indicator_sums_compiled if use_compiled else None
    if sums is not None:
        diag, bsum, S, cross = sums(
            design.codes_matrix, design.levels, offsets, wXd, w, wz, pair_g, pair_h, pair_off
        )
    else:
        diag, bsum, S, cross = _indicator_sums_numpy(
            design, offsets, wXd, w, wz, pair_g, pair_h, pair_off
        )
    for g, group in enumerate(design.groups):
        cols, sl = group.columns, slice(int(offsets[g]), int(offsets[g + 1]))
        A[cols, cols] = diag[sl]
        b[cols] = bsum[sl]
        if D.size:
            A[np.ix_(D, cols)] = S[:, sl]
            A[np.ix_(cols, D)] = S[:, sl].T
    for q in range(pair_g.size):
        g, h = design.groups[pair_g[q]], design.groups[pair_h[q]]
        table = cross[pair_off[q] : pair_off[q + 1]].reshape(g.n_levels, h.n_levels)
        A[np.ix_(g.columns, h.columns)] = table
        A[np.ix_(h.columns, g.columns)] = table.T
    return A, b


def structured_linear_predictor(design: StructuredDesign, beta: np.ndarray) -> np.ndarray:
    """`X @ beta` for a `StructuredDesign`: the dense columns' product plus each group's level."""
    eta = design.X_dense @ beta[design.dense] if design.dense.size else np.zeros(design.n)
    for g in design.groups:
        eta += np.append(beta[g.columns], 0.0)[g.codes]
    return eta


def _fit_structured(
    design: StructuredDesign,
    y: np.ndarray,
    family: str,
    *,
    eps: float,
    maxit: int,
    mu_floor: float,
    warm_start: bool = False,
) -> GlmFitBatchResult:
    """`_fit_batch` for one response, with the normal equations of a `StructuredDesign`.

    The same IRLS step for step: the same starting point, weights, working
    response, deviance and stopping rule, and the same floor on the mean.
    Only `X^T W X`, `X^T W z` and `X beta` are formed differently.
    """
    y = np.asarray(y, dtype=float)
    if y.shape != (design.n,):
        raise ValueError(f"the design has {design.n} rows but y has shape {y.shape}")
    if family == "poisson":
        mu = y + 0.1
        eta = np.log(mu)
        saturated = None
    elif family == "binomial":
        # Started at the marginal rate, as `_fit_batch` starts.
        rate = float(np.clip(y.mean(), _MU_FLOOR, 1.0 - _MU_FLOOR))
        mu = np.full(design.n, rate)
        eta = np.log(mu / (1 - mu))
        saturated = float(_binomial_saturated(y[None, :])[0])
        nzr = np.flatnonzero(y)
        if (
            warm_start
            and _HAVE_NUMBA
            and design.n // _WARM_STRIDE >= 100 * design.p
            and nzr.size <= design.n // 64 + 1
            and np.all(y[nzr] == 1.0)
        ):
            beta0 = _binomial_start(
                lambda idx: _design_rows(design, idx),
                design.n,
                design.p,
                None,
                nzr[None],
                np.array([nzr.size]),
                np.array([[rate]]),
            )[0]
            if np.isfinite(beta0).all():
                eta = structured_linear_predictor(design, beta0)
                mu = np.clip(1.0 / (1.0 + np.exp(-eta)), _MU_FLOOR, 1 - _MU_FLOOR)
    else:
        raise ValueError(f"unsupported family: {family}")

    dev_old = np.inf
    converged = False
    n_iter = 0
    beta = np.zeros(design.p)
    for it in range(1, maxit + 1):
        if family == "poisson":
            dmu_deta = mu
            var = mu
        else:
            dmu_deta = mu * (1 - mu)
            var = dmu_deta
        w = (dmu_deta**2) / var
        z = eta + (y - mu) / dmu_deta
        A, b = structured_normal_equations(design, w, w * z)
        beta = np.linalg.solve(A, b)
        eta = structured_linear_predictor(design, beta)
        if family == "poisson":
            mu = np.clip(np.exp(eta), mu_floor, None)
            dev_new = float(_poisson_deviance(y, mu))
        else:
            mu = np.clip(1.0 / (1.0 + np.exp(-eta)), _MU_FLOOR, 1 - _MU_FLOOR)
            dev_new = float(_binomial_deviance_from_eta(y, mu, eta, saturated))
        n_iter = it
        converged = abs(dev_new - dev_old) / (abs(dev_new) + 0.1) < eps
        dev_old = dev_new
        if converged:
            break
    return GlmFitBatchResult(
        coefs=beta, fitted_values=mu, deviance=dev_old, n_iter=n_iter, converged=converged
    )


def fit_poisson_glm_structured(
    design: StructuredDesign,
    y: np.ndarray,
    *,
    eps: float = _EPS,
    maxit: int = _MAXIT,
    mu_floor: float = _MU_FLOOR,
) -> GlmFitBatchResult:
    """One Poisson GLM by IRLS on a `StructuredDesign`; the result of `fit_poisson_glm_batch`
    for a single response, up to floating-point summation order.

    `y`: `(n,)` counts. Returns a `GlmFitBatchResult` with `coefs` `(p,)` and
    `fitted_values` `(n,)`. See docs/design.md, "Indicator columns in the IRLS".
    """
    with one_blas_thread():
        return _fit_structured(design, y, "poisson", eps=eps, maxit=maxit, mu_floor=mu_floor)


def fit_binomial_glm_structured(
    design: StructuredDesign,
    y: np.ndarray,
    *,
    eps: float = _EPS,
    maxit: int = _MAXIT,
    warm_start: bool = False,
) -> GlmFitBatchResult:
    """One logistic GLM by IRLS on a `StructuredDesign`; the result of
    `fit_binomial_glm_batch` for a single 0/1 response, up to floating-point
    summation order, `warm_start` included. See docs/design.md, "Indicator
    columns in the IRLS".
    """
    with one_blas_thread():
        return _fit_structured(
            design, y, "binomial", eps=eps, maxit=maxit, mu_floor=_MU_FLOOR, warm_start=warm_start
        )
