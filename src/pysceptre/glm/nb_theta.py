"""Exact port of sceptre's `estimate_theta` (negative-binomial dispersion
estimation given a fixed, already-fitted mean `mu`).

Ported verbatim from `compute_nb_size_param_functions.cpp` at the pinned
upstream commit katsevich-lab/sceptre@e7866dd4bc158e4415588c4dde0a69da6ac93166
(verified against the source directly, not reconstructed). Three-stage
fallback: Newton-Raphson MLE on the NB profile likelihood (using digamma/
trigamma) -> method-of-moments Newton iteration matching residual variance
to the residual degrees of freedom -> the method-of-moments pilot estimate
itself, whichever succeeds first (in that preference order, MLE first).

Performance note: `_nb_score`/`_nb_info` evaluate `digamma`/`trigamma` at
`theta + y`, which depends only on the *value* of each count `y_i`, not on
`mu_i` or which cell it came from. Since `y` holds small non-negative
integer counts, real datasets have far fewer distinct values than cells
(profiled: this was ~90% of `perform_response_precomputation`'s total time
at real dataset scale, dominated by evaluating these special functions on
full length-n_cells arrays every Newton iteration). Deduplicating by unique
count value before calling digamma/trigamma, then weighting by how many
cells had that value, is mathematically exact (these are deterministic
scalar functions -- grouping identical inputs changes nothing about the
result, mod floating-point summation order), not an approximation.
"""

from __future__ import annotations

import platform

import numpy as np
from scipy.special import digamma, polygamma

try:
    from numba import njit

    @njit(cache=True, nogil=True, error_model="numpy")
    def _leaf_sum(buf, n):
        """numpy's pairwise-sum leaf over `buf[:n]`, `n <= 128`."""
        if n < 8:
            res = 0.0
            for i in range(n):
                res += buf[i]
            return res
        r0, r1, r2, r3 = buf[0], buf[1], buf[2], buf[3]
        r4, r5, r6, r7 = buf[4], buf[5], buf[6], buf[7]
        m = n - n % 8
        for i in range(8, m, 8):
            r0 += buf[i]
            r1 += buf[i + 1]
            r2 += buf[i + 2]
            r3 += buf[i + 3]
            r4 += buf[i + 4]
            r5 += buf[i + 5]
            r6 += buf[i + 6]
            r7 += buf[i + 7]
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        for i in range(m, n):
            res += buf[i]
        return res

    @njit(cache=True, nogil=True, error_model="numpy")
    def _score_info_compiled(mu, y, y_inverse, dg, tg, theta, dg_t, log_t, tg_t, inv_t):
        """`_nb_score` and `_nb_info` in one pass: each element in numpy's operation
        order, each sum by numpy's pairwise tree (an explicit stack: numba cannot
        load a cached self-recursive function)."""
        lo_s = np.empty(64, np.int64)
        n_s = np.empty(64, np.int64)
        st_s = np.empty(64, np.int64)
        ls_s = np.empty(64)
        li_s = np.empty(64)
        bs = np.empty(128)
        bi = np.empty(128)
        lo_s[0] = 0
        n_s[0] = mu.shape[0]
        st_s[0] = 0
        top = 1
        rs = 0.0
        ri = 0.0
        while top > 0:
            f = top - 1
            lo = lo_s[f]
            m = n_s[f]
            n2 = m // 2
            n2 -= n2 % 8
            if st_s[f] == 0:
                if m <= 128:
                    for k in range(m):
                        i = lo + k
                        mpt = mu[i] + theta
                        yt = y[i] + theta
                        j = y_inverse[i]
                        bs[k] = ((((dg[j] - dg_t) + log_t) + 1.0) - np.log(mpt)) - yt / mpt
                        bi[k] = (((tg_t - tg[j]) - inv_t) + 2.0 / mpt) - yt / (mpt * mpt)
                    rs = _leaf_sum(bs, m)
                    ri = _leaf_sum(bi, m)
                    top -= 1
                else:
                    st_s[f] = 1
                    lo_s[top] = lo
                    n_s[top] = n2
                    st_s[top] = 0
                    top += 1
            elif st_s[f] == 1:
                ls_s[f] = rs
                li_s[f] = ri
                st_s[f] = 2
                lo_s[top] = lo + n2
                n_s[top] = m - n2
                st_s[top] = 0
                top += 1
            else:
                rs = ls_s[f] + rs
                ri = li_s[f] + ri
                top -= 1
        return rs, ri

    @njit(cache=True, nogil=True, error_model="numpy")
    def _log_compiled(x):
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            out[i] = np.log(x[i])
        return out

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    _HAVE_NUMBA = False


def _trigamma(x: np.ndarray | float) -> np.ndarray | float:
    return polygamma(1, x)


def nb_theta_pilot_est(y: np.ndarray, mu: np.ndarray) -> float:
    n = y.size
    denom = np.sum((y / mu - 1) ** 2)
    return n / denom


def _nb_score(
    theta: float, mu: np.ndarray, y: np.ndarray, unique_y: np.ndarray, y_inverse: np.ndarray
) -> float:
    # Gather the deduplicated digamma values back to full per-cell shape (via
    # `y_inverse`) *before* summing, rather than summing the weighted unique
    # values directly -- this preserves the exact same floating-point
    # summation order as evaluating digamma(theta+y) directly (just without
    # redundantly calling digamma on repeated values), which matters because
    # Newton-Raphson on a near-degenerate profile likelihood (e.g. theta far
    # out in the near-Poisson regime) is numerically sensitive enough that a
    # merely mathematically-equivalent but differently-ordered sum can send
    # it down a different, divergent path.
    digamma_full = digamma(theta + unique_y)[y_inverse]
    mu_plus_theta = (
        mu + theta
    )  # computed once, reused below (IEEE754 addition is commutative/order-exact, so this is bit-identical to recomputing)
    return float(
        np.sum(
            digamma_full
            - digamma(theta)
            + np.log(theta)
            + 1
            - np.log(mu_plus_theta)
            - (y + theta) / mu_plus_theta
        )
    )


def _nb_info(
    theta: float, mu: np.ndarray, y: np.ndarray, unique_y: np.ndarray, y_inverse: np.ndarray
) -> float:
    trigamma_full = _trigamma(theta + unique_y)[y_inverse]
    mu_plus_theta = mu + theta
    return float(
        np.sum(
            _trigamma(theta)
            - trigamma_full
            - 1 / theta
            + 2 / mu_plus_theta
            - (y + theta) / mu_plus_theta**2
        )
    )


def _nb_score_info(
    theta: float, mu: np.ndarray, y: np.ndarray, unique_y: np.ndarray, y_inverse: np.ndarray
) -> tuple[float, float]:
    """`(_nb_score(...), _nb_info(...))` from the compiled pass; same values, bit for bit."""
    return _score_info_compiled(
        mu,
        y,
        y_inverse,
        digamma(theta + unique_y),
        _trigamma(theta + unique_y),
        theta,
        digamma(theta),
        np.log(theta),
        _trigamma(theta),
        1 / theta,
    )


_COMPILED_OK = None  # True once `_nb_score_info` reproduced numpy on fixed inputs


def _compiled_ok() -> bool:
    """Whether the compiled pass may stand in for numpy here: numba is installed,
    numpy's float64 log is not its own SIMD one (x86 AVX512F), and the pass
    reproduces `_nb_score` and `_nb_info` and numpy's log on fixed inputs.
    Checked once per process."""
    global _COMPILED_OK
    if _COMPILED_OK is None:
        ok = _HAVE_NUMBA
        if ok and platform.machine().lower() in ("x86_64", "amd64", "i386", "i686", "x86"):
            try:
                from numpy._core._multiarray_umath import __cpu_features__ as features
            except ImportError:
                from numpy.core._multiarray_umath import __cpu_features__ as features
            ok = not features.get("AVX512F", True)
        rng = np.random.default_rng(0)
        if ok:
            x = np.concatenate(
                [
                    10.0 ** rng.uniform(-300, 300, 20000),
                    rng.uniform(0.5, 2.0, 20000),
                    10.0 ** rng.uniform(-3, 6, 20000),
                ]
            )
            ok = np.array_equal(_log_compiled(x), np.log(x))
        for n in (1, 7, 8, 9, 127, 128, 129, 136, 255, 256, 257, 1000, 4099, 65537, 567690):
            if not ok:
                break
            for theta in (0.37, 12.5, 4000.0):
                y = np.floor(rng.exponential(3.0, n) * (rng.random(n) < 0.6))
                mu = rng.gamma(2.0, 2.0, n) + 1e-3
                unique_y, y_inverse = np.unique(y, return_inverse=True)
                want = (
                    _nb_score(theta, mu, y, unique_y, y_inverse),
                    _nb_info(theta, mu, y, unique_y, y_inverse),
                )
                if _nb_score_info(np.float64(theta), mu, y, unique_y, y_inverse) != want:
                    ok = False
                    break
        _COMPILED_OK = bool(ok)
    return _COMPILED_OK


def nb_theta_mle(
    t0: float,
    y: np.ndarray,
    mu: np.ndarray,
    limit: int,
    eps: float,
    unique_y: np.ndarray,
    y_inverse: np.ndarray,
) -> tuple[float, bool]:
    # Mirrors C++'s `while (++it < limit && fabs(del) > eps)`: `it` is
    # incremented as part of the loop condition itself (before the body
    # runs), so the post-loop value of `it` is exactly `limit` iff the loop
    # was terminated by running out of iterations rather than by converging.
    compiled = (
        all(a.ndim == 1 and a.dtype == np.float64 and a.flags.c_contiguous for a in (mu, y))
        and y_inverse.dtype == np.intp
        and mu.size == y.size == y_inverse.size
        and np.geterr()["divide"] != "raise"
        and np.geterr()["invalid"] != "raise"
        and np.geterr()["over"] != "raise"
        and _compiled_ok()
    )
    it = 0
    delta = 1.0
    while True:
        it += 1
        if not (it < limit and abs(delta) > eps):
            break
        t0 = abs(t0)
        if np.isinf(t0):
            # sceptre's boost digamma throws on an infinite theta, and its estimate_theta catches it
            raise OverflowError("theta overflowed in the Newton step")
        if compiled:
            score, info = _nb_score_info(t0, mu, y, unique_y, y_inverse)
        else:
            score, info = (
                _nb_score(t0, mu, y, unique_y, y_inverse),
                _nb_info(t0, mu, y, unique_y, y_inverse),
            )
        # IEEE division, as the C++ does: 0/0 is NaN, which ends the loop with a warning
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = float(np.float64(score) / np.float64(info))
        t0 += delta
    warning = (t0 < 0) or (it == limit) or not np.isfinite(t0)
    return t0, warning


def nb_theta_mm(
    t0: float, y: np.ndarray, mu: np.ndarray, dfr: float, limit: int, eps: float
) -> tuple[float, bool]:
    it = 0
    delta = 1.0
    while True:
        it += 1
        if not (it < limit and abs(delta) > eps):
            break
        t0 = abs(t0)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            # Newton's method can transiently overshoot to a very large/inf t0
            # before the post-loop isfinite() check catches it -- same as the
            # ported C++, which computes in double precision without guarding
            # against intermediate overflow either.
            numer = np.sum((y - mu) ** 2 / (mu + mu**2 / t0)) - dfr
            denom = np.sum((y - mu) ** 2 / (mu + t0) ** 2)
            delta = numer / denom
        t0 -= delta
    warning = (t0 < 0) or (it == limit) or not np.isfinite(t0)
    return t0, warning


def _unique_counts(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(y, return_inverse=True)`, by a bincount when y holds small non-negative integers."""
    if (
        y.ndim == 1
        and y.size
        and y.min() >= 0
        and y.max() < 2**20
        and np.array_equal(y, np.rint(y))
    ):
        yi = y.astype(np.intp)
        present = np.flatnonzero(np.bincount(yi))
        rank = np.zeros(present[-1] + 1, dtype=np.intp)
        rank[present] = np.arange(present.size)
        return present.astype(y.dtype), rank[yi]
    return np.unique(y, return_inverse=True)


def estimate_theta(
    y: np.ndarray,
    mu: np.ndarray,
    dfr: float,
    limit: int = 50,
    eps: float = np.finfo(float).eps ** 0.25,
) -> tuple[float, int]:
    """Returns (theta_estimate, method) with method in {1: MLE, 2: MM, 3: pilot}."""
    unique_y, y_inverse = _unique_counts(y)
    t0 = nb_theta_pilot_est(y, mu)
    estimate = t0
    method = 3
    try:
        est, warn = nb_theta_mle(t0, y, mu, limit, eps, unique_y, y_inverse)
        estimate = est
        method = 1
        if warn:
            est, warn = nb_theta_mm(t0, y, mu, dfr, limit, eps)
            estimate = est
            method = 2
            if warn:
                estimate = t0
                method = 3
    except Exception:
        pass
    return estimate, method


def perform_response_precomputation(
    expressions: np.ndarray, covariate_matrix: np.ndarray
) -> tuple[np.ndarray, float]:
    """Port of `perform_response_precomputation`: Poisson IRLS fit for the mean,
    then NB dispersion (theta) estimated from the Poisson-fitted mu, clamped to
    [0.01, 1000]. Returns (fitted_coefs, theta)."""
    from .irls import fit_poisson_glm_batch

    fit = fit_poisson_glm_batch(covariate_matrix, expressions)
    theta_est, _method = estimate_theta(
        y=expressions,
        mu=fit.fitted_values,
        dfr=covariate_matrix.shape[0] - covariate_matrix.shape[1],
        limit=50,
        eps=np.finfo(float).eps ** 0.25,
    )
    theta = max(min(theta_est, 1000.0), 0.01)
    return fit.coefs, theta
