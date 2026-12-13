"""Port of sceptre's `compute_D_matrix` / `compute_precomputation_pieces`.

These are plain R-level functions (not compiled), so this is a direct,
low-risk port of visible source rather than a reconstruction.

Note on `D`: R's `eigen(Zt_wZ, symmetric = TRUE)` and numpy's `np.linalg.eigh`
may return eigenvalues/eigenvectors in different order and with different
signs (LAPACK routine differences, and R returns eigenvalues in *decreasing*
order while `eigh` returns them in *increasing* order). This does not affect
correctness: `D`'s rows only ever appear in the test statistic via
`sum_k (sum_{i in trt} D[k, i])^2`, which is invariant under row permutation
and sign flips of `D`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit

    _BLOCK = 2048

    @njit(cache=True, nogil=True)
    def _pieces_pass1(y, X, coefs, theta, mu, out, A):
        """Fills `mu`, `out[:, 0]` (a) and `out[:, 1]` (w), and `A` = Zt_wZ, summed
        four cells at a time in blocks of `_BLOCK`."""
        n, p = X.shape
        m = p * (p + 1) // 2
        acc = np.empty(m)
        tri = np.zeros(m)
        for b0 in range(0, n, _BLOCK):
            b1 = min(b0 + _BLOCK, n)
            for i in range(b0, b1):
                eta = 0.0
                for j in range(p):
                    eta += X[i, j] * coefs[j]
                mui = np.exp(eta)
                denom = 1 + mui / theta
                mu[i] = mui
                out[i, 0] = (y[i] - mui) / denom
                out[i, 1] = mui / denom
            acc[:] = 0.0
            i = b0
            while i + 3 < b1:
                w0 = out[i, 1]
                w1 = out[i + 1, 1]
                w2 = out[i + 2, 1]
                w3 = out[i + 3, 1]
                k = 0
                for j in range(p):
                    a0 = w0 * X[i, j]
                    a1 = w1 * X[i + 1, j]
                    a2 = w2 * X[i + 2, j]
                    a3 = w3 * X[i + 3, j]
                    for col in range(j, p):
                        acc[k] += (a0 * X[i, col] + a1 * X[i + 1, col]) + (
                            a2 * X[i + 2, col] + a3 * X[i + 3, col]
                        )
                        k += 1
                i += 4
            while i < b1:
                k = 0
                for j in range(p):
                    a0 = out[i, 1] * X[i, j]
                    for col in range(j, p):
                        acc[k] += a0 * X[i, col]
                        k += 1
                i += 1
            for k in range(m):
                tri[k] += acc[k]
        k = 0
        for j in range(p):
            for col in range(j, p):
                A[j, col] = tri[k]
                A[col, j] = tri[k]
                k += 1

    @njit(cache=True, nogil=True)
    def _pieces_pass2(X, M, out, h):
        """`out[i, 2:]` = w_i * M @ X[i], with w_i read from `out[i, 1]`; `h[i]` its norm."""
        n, p = X.shape
        for i in range(n):
            wi = out[i, 1]
            hh = 0.0
            for k in range(p):
                s = 0.0
                for j in range(p):
                    s += M[k, j] * X[i, j]
                d = wi * s
                out[i, 2 + k] = d
                hh += d * d
            h[i] = np.sqrt(hh)

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    _HAVE_NUMBA = False


@dataclass
class PrecomputationPieces:
    mu: np.ndarray
    w: np.ndarray
    a: np.ndarray
    D: np.ndarray
    # Extreme eigenvalues of Zt_wZ. `compute_D_matrix` divides by the square
    # root of each, so a near-zero smallest eigenvalue means the corresponding
    # row of D is amplified roundoff rather than signal.
    #
    # The test has to be *relative*: exactly collinear covariates give a
    # smallest eigenvalue around 1e-14 rather than 0, and D stays finite, so
    # checking for non-positive values or non-finite D both miss it. Compare
    # against `max_eigenvalue` instead -- see
    # `pipeline/discovery.py::summarize_gene_fits`.
    min_eigenvalue: float = float("nan")
    max_eigenvalue: float = float("nan")
    # `[a, w, D.T]` as one C-ordered `(n, p + 2)` array, the operand of the null
    # statistics (`score_stat.stack_pieces`); `a`, `w` and `D` are views into it.
    stacked: np.ndarray | None = None
    # Each cell's norm of `D[:, i]`, for the stage-1 bounds (`score_stat`, `placement_first_stage_many`).
    h: np.ndarray | None = None


def compute_D_matrix(Zt_wZ: np.ndarray, wZ: np.ndarray) -> np.ndarray:
    """Zt_wZ: (p, p) symmetric. wZ: (n, p). Returns D: (p, n)."""
    eigvals, eigvecs = np.linalg.eigh(Zt_wZ)
    lambda_minus_half = 1.0 / np.sqrt(eigvals)
    D = (lambda_minus_half[:, None] * eigvecs.T) @ wZ.T
    return D


def _first_pass(y, X, coefs, theta, out):
    """`mu` and `Zt_wZ`, with `a` and `w` written to `out[:, 0]` and `out[:, 1]`."""
    n, p = X.shape
    if _HAVE_NUMBA:
        mu = np.empty(n)
        Zt_wZ = np.empty((p, p))
        _pieces_pass1(
            np.ascontiguousarray(y, dtype=np.float64),
            X,
            np.ascontiguousarray(coefs, dtype=np.float64),
            float(theta),
            mu,
            out,
            Zt_wZ,
        )
        return mu, Zt_wZ
    mu = np.exp(X @ coefs)
    denom = 1 + mu / theta
    out[:, 0] = (y - mu) / denom
    out[:, 1] = mu / denom
    return mu, X.T @ (out[:, 1][:, None] * X)


def conditioning(covariate_matrix: np.ndarray, fitted_coefs: np.ndarray, theta: float):
    """`(min_eigenvalue, max_eigenvalue)` exactly as `compute_precomputation_pieces`
    reports them, without building its pieces."""
    n = covariate_matrix.shape[0]
    _, Zt_wZ = _first_pass(np.zeros(n), covariate_matrix, fitted_coefs, theta, np.empty((n, 2)))
    eigvals = np.linalg.eigh(Zt_wZ)[0]
    return float(eigvals[0]), float(eigvals[-1])


def compute_precomputation_pieces(
    expression_vector: np.ndarray,
    covariate_matrix: np.ndarray,
    fitted_coefs: np.ndarray,
    theta: float,
    full_test_stat: bool = True,
) -> PrecomputationPieces:
    if not full_test_stat:
        raise NotImplementedError(
            "full_test_stat=False is the reduced-statistic branch used by sceptre's "
            "score-only code paths, which the complement+CRT discovery-analysis path "
            "targeted here never exercises; not implemented."
        )
    X = covariate_matrix
    n, p = X.shape
    stacked = np.empty((n, p + 2), dtype=np.float64)
    # Two passes over the cells, eigh between them; docs/design.md, "Gene pieces in two passes".
    mu, Zt_wZ = _first_pass(expression_vector, X, fitted_coefs, theta, stacked)
    eigvals, eigvecs = np.linalg.eigh(Zt_wZ)
    M = np.ascontiguousarray((1.0 / np.sqrt(eigvals))[:, None] * eigvecs.T)
    h = np.empty(n)
    if _HAVE_NUMBA:
        _pieces_pass2(X, M, stacked, h)
    else:
        stacked[:, 2:] = (stacked[:, 1][:, None] * X) @ M.T
        np.sqrt(np.einsum("ik,ik->i", stacked[:, 2:], stacked[:, 2:]), out=h)
    return PrecomputationPieces(
        mu=mu,
        w=stacked[:, 1],
        a=stacked[:, 0],
        D=stacked[:, 2:].T,
        min_eigenvalue=float(eigvals[0]),
        max_eigenvalue=float(eigvals[-1]),
        stacked=stacked,
        h=h,
    )
