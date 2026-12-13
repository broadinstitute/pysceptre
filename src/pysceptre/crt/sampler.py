"""Port of `crt_index_sampler_fast` / `crt_index_sampler` (generate_samples_functions.cpp).

For each cell j, the number of the B synthetic (resampled) treatment sets
that include it, M_j, is Binomial(B, fitted_probabilities[j])-distributed,
and conditional on M_j, cell j is placed into a uniformly random size-M_j
subset of the B sets. R's `crt_index_sampler_fast` implements this via a
Binomial draw + Fisher-Yates without-replacement placement per cell; that is
*exactly* distributionally equivalent to the much simpler "naive" algorithm
of drawing B independent Bernoulli(p_j) coin flips per cell
(`crt_index_sampler`, also in the source) -- R only bothers with the
WOR-based algorithm because it's faster in a per-cell C++ loop when p_j is
small.

That performance argument doesn't transfer to a Python port: a per-cell
Python loop (whether doing the naive Bernoulli-per-draw or the WOR-based
"fast" algorithm) is far too slow at real scale (~3,000 gRNA targets x
~590,000 cells x ~5,500 resamples -- measured in the hours here). But
naively vectorizing the *naive* algorithm (materializing a dense
(n_cells, B) boolean matrix) is no better: that's O(n_cells * B) random
draws regardless of how few cells actually end up included anywhere, which
at real scale is billions of draws per target x thousands of targets.

The actual fix is to generate only the sparse set of (cell, draw) inclusions
that occur, exploiting that E[inclusions] = B * sum(fitted_probabilities) =
B * n_trt (by the intercept property of logistic-regression MLE fits,
sum(fitted_probabilities) exactly equals the observed treated-cell count)
-- a few million entries per target, not billions:
  1. Draw M_j ~ Binomial(B, p_j) for every cell at once (vectorized, O(n_cells)).
  2. Generate sum(M_j) candidate (cell, slot) pairs by sampling each cell's
     M_j slots *with* replacement from {0,...,B-1}, an approximation to the
     WOR placement R's algorithm uses. **Nothing is de-duplicated**: a cell
     that lands on the same slot twice is listed, and counted, twice in that
     resample. About half the inclusion probability of listings repeat, so
     the approximation is only used where targets are a tiny share of the
     cells; `crt_index_sampler` chooses (see docs/design.md, "The CRT sampler
     draws with replacement").
  3. Group the resulting (cell, slot) pairs by slot. Since slot values are
     bounded integers in [0, B), this is a counting-sort problem (O(n + B)),
     not a general comparison-sort one -- profiling showed a numpy
     `argsort`-based grouping was the dominant cost of this whole module at
     real dataset scale, so the grouping step is instead a `numba`-jitted
     two-pass counting sort (count, then scatter) when numba is available,
     falling back to the `argsort`-based version otherwise.

R seeds `boost::mt19937` with a fixed literal seed (4) on every call, making
its draws exactly reproducible *within R*. Reproducing that exact bit stream
from Python is not attempted (different RNG algorithm and seeding scheme) --
validate the distribution of draws instead (per-cell inclusion rate,
resulting null-statistic distribution), not bit-for-bit equality. See
tests/validation/test_crt_sampler.py.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _counting_sort_group(
        cell_ids: np.ndarray, positions: np.ndarray, B: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = cell_ids.shape[0]
        counts = np.zeros(B, dtype=np.int64)
        for i in range(n):
            counts[positions[i]] += 1
        boundaries = np.cumsum(counts)
        starts = boundaries - counts
        write_pos = starts.copy()
        sorted_cells = np.empty(n, dtype=np.int64)
        for i in range(n):
            b = positions[i]
            sorted_cells[write_pos[b]] = cell_ids[i]
            write_pos[b] += 1
        return sorted_cells, starts, boundaries

    @njit(cache=True, nogil=True)
    def _group_by_row(counts: np.ndarray, positions: np.ndarray, indptr: np.ndarray) -> np.ndarray:
        # `indptr` is cumulative and only read. Cells are visited ascending, so each row's
        # cells ascend, as `_counting_sort_group` leaves them.
        write_pos = indptr[:-1].copy()
        total = positions.shape[0]
        cells = np.empty(total, dtype=np.int32)
        # mark[i] counts the cells whose first placement would be i, so a running sum over
        # placements gives each one's cell without a branch per cell; uint8 holds runs of up
        # to 254 zero-count cells, and a longer run falls back to the walk over cells.
        mark = np.zeros(total, dtype=np.uint8)
        fits = True
        s = 0
        for j in range(counts.shape[0]):
            if s == total:
                break
            fits &= mark[s] != 255
            mark[s] += 1
            s += counts[j]
        if fits:
            j = -1
            for i in range(total):
                j += mark[i]
                r = positions[i]
                cells[write_pos[r]] = j
                write_pos[r] += 1
            return cells
        i = 0
        for j in range(counts.shape[0]):
            for _ in range(counts[j]):
                r = positions[i]
                cells[write_pos[r]] = j
                write_pos[r] += 1
                i += 1
        return cells

    @njit(inline="always")
    def _mulhi64(a, b):
        m = np.uint64(0xFFFFFFFF)
        a0, a1 = a & m, a >> np.uint64(32)
        b0, b1 = b & m, b >> np.uint64(32)
        t = a1 * b0 + ((a0 * b0) >> np.uint64(32))
        w1 = (t & m) + a0 * b1
        return a1 * b1 + (t >> np.uint64(32)) + (w1 >> np.uint64(32))

    @njit(inline="always")
    def _lcg(hi, lo, mult_hi, mult_lo, inc_hi, inc_lo):
        # (hi, lo) * mult + inc mod 2**128
        t_lo = lo * mult_lo
        n_lo = t_lo + inc_lo
        n_hi = _mulhi64(lo, mult_lo) + lo * mult_hi + hi * mult_lo + inc_hi
        return n_hi + (np.uint64(1) if n_lo < t_lo else np.uint64(0)), n_lo

    @njit(inline="always")
    def _xsl_rr(hi, lo):
        xs = hi ^ lo
        rot = hi >> np.uint64(58)
        return (xs >> rot) | (xs << ((np.uint64(64) - rot) & np.uint64(63)))

    @njit(inline="always")
    def _offer(x, rng_excl, threshold, out, row_counts, i):
        # Lemire on one uint32: write it at i and return i + 1, or reject and return i.
        m = x * rng_excl
        if (m & np.uint64(0xFFFFFFFF)) >= threshold:
            v = np.int64(m >> np.uint64(32))
            out[i] = v
            row_counts[v + 1] += 1
            return i + 1
        return i

    @njit(cache=True, nogil=True)
    def _pcg64_bounded(state: np.ndarray, B: int, out: np.ndarray, row_counts: np.ndarray) -> None:
        """numpy's `Generator.integers(0, B, out.size)` on a PCG64, for 2 <= B < 2**31, into
        `out`, counting how often each value v was drawn at `row_counts[v + 1]` (zeroed, B + 1).

        `state` is (state high, state low, inc high, inc low, has_uint32, uinteger) as
        uint64, advanced in place: numpy's 128-bit LCG step and XSL-RR output, its
        buffered `next_uint32` and its Lemire rejection, all integer arithmetic. The LCG
        runs as two interleaved chains of two steps each; the stream is numpy's.
        """
        hi, lo, inc_hi, inc_lo, has, buf = state[:6]
        mult_hi = np.uint64(2549297995355413924)
        mult_lo = np.uint64(4865540595714422341)
        m32 = np.uint64(0xFFFFFFFF)
        rng_excl = np.uint64(B)
        threshold = (m32 - (rng_excl - np.uint64(1))) % rng_excl
        n = out.shape[0]
        i = 0
        if has and n > 0:
            has = np.uint64(0)
            i = _offer(buf, rng_excl, threshold, out, row_counts, 0)
        if i < n:
            # Two steps at once: s -> mult2 * s + inc2, mult2 = mult**2, inc2 = inc * (mult + 1).
            zero = np.uint64(0)
            mult2_hi, mult2_lo = _lcg(mult_hi, mult_lo, mult_hi, mult_lo, zero, zero)
            inc2_hi, inc2_lo = _lcg(inc_hi, inc_lo, mult_hi, mult_lo, inc_hi, inc_lo)
            a_hi, a_lo = _lcg(hi, lo, mult_hi, mult_lo, inc_hi, inc_lo)
            b_hi, b_lo = _lcg(a_hi, a_lo, mult_hi, mult_lo, inc_hi, inc_lo)
            while True:
                hi, lo = a_hi, a_lo
                v = _xsl_rr(hi, lo)
                buf = v >> np.uint64(32)
                i = _offer(v & m32, rng_excl, threshold, out, row_counts, i)
                if i == n:
                    has = np.uint64(1)
                    break
                i = _offer(buf, rng_excl, threshold, out, row_counts, i)
                if i == n:
                    break
                hi, lo = b_hi, b_lo
                v = _xsl_rr(hi, lo)
                buf = v >> np.uint64(32)
                i = _offer(v & m32, rng_excl, threshold, out, row_counts, i)
                if i == n:
                    has = np.uint64(1)
                    break
                i = _offer(buf, rng_excl, threshold, out, row_counts, i)
                if i == n:
                    break
                a_hi, a_lo = _lcg(a_hi, a_lo, mult2_hi, mult2_lo, inc2_hi, inc2_lo)
                b_hi, b_lo = _lcg(b_hi, b_lo, mult2_hi, mult2_lo, inc2_hi, inc2_lo)
        state[0], state[1], state[4], state[5] = hi, lo, has, buf

    @njit(inline="always")
    def _inverts(p, n):
        # The cells numpy's `random_binomial` draws by `random_binomial_inversion`.
        return n > 0 and p > 0.0 and p <= 0.5 and p * n <= 30.0

    @njit(inline="always")
    def _inversion_setup(p, n):
        """numpy's inversion set-up: q, the first term and a walk bound never above numpy's.

        numpy's bound can move by rounding (fused multiply-adds), so the bound here is taken
        1e-9 (relative) lower; a walk past it is not trusted (`_inversion_step`)."""
        q = 1.0 - p
        np_ = n * p
        b = np_ + 10.0 * math.sqrt(np_ * q + 1)
        return q, math.exp(n * math.log1p(-p)), min(n, int(b - 1e-9 * (b + 1.0)))

    @njit(inline="always")
    def _inversion_step(U, px, X, p, q, n, bound):
        """One step of numpy's inversion walk. The last value is 0 to go on, 1 when X is the
        draw, 2 when the draw cannot be trusted to match numpy's: U within 1e-9 of the cut,
        or a walk past its bound."""
        if abs(U - px) <= 1e-9:
            return U, px, X, 2
        if not (U > px):
            return U, px, X, 1
        X += 1
        if X > bound:
            return U, px, X, 2
        U -= px
        px = ((n - X + 1) * p * px) / (X * q)
        return U, px, X, 0

    @njit(cache=True, nogil=True)
    def _stage(binomial, next_double, bitgen, state, p, B, work, j, M, Q):
        """Stage the inversion cells from cell j on, in cell order, as rows of Q until it is
        full: uniform, first term, p, q, walk bound and cell, each cell taking its
        `next_double(state)` here; every other cell met on the way is drawn into M as it
        comes, so the stream stays in cell order. The row after the last staged one is an
        idle cell (cell n, which ends at 0 on its first step). Returns
        `(next cell, sum of the cells drawn into M, cells staged)`."""
        n = p.shape[0]
        k = 0
        drawn = 0
        while j < n and k < Q.shape[0] - 1:
            pj = p[j]
            if _inverts(pj, B):
                q, px, bound = _inversion_setup(pj, B)
                Q[k, 0] = next_double(state)
                Q[k, 1] = px
                Q[k, 2] = pj
                Q[k, 3] = q
                Q[k, 4] = bound
                Q[k, 5] = j
                k += 1
            else:
                m = binomial(bitgen, pj, B, work.ctypes)
                M[j] = m
                drawn += m
            j += 1
        Q[k, 0], Q[k, 1], Q[k, 2], Q[k, 3], Q[k, 4], Q[k, 5] = 0.0, 1.0, 0.0, 1.0, 0.0, n
        return j, drawn, k

    @njit(cache=True, nogil=True)
    def _walk(B, n, M, Q, qn):
        """numpy's inversion walk for the qn cells staged in Q, in four lanes so their
        divisions overlap, a lane taking the next staged cell as soon as its own ends (the
        idle row once none is left). Writes each draw to M and returns their sum, or -2 at
        once when a draw could differ from numpy's."""
        total = 0
        Ua, xa, pa, qa = Q[0, 0], Q[0, 1], Q[0, 2], Q[0, 3]
        Xa, ba, ia = 0, np.int64(Q[0, 4]), np.int64(Q[0, 5])
        qr = 1 if qn > 0 else 0
        Ub, xb, pb, qb = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
        Xb, bb, ib = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
        qr += 1 if qr < qn else 0
        Uc, xc, pc, qc = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
        Xc, bc, ic = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
        qr += 1 if qr < qn else 0
        Ud, xd, pd, qd = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
        Xd, bd, id_ = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
        qr += 1 if qr < qn else 0
        while ia < n or ib < n or ic < n or id_ < n:
            Ua, xa, Xa, sa = _inversion_step(Ua, xa, Xa, pa, qa, B, ba)
            Ub, xb, Xb, sb = _inversion_step(Ub, xb, Xb, pb, qb, B, bb)
            Uc, xc, Xc, sc = _inversion_step(Uc, xc, Xc, pc, qc, B, bc)
            Ud, xd, Xd, sd = _inversion_step(Ud, xd, Xd, pd, qd, B, bd)
            if sa == 2 or sb == 2 or sc == 2 or sd == 2:
                return -2
            # An ended lane records its draw (the idle cell writes 0 to M[n]) and takes row qr.
            if sa != 0:
                M[ia] = Xa
                total += Xa
                Ua, xa, pa, qa = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
                Xa, ba, ia = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
                qr += 1 if qr < qn else 0
            if sb != 0:
                M[ib] = Xb
                total += Xb
                Ub, xb, pb, qb = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
                Xb, bb, ib = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
                qr += 1 if qr < qn else 0
            if sc != 0:
                M[ic] = Xc
                total += Xc
                Uc, xc, pc, qc = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
                Xc, bc, ic = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
                qr += 1 if qr < qn else 0
            if sd != 0:
                M[id_] = Xd
                total += Xd
                Ud, xd, pd, qd = Q[qr, 0], Q[qr, 1], Q[qr, 2], Q[qr, 3]
                Xd, bd, id_ = 0, np.int64(Q[qr, 4]), np.int64(Q[qr, 5])
                qr += 1 if qr < qn else 0
        return total

    @njit(cache=True, nogil=True)
    def _binomial_int32(
        binomial, next_double, bitgen: int, state: int, p: np.ndarray, B: int, work: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """`Generator.binomial(B, p)` as int32 and its sum, drawing what numpy would in its order.

        A cell numpy draws by inversion takes one `next_double(state)` and numpy's walk: a
        block of such cells is staged in cell order (`_stage`), then walked (`_walk`). Every
        other cell is one `binomial(bitgen, p[j], B, work)` call, made while staging. Returns
        `(empty, -1)` having drawn nothing when a p is NaN or outside [0, 1], and
        `(partial, -2)` having drawn, when a draw could differ from numpy's by rounding: the
        caller restores the generator and lets numpy draw.
        """
        n = p.shape[0]
        for j in range(n):
            if not (p[j] >= 0.0 and p[j] <= 1.0):
                return np.empty(0, dtype=np.int32), -1
        M = np.empty(n + 1, dtype=np.int32)  # M[n] takes the idle cell's draws
        Q = np.empty((257, 6))
        total = 0
        j = 0
        while j < n:
            j, drawn, qn = _stage(binomial, next_double, bitgen, state, p, B, work, j, M, Q)
            walked = _walk(B, n, M, Q, qn)
            if walked == -2:
                return M[:n], -2
            total += drawn + walked
        return M[:n], total

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False


def _group_by_position_numpy(
    cell_ids: np.ndarray, positions: np.ndarray, B: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Stability is not needed: downstream consumers only ever sum over each
    # bucket's cells (order-invariant), so the default (unstable, much
    # faster) sort algorithm is used rather than "stable" (mergesort).
    order = np.argsort(positions)
    sorted_cells = cell_ids[order]
    sorted_positions = positions[order]
    counts = np.bincount(sorted_positions, minlength=B)
    boundaries = np.cumsum(counts)
    starts = boundaries - counts
    return sorted_cells, starts, boundaries


def _fast_placements(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The fast sampler's draws before grouping: each cell's count, then its positions.

    `positions` lists cell 0's `M[0]` positions, then cell 1's, and so on.
    """
    M = rng.binomial(B, fitted_probabilities)
    total = int(M.sum())
    if total == 0:
        return M, np.empty(0, dtype=np.int64)
    return M, rng.integers(0, B, size=total)


def crt_placements(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator, n_trt: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """`crt_index_sampler`'s draws before grouping, with numba.

    Returns `(counts, positions, indptr)`: cell c is placed `counts[c]` times, its
    resamples listed in `positions` cell by cell, ascending cells first; resample b holds
    `indptr[b + 1] - indptr[b]` placements. `_group_by_row(counts, positions, indptr)`
    lists resample b's int32 cells at `[indptr[b], indptr[b + 1])`, in the order
    `crt_index_sampler` lists them. Draws as `crt_index_sampler` would, exact or fast.
    Returns None, having drawn nothing, without numba, or for B or the cell count past
    int32.
    """
    if not _HAVE_NUMBA or B >= 2**31 or fitted_probabilities.size >= 2**31:
        return None
    if _uses_exact_sampler(n_trt, fitted_probabilities.size):
        cell_ids, positions = _exact_placements(fitted_probabilities, B, rng)
        M = np.bincount(cell_ids, minlength=fitted_probabilities.size).astype(np.int32)
        indptr = np.zeros(max(B, 0) + 1, dtype=np.int32 if positions.size < 2**31 else np.int64)
        np.cumsum(np.bincount(positions, minlength=max(B, 0)), out=indptr[1:])
        return M, positions.astype(np.uint16 if B <= 2**16 else np.int32), indptr
    M, total = _binomial_counts(rng, B, fitted_probabilities)
    positions, indptr = _positions(rng, B, total)
    np.cumsum(indptr, out=indptr)
    return M, positions, indptr


_RANDOM_BINOMIAL = None  # numpy's compiled `random_binomial`, or False once found unusable


def _draw_binomial_int32(
    binomial, rng: np.random.Generator, B: int, p: np.ndarray
) -> tuple[np.ndarray, int]:
    bitgen = rng.bit_generator
    c = bitgen.ctypes
    with bitgen.lock:
        saved = bitgen.state
        M, total = _binomial_int32(
            binomial, c.next_double, c.bit_generator.value, c.state_address, p, B, np.zeros(32)
        )
        if total == -2:
            bitgen.state = saved
    return M, total


def _load_random_binomial():
    """numpy's own `random_binomial` through ctypes, if it is exported and reproduces
    `Generator.binomial` (values and generator state) on a fixed case; else None."""
    try:
        import ctypes

        address = ctypes.cast(
            ctypes.CDLL(np.random._generator.__file__).random_binomial, ctypes.c_void_p
        ).value
        proto = ctypes.CFUNCTYPE(
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, ctypes.c_void_p
        )
        binomial = proto(address)
        # Inversion and BTPE on both sides of 0.5, 0 and 1, repeats next to changes.
        p = np.array(
            [1e-4, 0.003, 0.003, 0.02, 0.2, 0.2, 0.5, 0.7, 0.997, 0.0, 1.0, 0.04, 0.996] * 8
        )
        for B in (5498, 37, 1):
            expected, got = np.random.default_rng(B), np.random.default_rng(B)
            M, total = _draw_binomial_int32(binomial, got, B, p)
            want = expected.binomial(B, p)
            if not (np.array_equal(M, want) and total == want.sum()):
                return None
            if expected.bit_generator.state != got.bit_generator.state:
                return None
        return binomial
    except Exception:
        return None


def _binomial_counts(rng: np.random.Generator, B: int, p: np.ndarray) -> tuple[np.ndarray, int]:
    """`rng.binomial(B, p)` for 1-D `p` and its sum, leaving `rng` in the same state;
    drawn in one jitted pass through numpy's compiled function when it checks out."""
    global _RANDOM_BINOMIAL
    if _RANDOM_BINOMIAL is None:
        _RANDOM_BINOMIAL = _load_random_binomial() or False
    if _RANDOM_BINOMIAL and p.ndim == 1 and B >= 0:
        M, total = _draw_binomial_int32(
            _RANDOM_BINOMIAL, rng, B, np.ascontiguousarray(p, dtype=np.float64)
        )
        if total >= 0:
            return M, total
    # Also where a p is invalid (numpy raises, having drawn nothing) or a draw came too near a
    # rounding cut (the generator was restored).
    M = rng.binomial(B, p)
    return M, int(M.sum())


def _positions(rng: np.random.Generator, B: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """`rng.integers(0, B, size=n)` as uint16 for B <= 2**16 (int32 otherwise), leaving `rng` in
    the same state (numba, B < 2**31), and how often each value v was drawn, at v + 1 of a
    length B + 1 array, int32 for n < 2**31 (int64 otherwise)."""
    bitgen = rng.bit_generator
    row_counts = np.zeros(B + 1, dtype=np.int32 if n < 2**31 else np.int64)
    if type(bitgen) is not np.random.PCG64 or B < 2:
        out = rng.integers(0, B, size=n, dtype=np.int32)
        row_counts[1:] = np.bincount(out, minlength=B)
        return out, row_counts
    out = np.empty(n, dtype=np.uint16 if B <= 2**16 else np.int32)
    with bitgen.lock:
        s = bitgen.state
        low = (1 << 64) - 1
        state = np.array(
            [
                s["state"]["state"] >> 64,
                s["state"]["state"] & low,
                s["state"]["inc"] >> 64,
                s["state"]["inc"] & low,
                s["has_uint32"],
                s["uinteger"],
            ],
            dtype=np.uint64,
        )
        _pcg64_bounded(state, B, out, row_counts)
        s["state"]["state"] = (int(state[0]) << 64) | int(state[1])
        s["has_uint32"], s["uinteger"] = int(state[4]), int(state[5])
        bitgen.state = s
    return out, row_counts


def crt_index_sampler_fast(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Returns a length-B list of 0-based integer arrays: synthetic_idxs[b] holds
    the cells treated in synthetic draw b, and may list a cell more than once.
    See the module docstring for the sparse-generation strategy (O(B * n_trt)
    rather than O(B * n_cells)) and for when that repeat matters."""
    n_cells = fitted_probabilities.size
    M, positions = _fast_placements(fitted_probabilities, B, rng)
    total = positions.size
    if total == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(B)]

    cell_ids = np.repeat(np.arange(n_cells, dtype=np.int64), M)
    # No de-duplication of (cell, position) pairs: a collision (the same cell
    # landing on the same slot twice via this with-replacement approximation
    # to WOR) is already rare given M_j << B in practice (see module
    # docstring), and an exact global de-dup via np.unique on the combined
    # (cell, position) key is the dominant cost at real dataset scale for a
    # negligible correctness gain -- skip it.

    if _HAVE_NUMBA:
        sorted_cells, starts, boundaries = _counting_sort_group(
            cell_ids, positions.astype(np.int64), B
        )
    else:
        sorted_cells, starts, boundaries = _group_by_position_numpy(cell_ids, positions, B)

    return [sorted_cells[starts[b] : boundaries[b]] for b in range(B)]


def crt_index_sampler_exact(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """`crt_index_sampler_fast` without its approximation, for large probabilities.

    Same return shape: a length-B list of 0-based cell-index arrays, each
    ascending. Cell j is in each draw independently with probability
    `fitted_probabilities[j]`, which is the law of R's binomial count plus
    without-replacement placement, and no cell is ever listed twice in a draw.
    Work stays proportional to the number of inclusions: each cell's draw
    positions are the partial sums of geometric gaps.

    For the NT-cells control group, where a target is a large share of its
    combined cells. See docs/design.md, "The CRT against the NT cells".
    """
    if B <= 0:
        return []
    cell_ids, positions = _exact_placements(fitted_probabilities, B, rng)
    if cell_ids.size == 0:
        return [np.empty(0, dtype=np.int64) for _ in range(B)]
    # Input ordered by cell, so the counting sort leaves each draw ascending.
    if _HAVE_NUMBA:
        sorted_cells, starts, boundaries = _counting_sort_group(cell_ids, positions, B)
    else:
        order = np.argsort(positions, kind="stable")
        sorted_cells = cell_ids[order]
        counts = np.bincount(positions, minlength=B)
        boundaries = np.cumsum(counts)
        starts = boundaries - counts
    return [sorted_cells[starts[b] : boundaries[b]] for b in range(B)]


def _exact_placements(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """`crt_index_sampler_exact`'s draws before grouping: `(cell_ids, positions)`, int64.

    One entry per inclusion, ordered by cell; a cell's positions ascend.
    """
    p = np.clip(np.asarray(fitted_probabilities, dtype=float), 0.0, 1.0)
    if B <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    live = np.flatnonzero(p > 0)
    cells_out: list[np.ndarray] = []
    draws_out: list[np.ndarray] = []
    # Every cell starts before draw 0, then walks forward until it passes B - 1.
    cursor = np.full(live.size, -1, dtype=np.int64)

    def walk(todo: np.ndarray) -> None:
        pj = p[live[todo]]
        mean = B * pj
        n_gaps = np.ceil(mean + 6.0 * np.sqrt(mean * (1.0 - pj)) + 10.0).astype(np.int64)
        owner = np.repeat(todo, n_gaps)
        # Capped at B + 1, which already overshoots from the -1 start.
        gaps = np.minimum(rng.geometric(np.repeat(pj, n_gaps)), B + 1)
        ends = np.cumsum(n_gaps)
        steps = np.cumsum(gaps)
        steps -= np.repeat(steps[ends - n_gaps] - gaps[ends - n_gaps], n_gaps)
        position = np.repeat(cursor[todo], n_gaps) + steps
        keep = position < B
        cells_out.append(live[owner[keep]])
        draws_out.append(position[keep])
        cursor[todo] = position[ends - 1]

    # The first pass in blocks of cells, to bound the gap arrays; consecutive
    # blocks consume the stream exactly as one call would.
    first = np.ceil(B * p[live] + 6.0 * np.sqrt(B * p[live] * (1.0 - p[live])) + 10.0)
    bounds = np.searchsorted(
        np.cumsum(first), np.arange(1, 1 + int(first.sum() // _GAPS_PER_BLOCK)) * _GAPS_PER_BLOCK
    )
    for block in np.split(np.arange(live.size), bounds):
        if block.size:
            walk(block)
    todo = np.flatnonzero(cursor < B)
    passes = 1
    while todo.size:
        walk(todo)
        todo = todo[cursor[todo] < B]
        passes += 1

    cell_ids = np.concatenate(cells_out) if cells_out else np.empty(0, dtype=np.int64)
    positions = np.concatenate(draws_out) if draws_out else np.empty(0, dtype=np.int64)
    # The first pass leaves cells ascending; only later passes can disorder them.
    if passes > 1 and cell_ids.size:
        order = np.argsort(cell_ids, kind="stable")
        cell_ids, positions = cell_ids[order], positions[order]
    return cell_ids, positions


# A target above this share of its cells gets the exact sampler: the fast one
# repeats about half the share of its listings. See docs/design.md, "The CRT
# sampler draws with replacement".
EXACT_SAMPLER_ABOVE_SHARE = 2e-3

# Geometric gaps drawn per block of cells in the exact sampler's first pass.
_GAPS_PER_BLOCK = 4_000_000


def _uses_exact_sampler(n_trt: int, n_cells: int) -> bool:
    return n_trt > EXACT_SAMPLER_ABOVE_SHARE * n_cells


def crt_index_sampler(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator, n_trt: int
) -> list[np.ndarray]:
    """The CRT draw for a target with `n_trt` treated cells among `fitted_probabilities`.

    `crt_index_sampler_exact` when the target is more than
    `EXACT_SAMPLER_ABOVE_SHARE` of the cells, `crt_index_sampler_fast`
    otherwise. The choice depends only on the two counts, never on fitted
    values, so it cannot change with how a run is chunked.
    """
    if _uses_exact_sampler(n_trt, fitted_probabilities.size):
        return crt_index_sampler_exact(fitted_probabilities, B, rng)
    return crt_index_sampler_fast(fitted_probabilities, B, rng)


def crt_index_sampler_naive(
    fitted_probabilities: np.ndarray, B: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Reference implementation used only for cross-checking (see
    test_crt_sampler.py): draws the full (B, n_cells) boolean matrix in one
    shot rather than chunking it -- simpler, but O(B * n_cells) memory, so
    not suitable at real dataset scale."""
    n_cells = fitted_probabilities.size
    draws = rng.random((B, n_cells)) < fitted_probabilities[None, :]
    return [np.flatnonzero(draws[b]) for b in range(B)]
