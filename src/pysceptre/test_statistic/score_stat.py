"""Port of `compute_observed_full_statistic_v2` / `compute_null_full_statistics`
(low_level_full_test.cpp): the O(n_trt)-per-resample score-type test statistic
that lets sceptre evaluate B resampled treatment assignments without
refitting a GLM for each one.

  top         = sum_{i in trt} a[i]
  lower_left  = sum_{i in trt} w[i]
  lower_right = sum_k ( sum_{i in trt} D[k, i] )^2
  z = top / sqrt(lower_left - lower_right)

All indices here are 0-based (unlike the R/C++ source, which is 1-based).

`compute_null_full_statistics` computes this for every one of the B
(ragged-length) synthetic index sets. A direct port would loop over B in
Python, but at real scale (B up to ~5,498, called once per (gene, target)
pair, ~34,886 pairs) that loop dominates runtime -- this instead flattens
the B ragged arrays into one long array plus a per-element "which resample"
label, and computes all B sums at once via `np.bincount` (segment sums),
which does the O(B)-scale work in C rather than a Python loop (the segment
sums themselves use `np.add.reduceat`; see `_segment_sums`). The
flattening (`flatten_synthetic_idxs`) only depends on the target's
synthetic draws, not the gene, so callers that reuse the same
`synthetic_idxs` across many genes (see pipeline/discovery.py) should
flatten once and reuse the result via `compute_null_full_statistics_flat`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import numpy as np
from scipy import sparse

from ..crt.permutations import draws_for_target
from .fold_change import estimate_log_fold_change

try:
    from numba import njit
    from numba.typed import List

    @njit(cache=True, nogil=True)
    def _cell_order(counts, positions, lo, hi):
        """Resamples `[lo, hi)` by cell, from the sampler's placements: `(cel, rows)`.

        Cell `c` holds `counts[c]` placements, their resamples listed in `positions` cell by
        cell. Each placement in `[lo, hi)` gives one entry: its cell `cel[j]` and its resample
        `rows[j]` (relative to `lo`), in placement order, so `cel` is ascending.
        """
        n = counts.shape[0]
        total = positions.shape[0]
        # mark[i]: how many cells start at placement i, so their running sum is i's cell + 1.
        # The placements are then walked flat, with no loop whose length depends on a count.
        mark = np.zeros(total + 1, dtype=np.int32)
        off = 0
        for c in range(n):
            mark[off] += 1
            off += counts[c]
        cel = np.empty(total + 1, dtype=np.int32)
        rows = np.empty(total + 1, dtype=np.int32)
        span = np.uint64(hi - lo)
        k = 0
        cell = -1
        for i in range(total):
            cell += mark[i]
            r = np.int64(positions[i]) - lo
            keep = np.uint64(r) < span
            # Written whatever it is, kept only when inside: no branch per placement.
            rows[k] = r
            cel[k] = cell
            k += keep
        # Copied when mostly unused, so the memo does not hold the whole scratch.
        if 2 * k < total:
            return cel[:k].copy(), rows[:k].copy()
        return cel[:k], rows[:k]

    @njit(cache=True, nogil=True)
    def _cell_order_segment_sums(cel, rows, n_rows, stacked):
        """Each row's sum of `stacked`'s rows for its cells, reading `stacked` in cell order.

        A row starts at 0.0 and adds its cells in ascending order, a cell listed twice
        added twice in a row: the order scipy's `csr_matvecs` adds an ascending row in.
        """
        m = stacked.shape[1]
        out = np.zeros((n_rows, m))
        # One flat walk over the placements, with no loop whose length is a cell's count.
        for j in range(cel.size):
            c = cel[j]
            r = rows[j]
            for k in range(m):
                out[r, k] += stacked[c, k]
        return out

    @njit(cache=True, nogil=True)
    def _cell_order_bound_sums_many(cel, rows, n_rows, stacked, h, block):
        """Several targets' `_cell_order_segment_sums` of `[stacked[:, 0], stacked[:, 1], h]`, `(m, n_rows, 3)`.

        `cel` and `rows` hold one target's arrays each. `stacked` is read
        `block` cells at a time, each block serving every target before the next, so
        each row still adds its cells in ascending order, and columns 0 and 1 equal
        the 13-column sums' bits. Rows past a target's own count stay 0.0.
        """
        m = len(cel)
        out = np.zeros((m, n_rows, 3))
        at = np.zeros(m, dtype=np.int64)
        for c0 in range(0, stacked.shape[0], block):
            c1 = c0 + block
            for t in range(m):
                ce = cel[t]
                rw = rows[t]
                o = out[t]
                j = at[t]
                n = ce.size
                while j < n and ce[j] < c1:
                    c = ce[j]
                    r = rw[j]
                    o[r, 0] += stacked[c, 0]
                    o[r, 1] += stacked[c, 1]
                    o[r, 2] += h[c]
                    j += 1
                at[t] = j
        return out

    @njit(cache=True, nogil=True)
    def _pairwise_block(x, lo, n):
        """`_pairwise_sum` of at most 128 values: numpy's eight accumulators."""
        if n < 8:
            res = 0.0
            for i in range(lo, lo + n):
                res += x[i]
            return res
        r0, r1, r2, r3 = x[lo], x[lo + 1], x[lo + 2], x[lo + 3]
        r4, r5, r6, r7 = x[lo + 4], x[lo + 5], x[lo + 6], x[lo + 7]
        i = lo + 8
        stop = lo + n - n % 8
        while i < stop:
            r0 += x[i]
            r1 += x[i + 1]
            r2 += x[i + 2]
            r3 += x[i + 3]
            r4 += x[i + 4]
            r5 += x[i + 5]
            r6 += x[i + 6]
            r7 += x[i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < lo + n:
            res += x[i]
            i += 1
        return res

    @njit(cache=True, nogil=True)
    def _pairwise_sum(x, lo, n):
        """`x[lo:lo + n].sum()` as numpy adds a contiguous float64 array, to the bit.

        numpy halves a span of more than 128 values (the first half rounded down to a
        multiple of 8) and adds the halves' sums, walked here with a stack, not by
        recursion: docs/design.md, "Stage-1 counts from bounds".
        """
        if n <= 128:
            return _pairwise_block(x, lo, n)
        # Spans pushed, their state (0 new, 1 left half done, 2 both) and finished sums.
        span_lo = np.empty(64, dtype=np.int64)
        span_n = np.empty(64, dtype=np.int64)
        state = np.zeros(64, dtype=np.int64)
        done = np.empty(64)
        span_lo[0], span_n[0] = lo, n
        sp, dp = 1, 0
        while sp:
            t = sp - 1
            a, m = span_lo[t], span_n[t]
            if m <= 128:
                done[dp] = _pairwise_block(x, a, m)
                dp += 1
                sp -= 1
                continue
            m2 = m // 2
            m2 -= m2 % 8
            if state[t] < 2:
                state[t] += 1
                span_lo[sp] = a if state[t] == 1 else a + m2
                span_n[sp] = m2 if state[t] == 1 else m - m2
                state[sp] = 0
                sp += 1
            else:
                dp -= 1
                done[dp - 1] = done[dp - 1] + done[dp]
                sp -= 1
        return done[0]

    @njit(cache=True, nogil=True, error_model="numpy")
    def _observed_many(y, mu, stacked, cells, offsets):
        """Per target, `(sum y, sum mu, sum (y - fc mu)^2, z_orig)` over its treated cells.

        Target t's cells are `cells[offsets[t]:offsets[t + 1]]`. The bits of
        `estimate_log_fold_change`'s sums and of `compute_observed_full_statistic`:
        numpy's pairwise sums of the gathered values, and `D[:, idx].sum(axis=1)`
        added cell by cell.
        """
        m = offsets.size - 1
        p = stacked.shape[1]
        out = np.empty((m, 4))
        sq = np.empty(p - 2)
        for t in range(m):
            idx = cells[offsets[t] : offsets[t + 1]]
            n = idx.size
            g = np.empty((4, n))
            for i in range(n):
                c = idx[i]
                g[0, i] = y[c]
                g[1, i] = mu[c]
                g[2, i] = stacked[c, 0]
                g[3, i] = stacked[c, 1]
            sy = _pairwise_sum(g[0], 0, n)
            sm = _pairwise_sum(g[1], 0, n)
            fc = sy / sm
            for i in range(n):
                r = g[0, i] - fc * g[1, i]
                g[0, i] = r * r
            for k in range(p - 2):
                s = 0.0
                for i in range(n):
                    s += stacked[idx[i], k + 2]
                sq[k] = s * s
            out[t, 0] = sy
            out[t, 1] = sm
            out[t, 2] = _pairwise_sum(g[0], 0, n)
            ll = _pairwise_sum(g[3], 0, n)
            out[t, 3] = _pairwise_sum(g[2], 0, n) / np.sqrt(ll - _pairwise_sum(sq, 0, p - 2))
        return out

    @njit(cache=True, nogil=True, error_model="numpy")
    def _bound_counts_many(sums, n_rows, z, cel, rows, stacked, margin):
        """Stage-1 counts from `_cell_order_bound_sums_many`'s sums, and the rows bounds leave open.

        `count[t]` is `(left, right)`: target t's resamples whose bounds put them
        strictly below or above `z[t]`. Every other row's sums of `stacked`, its
        cells added in the order of the full pass, go to `open_sums`, its target
        to `open_target`. docs/design.md, "Stage-1 counts from bounds".
        """
        m = len(cel)
        p = stacked.shape[1]
        count = np.zeros((m, 2), dtype=np.int64)
        open_target = np.empty(n_rows.sum(), dtype=np.int64)
        open_row = np.empty(n_rows.sum(), dtype=np.int64)
        n_open = 0
        for t in range(m):
            s = sums[t]
            zt = z[t]
            for r in range(n_rows[t]):
                top, ll, hb = s[r, 0], s[r, 1], s[r, 2]
                dl = ll - hb * hb * (1.0 + margin)
                small = abs(top) / np.sqrt(ll)
                big = abs(top) / np.sqrt(dl)
                zl = small if top >= 0 else -big
                zh = big if top >= 0 else -small
                if dl > 0 and zl > zt:
                    count[t, 1] += 1
                elif dl > 0 and zh < zt:
                    count[t, 0] += 1
                else:
                    open_target[n_open] = t
                    open_row[n_open] = r
                    n_open += 1
        open_sums = np.zeros((n_open, p))
        slot = np.full(n_rows.max(), -1, dtype=np.int64)
        k0 = 0
        while k0 < n_open:
            t = open_target[k0]
            k1 = k0
            while k1 < n_open and open_target[k1] == t:
                slot[open_row[k1]] = k1
                k1 += 1
            ce, rw = cel[t], rows[t]
            for j in range(rw.size):
                o = slot[rw[j]]
                if o >= 0:
                    c = ce[j]
                    for k in range(p):
                        open_sums[o, k] += stacked[c, k]
            slot[open_row[k0:k1]] = -1
            k0 = k1
        return count, open_sums, open_target[:n_open]

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False


def compute_observed_full_statistic(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    trt_idxs: np.ndarray,
    trt_weights: np.ndarray | None = None,
) -> float:
    """The score statistic of the treated cells, or of the dose test's weighted cells.

    With `trt_weights` (one per treated cell; the dose test), the sums become
    `sum t a`, `sum t^2 w` and `sum_k (sum t D[k])^2`; weights all equal to 1
    give the unweighted statistic exactly. `docs/design.md`, "The dose test".
    """
    if trt_weights is None or np.all(trt_weights == 1.0):
        top = a[trt_idxs].sum()
        lower_left = w[trt_idxs].sum()
        lower_right = np.square(D[:, trt_idxs].sum(axis=1)).sum()
        return float(top / np.sqrt(lower_left - lower_right))
    t = np.asarray(trt_weights, dtype=np.float64)
    top = (a[trt_idxs] * t).sum()
    lower_left = (w[trt_idxs] * (t * t)).sum()
    lower_right = np.square((D[:, trt_idxs] * t).sum(axis=1)).sum()
    return float(top / np.sqrt(lower_left - lower_right))


def flatten_synthetic_idxs(synthetic_idxs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (flat_idxs, lengths, B): flat_idxs is the concatenation of all B
    ragged index arrays, and lengths[j] is how many entries resample j
    contributed. Segments are therefore *contiguous* in flat_idxs, which is
    what lets the statistic use `np.add.reduceat` (see
    `compute_null_full_statistics_flat`)."""
    B = len(synthetic_idxs)
    lengths = np.fromiter((len(idxs) for idxs in synthetic_idxs), dtype=np.int64, count=B)
    if lengths.sum() == 0:
        return np.empty(0, dtype=np.int64), lengths, B
    flat_idxs = np.concatenate(synthetic_idxs)
    return flat_idxs, lengths, B


def _segment_sums(values: np.ndarray, lengths: np.ndarray, B: int) -> np.ndarray:
    """Contiguous segment sums along the last axis, for 1-D or 2-D `values`.

    `np.add.reduceat` does all rows in one call, which matters because the
    2-D case is the dominant cost of this module (measured: 61.7 ms for one
    `np.bincount` per row of D versus 20.8 ms for a single `reduceat`, on a
    real-scale 5,498-draw batch).

    Empty segments need care: `reduceat` given a repeated offset returns the
    *element at that offset* rather than 0, so zero-length resamples would
    silently contribute a stray value. Such a draw is possible in principle
    (probability ~exp(-n_trt) per resample, so negligible for real targets
    but not impossible for tiny ones), so they are reduced among the nonempty
    segments and written back as exact zeros.
    """
    nonempty = lengths > 0
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    out = np.zeros(values.shape[:-1] + (B,), dtype=float)
    if not nonempty.any():
        return out
    out[..., nonempty] = np.add.reduceat(values, offsets[nonempty], axis=-1)
    return out


def draws_to_matrix(synthetic_idxs: list[np.ndarray], n_cells: int) -> sparse.csr_matrix:
    """The B resample index sets as a `(B, n_cells)` 0/1 CSR matrix.

    Row j holds resample j's treated cells, so this is precisely
    `(flat_idxs, lengths)` relabelled: the concatenation is the `indices`
    array and the cumulative lengths are the `indptr`. Nothing is copied that
    `flatten_synthetic_idxs` did not already copy.

    Built **once per target** and reused across every gene paired with it,
    where flattening used to be redone once per *pair*.
    """
    B = len(synthetic_idxs)
    lengths = np.fromiter((len(idxs) for idxs in synthetic_idxs), dtype=np.int64, count=B)
    indptr = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    indices = (
        np.concatenate(synthetic_idxs).astype(np.int64, copy=False)
        if B and lengths.sum()
        else np.empty(0, dtype=np.int64)
    )
    if indices.size and (indices.min() < 0 or indices.max() >= n_cells):
        # Fancy indexing would have wrapped a negative index to a cell at the
        # other end of the array and returned a plausible-looking number. A
        # malformed draw is a bug in whatever produced it, so it is refused
        # here rather than silently absorbed -- exactly this masked an
        # off-by-one in the R ground-truth dumper, which turned every 0 into
        # a -1 and went unnoticed because `a[-1]` is valid Python.
        raise ValueError(
            f"resample cell indices out of range for n_cells={n_cells}: "
            f"[{indices.min()}, {indices.max()}]"
        )
    return sparse.csr_matrix(
        (np.ones(indices.size), indices, indptr), shape=(B, n_cells), copy=False
    )


def prefix_matrix(
    perms: np.ndarray, lo: int, hi: int, n_trt: int, n_cells: int
) -> sparse.csr_matrix:
    """Rows `[lo, hi)` of `perms`, each cut to its first `n_trt` entries, as 0/1 CSR.

    The same matrix `draws_to_matrix(draws_for_target(perms[lo:hi], n_trt))`
    builds, entries in the same order, without a Python list of rows.
    """
    if n_trt > perms.shape[1]:
        raise ValueError(
            f"target needs {n_trt} cells but the shared draws hold only "
            f"{perms.shape[1]}; they are sized by the largest target, so this "
            "means the draws were built for a different target set"
        )
    indices = np.ascontiguousarray(perms[lo:hi, :n_trt]).ravel()
    if indices.size and (indices.min() < 0 or indices.max() >= n_cells):
        raise ValueError(
            f"resample cell indices out of range for n_cells={n_cells}: "
            f"[{indices.min()}, {indices.max()}]"
        )
    indptr = np.arange(hi - lo + 1, dtype=np.int64) * n_trt
    return sparse.csr_matrix(
        (np.ones(indices.size), indices, indptr), shape=(hi - lo, n_cells), copy=False
    )


class StagedDraws:
    """A target's resamples, materialized one stage at a time.

    The staged test asks for `[0, B1)` for every pair, and for `[B1, B1+B2)`
    and beyond only when a pair escalates. Building the whole draw matrix up
    front therefore does work that is usually thrown away: on a real
    permutation run, **33,621 of 34,886 pairs stopped at stage 1** and 8
    reached stage 3, yet every target had all 30,497 rows materialized.

    Slices are memoized, so the cost is paid once per target per stage
    actually reached rather than once per pair -- a target's draws are shared
    by every gene paired with it.

    Subclasses differ only in where the indices come from. The CRT holds its
    own per-target draws; permutations hold a reference into one array shared
    by every target, which is what makes them cheap to keep unmaterialized.
    """

    __slots__ = ("n_cells", "n_draws", "_cache")

    def __init__(self, n_cells: int, n_draws: int):
        self.n_cells = n_cells
        self.n_draws = n_draws
        self._cache: dict[tuple[int, int], sparse.csr_matrix] = {}

    def _index_arrays(self, lo: int, hi: int) -> list[np.ndarray]:
        raise NotImplementedError

    def _matrix(self, lo: int, hi: int) -> sparse.csr_matrix:
        return draws_to_matrix(self._index_arrays(lo, hi), self.n_cells)

    def slice(self, lo: int, hi: int) -> sparse.csr_matrix:
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if hi <= lo:
            return sparse.csr_matrix((0, self.n_cells))
        key = (lo, hi)
        hit = self._cache.get(key)
        if hit is None:
            hit = self._matrix(lo, hi)
            self._cache[key] = hit
        return hit

    def null_statistics(self, stacked: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """`compute_null_statistics_from_draws` on resamples `[lo, hi)`."""
        return compute_null_statistics_from_draws(stacked, self.slice(lo, hi))


class ListDraws(StagedDraws):
    """CRT draws: a list of ragged index arrays, one per resample.

    Lazy like the permutation source, though the saving is smaller. The CRT
    sampler produces every draw up front, so the index arrays exist whatever
    happens and only the CSR construction can be deferred -- but that is
    still most of the cost, because the stages beyond the first are rarely
    reached.

    Measured on 6,000 real pairs, fresh process per run, two runs each:

        eager   305.3 s, 305.3 s   peak 5.78 GB, 5.83 GB
        lazy    275.7 s, 274.2 s   peak 5.79 GB, 5.88 GB

    1.11x faster at indistinguishable memory. An earlier reading claimed
    deferral cost 2.2 GB here; that was an artefact of comparing two
    configurations inside one process, where `ru_maxrss` reports a
    process-lifetime high-water mark and whichever ran second inherited the
    first's peak. Measure variants in separate processes.
    """

    __slots__ = ("_idxs",)

    def __init__(self, synthetic_idxs: list[np.ndarray], n_cells: int):
        super().__init__(n_cells, len(synthetic_idxs))
        self._idxs = synthetic_idxs

    def _index_arrays(self, lo: int, hi: int) -> list[np.ndarray]:
        return self._idxs[lo:hi]


class PlacementDraws(StagedDraws):
    """CRT draws as `crt_placements` returns them: counts, positions, row pointers.

    `slice(lo, hi)` returns the matrix `ListDraws` builds from `crt_index_sampler`'s list
    for the same generator, its indices a view of the cells grouped by resample, built
    on first use. `_idxs` builds that whole list, for callers that need it.
    """

    __slots__ = ("_counts", "_positions", "_indptr", "_grouped")

    def __init__(
        self,
        counts: np.ndarray,
        positions: np.ndarray,
        indptr: np.ndarray,
        n_cells: int,
        n_draws: int,
    ):
        if indptr.size != n_draws + 1:
            raise ValueError(f"placements hold {indptr.size - 1} draws but n_draws={n_draws}")
        if counts.size != n_cells:
            raise ValueError(f"placements count {counts.size} cells but n_cells={n_cells}")
        if positions.size != indptr[-1] or int(counts.sum()) != positions.size:
            raise ValueError("counts, positions and indptr do not hold the same placements")
        super().__init__(n_cells, n_draws)
        # Shared by every gene job reading the target: read-only, as in `FlatDraws`.
        for a in (counts, positions, indptr):
            a.flags.writeable = False
        self._counts = counts
        self._positions = positions
        self._indptr = indptr
        self._grouped = None

    @property
    def _cells(self) -> np.ndarray:
        cells = self._grouped
        if cells is None:
            from ..crt.sampler import _group_by_row

            cells = _group_by_row(self._counts, self._positions, self._indptr)
            cells.flags.writeable = False
            self._grouped = cells
        return cells

    def _matrix(self, lo: int, hi: int) -> sparse.csr_matrix:
        start, stop = self._indptr[lo], self._indptr[hi]
        return sparse.csr_matrix(
            (np.ones(stop - start), self._cells[start:stop], self._indptr[lo : hi + 1] - start),
            shape=(hi - lo, self.n_cells),
            copy=False,
        )

    def null_statistics(self, stacked: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """`compute_null_statistics_from_draws` on resamples `[lo, hi)`, bit for bit.

        With numba the sums read `stacked` in cell order from the stage's draws grouped
        by cell, built from the placements once per stage and memoized; without it,
        through `slice`. docs/design.md, "Null statistics in cell order".
        """
        if not _HAVE_NUMBA:
            return super().null_statistics(stacked, lo, hi)
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if hi <= lo:
            return np.empty(0)
        if self._indptr[hi] == self._indptr[lo]:
            return np.full(hi - lo, np.nan)
        key = ("cells", lo, hi)
        by_cell = self._cache.get(key)
        if by_cell is None:
            pending = self._cache.get(("pending", lo, hi))
            if pending is not None:
                # A failed or cancelled build falls through to building here.
                with contextlib.suppress(Exception):
                    pending.result()
                by_cell = self._cache.get(key)
            if by_cell is None:
                by_cell = self._build_cells(lo, hi)
        cel, rows = by_cell
        return statistics_from_segment_sums(_cell_order_segment_sums(cel, rows, hi - lo, stacked))

    def _build_cells(self, lo: int, hi: int):
        """Stage `[lo, hi)`'s draws grouped by cell, memoized; the first stored wins."""
        return self._cache.setdefault(
            ("cells", lo, hi), _cell_order(self._counts, self._positions, lo, hi)
        )

    def prebuild_cells(self, submit: Callable, lo: int, hi: int) -> None:
        """Build stage `[lo, hi)`'s by-cell arrays as `submit(fn, *args)`, an executor's submit.

        Does nothing without numba, for an empty stage, or once built or submitted.
        Until the build is done `cells_ready` is False, and `null_statistics` on that
        stage waits for it. docs/design.md, "Stage-1 cell order built once".
        """
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if not _HAVE_NUMBA or hi <= lo or self._indptr[hi] == self._indptr[lo]:
            return
        if ("cells", lo, hi) in self._cache or ("pending", lo, hi) in self._cache:
            return
        self._cache[("pending", lo, hi)] = submit(self._build_cells, lo, hi)

    def cells_ready(self, lo: int, hi: int) -> bool:
        """False while a `prebuild_cells` build of stage `[lo, hi)` is still running."""
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        pending = self._cache.get(("pending", lo, hi))
        return pending is None or pending.done()

    @property
    def _idxs(self) -> list[np.ndarray]:
        cells, ptr = self._cells.astype(np.int64), self._indptr
        return [cells[ptr[b] : ptr[b + 1]] for b in range(self.n_draws)]


# Cells of `stacked` a shared pass reads per block; docs/design.md, "One stage-1 pass per gene job".
_SWEEP_BLOCK = 4096


# Relative slack on H^2 for rounding in the sums; covers resamples of up to about 1e7 cells.
_BOUND_MARGIN = 1e-8


def _observed(y, mu, stacked, trt_idxs: list) -> list[tuple[float, float, float]]:
    """`(fold_change, se_fold_change, z_orig)` for each of `trt_idxs`, from `_observed_many`."""
    offsets = np.zeros(len(trt_idxs) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in trt_idxs], out=offsets[1:])
    obs = _observed_many(y, mu, stacked, np.concatenate(trt_idxs).astype(np.int64), offsets)
    got = []
    for sum_y, sum_mu, ss, z in obs:
        # `estimate_log_fold_change`'s last steps, on the same numpy scalars.
        fc = sum_y / sum_mu
        got.append((float(fc), float(np.sqrt(ss / sum_mu**2)), float(z)))
    return got


_OBSERVED_OK = None  # True once `_observed` reproduced numpy on fixed inputs


def _observed_ok() -> bool:
    """Whether `_observed` gives `estimate_log_fold_change` and
    `compute_observed_full_statistic` to the bit on fixed inputs, which holds while
    numpy keeps its order of summation. Checked once per process."""
    global _OBSERVED_OK
    if _OBSERVED_OK is None:
        rng = np.random.default_rng(0)
        n = 5000
        stacked = rng.standard_normal((n, 13)) * rng.lognormal(0.0, 2.0, (n, 1))
        # `w` large enough for a positive denominator, small enough that `lr`'s bits count.
        stacked[:, 1] = 3.0 * np.square(stacked[:, 2:]).sum(axis=1) + 1e-3
        y = np.floor(rng.exponential(3.0, n))
        mu = rng.gamma(2.0, 2.0, n) + 1e-3
        trt = [
            np.sort(rng.choice(n, k, replace=False))
            for k in (1, 7, 8, 9, 128, 129, 136, 1000, 4099)
        ]
        a, w, D = stacked[:, 0], stacked[:, 1], stacked[:, 2:].T
        want = [
            (*estimate_log_fold_change(y, mu, t), compute_observed_full_statistic(a, w, D, t))
            for t in trt
        ]
        _OBSERVED_OK = _observed(y, mu, stacked, trt) == want
    return _OBSERVED_OK


def placement_first_stage_many(
    draws: list,
    trt_idxs: list,
    y: np.ndarray,
    mu: np.ndarray,
    stacked: np.ndarray,
    h: np.ndarray,
    B: int,
    min_targets: int,
) -> list[tuple | None]:
    """Each target's observed statistics and first-stage counts, with `stacked` read once for all.

    For each of `draws` (with its treated cells in `trt_idxs`) whose first `B`
    resamples are placed and already grouped by cell, and whose `z_orig` is finite:
    `(fold_change, se_fold_change, z_orig, left, right, tie, n)`, the first three as
    `estimate_log_fold_change` and `compute_observed_full_statistic` give them, and of
    the stage's `n` null statistics, `left` with `z_orig >= null`, `right` with
    `z_orig <= null` and `tie` with both, as `compute_empirical_p_value` counts them.
    It neither builds nor waits for a grouping. Every other entry is None, and so is
    every entry without numba or when fewer than `min_targets` qualify. `h` is each
    cell's norm of `stacked[i, 2:]`. docs/design.md, "Stage-1 counts from bounds".
    """
    got: list[tuple | None] = [None] * len(draws)
    if not _HAVE_NUMBA:
        return got
    picked, n_rows, by_cell = [], [], []
    for i, d in enumerate(draws):
        if type(d) is not PlacementDraws:
            continue
        b = min(int(B), d.n_draws)
        if b <= 0 or d._indptr[b] == d._indptr[0]:
            continue
        cached = d._cache.get(("cells", 0, b))
        if cached is not None:
            picked.append(i)
            n_rows.append(b)
            by_cell.append(cached)
    if not picked or len(picked) < min_targets or not _observed_ok():
        return got
    obs = _observed(y, mu, stacked, [trt_idxs[i] for i in picked])
    keep = [k for k, o in enumerate(obs) if np.isfinite(o[2])]
    if len(keep) < min_targets:
        return got
    picked, n_rows = [picked[k] for k in keep], [n_rows[k] for k in keep]
    obs, by_cell = [obs[k] for k in keep], [by_cell[k] for k in keep]
    cel, rows = (List([c[j] for c in by_cell]) for j in range(2))
    z = np.array([o[2] for o in obs])
    sums = _cell_order_bound_sums_many(cel, rows, max(n_rows), stacked, h, _SWEEP_BLOCK)
    count, open_sums, open_target = _bound_counts_many(
        sums, np.array(n_rows), z, cel, rows, stacked, _BOUND_MARGIN
    )
    tie = np.zeros(len(picked), dtype=np.int64)
    if open_target.size:
        # The open rows' statistics as the full pass computes them, counted as it counts them.
        stats = statistics_from_segment_sums(open_sums)
        zt = z[open_target]
        np.add.at(count[:, 0], open_target, zt >= stats)
        np.add.at(count[:, 1], open_target, zt <= stats)
        np.add.at(tie, open_target, zt == stats)
    for t, i in enumerate(picked):
        got[i] = (*obs[t], int(count[t, 0]), int(count[t, 1]), int(tie[t]), n_rows[t])
    return got


class FlatDraws(StagedDraws):
    """CRT draws held flat: every resample's cells in one array, with offsets.

    Takes what `ListDraws` takes, the sampler's list of per-resample index
    arrays, and keeps one concatenated cell array (int32 when `n_cells` is
    below 2**31, int64 otherwise) and int64 offsets instead of the list. The
    cell indices are checked once, here, and refused as `draws_to_matrix`
    refuses them.

    `slice(lo, hi)` returns the CSR matrix `draws_to_matrix` builds from
    resamples `[lo, hi)`: the same data, indices and index pointers, so the
    same matmul results bit for bit. It is built on each call and not
    memoized, except for the row blocks `prebuild_blocks` builds: asked for
    exactly one of those, `slice` returns it. Call `prebuild_blocks` once,
    before the object is shared; after that nothing is written and the arrays
    are read-only, so threads and forked workers share them without copies.
    Callers must not modify a returned matrix in place.

    For the trans background, where a target is held for a whole shard and
    its first stage is read block by block. See docs/design.md, "The trans
    background".
    """

    __slots__ = ("_cells", "_offsets", "_blocks")

    def __init__(self, synthetic_idxs: list[np.ndarray], n_cells: int):
        B = len(synthetic_idxs)
        super().__init__(n_cells, B)
        lengths = np.fromiter((len(idxs) for idxs in synthetic_idxs), dtype=np.int64, count=B)
        offsets = np.zeros(B + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        cell_dtype = np.int32 if n_cells < 2**31 else np.int64
        if offsets[-1]:
            cells = np.concatenate(synthetic_idxs).astype(np.int64, copy=False)
            if cells.min() < 0 or cells.max() >= n_cells:
                # The same refusal as `draws_to_matrix`, made before the cast can wrap a value.
                raise ValueError(
                    f"resample cell indices out of range for n_cells={n_cells}: "
                    f"[{cells.min()}, {cells.max()}]"
                )
            # `np.concatenate` returned a new array, so nothing here aliases the caller's.
            cells = cells.astype(cell_dtype, copy=False)
        else:
            cells = np.empty(0, dtype=cell_dtype)
        cells.flags.writeable = False
        offsets.flags.writeable = False
        self._cells = cells
        self._offsets = offsets
        self._blocks: dict[tuple[int, int], sparse.csr_matrix] = {}

    def _index_arrays(self, lo: int, hi: int) -> list[np.ndarray]:
        off = self._offsets
        return [self._cells[off[i] : off[i + 1]] for i in range(lo, hi)]

    def _matrix(self, lo: int, hi: int, ones: np.ndarray | None = None) -> sparse.csr_matrix:
        start, stop = self._offsets[lo], self._offsets[hi]
        indices = self._cells[start:stop]
        indptr = self._offsets[lo : hi + 1] - start
        data = np.ones(indices.size) if ones is None else ones[: indices.size]
        return sparse.csr_matrix((data, indices, indptr), shape=(hi - lo, self.n_cells), copy=False)

    def prebuild_blocks(self, B1: int, block_rows: int) -> None:
        """Build the first stage's row blocks once, for `slice` to return.

        The blocks are rows `[0, block_rows)`, `[block_rows, 2 * block_rows)`
        and so on up to `B1` (or the number of draws, if smaller), the last
        one possibly shorter: the slices `run_low_level_test_screened` asks
        for with the same `B1` and `block_rows`. Call it once, before the
        object is shared with threads or forked workers.
        """
        block_rows = int(block_rows)
        if block_rows < 1:
            raise ValueError(f"block_rows must be positive, got {block_rows!r}")
        stop = min(int(B1), self.n_draws)
        bounds = [(lo, min(lo + block_rows, stop)) for lo in range(0, stop, block_rows)]
        off = self._offsets
        # One array of ones the blocks' data share (scipy copies a view under half its base).
        ones = np.ones(max((int(off[hi] - off[lo]) for lo, hi in bounds), default=0))
        blocks = {}
        for lo, hi in bounds:
            m = self._matrix(lo, hi, ones)
            for arr in (m.data, m.indices, m.indptr):
                arr.flags.writeable = False
            blocks[(lo, hi)] = m
        self._blocks = blocks

    def slice(self, lo: int, hi: int) -> sparse.csr_matrix:
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if hi <= lo:
            return sparse.csr_matrix((0, self.n_cells))
        hit = self._blocks.get((lo, hi))
        if hit is not None:
            return hit
        return self._matrix(lo, hi)


class PermutationSliceDraws(StagedDraws):
    """Permutation draws: a prefix of each row of one shared array.

    Holds a *reference* to the shared permutations rather than a copy, so a
    target costs nothing until a stage is actually reached. That is the whole
    point of the mechanism -- every target reads the same draws -- and it was
    being thrown away by materializing per target.

    **Deliberately not memoized**, unlike the base class. What reaches here
    is every stage whose prefix scan did not pay: the escalation stages of a
    gene with many targets (1,257 and 8 pairs of 34,886 on day0), and every
    stage of a gene with few, where `prefix_scan_pays` declines the scan
    outright. Caching those buys a rebuild for the occasional
    second gene that escalates on the same target, and costs a matrix that
    never goes away: with targets no longer processed in chunks there is no
    point at which a chunk's caches are dropped, and ~1,000 escalating
    targets holding a B2 slice each would be tens of GB. Rebuilding is the
    cheaper mistake to make.
    """

    __slots__ = ("_perms", "_n_trt")

    def __init__(self, perms: np.ndarray, n_trt: int, n_cells: int):
        super().__init__(n_cells, perms.shape[0])
        self._perms = perms
        self._n_trt = n_trt

    def slice(self, lo: int, hi: int) -> sparse.csr_matrix:
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if hi <= lo:
            return sparse.csr_matrix((0, self.n_cells))
        return prefix_matrix(self._perms, lo, hi, self._n_trt, self.n_cells)

    def _index_arrays(self, lo: int, hi: int) -> list[np.ndarray]:
        # Delegates rather than repeating the one-line slice, because the
        # duplicate was real: `draws_for_target` had no caller in the package
        # while the tests exercised only it, so the tested prefix and the
        # executed prefix were different code. They were kept in step by
        # memory, and when the sort was dropped both had to be edited for the
        # analysis to change at all.
        return draws_for_target(self._perms[lo:hi], self._n_trt)


class FirstStagePermutationDraws(PermutationSliceDraws):
    """`PermutationSliceDraws` that memoizes the stage starting at draw 0.

    For the NT-cells control group, where every gene paired with a target
    reads that target's first stage and the target is dropped with its chunk,
    so the cache lives no longer than the chunk. Later stages are rebuilt on
    each call, as in the parent.
    """

    __slots__ = ()

    def slice(self, lo: int, hi: int) -> sparse.csr_matrix:
        if int(lo) > 0:
            return super().slice(lo, hi)
        key = (0, min(int(hi), self.n_draws))
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = super().slice(lo, hi)
        return hit


class WeightedListDraws(StagedDraws):
    """CRT draws for the dose test: each resample's cells and the weight drawn for each.

    A stage is a pair of `(B, n_cells)` CSR matrices over the same placements, one holding
    the weights and one their squares. A cell placed twice in one resample is stored twice,
    as in the 0/1 draws, so it contributes `2 t` and `2 t^2`.

    `draw_weights(flat_idxs, lo, hi)` returns one weight per placement of resamples
    `[lo, hi)`, given their cells concatenated in order. It is called once per stage
    reached, so its result must depend on `(lo, hi)` and not on call order.
    """

    __slots__ = ("_idxs", "_draw_weights")

    def __init__(
        self,
        synthetic_idxs: list[np.ndarray],
        n_cells: int,
        draw_weights: Callable[[np.ndarray, int, int], np.ndarray],
    ):
        super().__init__(n_cells, len(synthetic_idxs))
        self._idxs = synthetic_idxs
        self._draw_weights = draw_weights

    def slice(self, lo: int, hi: int):
        lo, hi = max(0, int(lo)), min(int(hi), self.n_draws)
        if hi <= lo:
            empty = sparse.csr_matrix((0, self.n_cells))
            return empty, empty
        key = (lo, hi)
        hit = self._cache.get(key)
        if hit is None:
            t = draws_to_matrix(self._idxs[lo:hi], self.n_cells)
            values = np.asarray(self._draw_weights(t.indices, lo, hi), dtype=np.float64)
            if values.shape != (t.nnz,):
                raise ValueError("each resample needs one weight per placed cell")
            t.data = values
            # Same index arrays, no copy: neither matrix is modified in place.
            t2 = sparse.csr_matrix((values * values, t.indices, t.indptr), shape=t.shape)
            hit = (t, t2)
            self._cache[key] = hit
        return hit


def as_staged_draws(draws, n_cells: int) -> StagedDraws:
    """Accept a `StagedDraws`, a CSR matrix, or a list of index arrays.

    The list and matrix forms are kept because they are the natural things to
    write by hand in a test; the analysis always passes a `StagedDraws`.
    """
    if isinstance(draws, StagedDraws):
        return draws
    if sparse.issparse(draws):
        csr = draws.tocsr()
        return ListDraws(
            [csr.indices[csr.indptr[i] : csr.indptr[i + 1]] for i in range(csr.shape[0])],
            csr.shape[1],
        )
    return ListDraws(list(draws), n_cells)


def stack_pieces(a: np.ndarray, w: np.ndarray, D: np.ndarray) -> np.ndarray:
    """`a`, `w` and `D`'s rows as one `(n_cells, p + 2)` dense array.

    All three need the same per-resample segment sums, so stacking them lets a
    single matmul produce all of them. Built once per *gene* and reused across
    that gene's targets.
    """
    # **Built C-contiguous, deliberately.** `np.column_stack([a, w, D.T])`
    # inherits Fortran order from `D.T` (D is `(p, n)` and C-ordered, so its
    # transpose is F-ordered), and scipy's sparse matmul calls `.ravel()` on
    # this operand: free on a C-contiguous array, a full 59 MB copy on an
    # F-contiguous one. Measured 5.18 ms against 0.0003 ms at day0's shape,
    # paid roughly twice per pair -- 122.5 s, 15% of a serial CRT run, spent
    # re-copying an array that never changes.
    #
    # Filling a preallocated C-ordered buffer rather than wrapping the
    # `column_stack` in `ascontiguousarray`, which would allocate it twice.
    # Values are identical either way: `ravel()` was already handing scipy
    # C-ordered data, so this changes the layout and nothing else.
    out = np.empty((a.shape[0], D.shape[0] + 2), dtype=np.float64)
    out[:, 0] = a
    out[:, 1] = w
    out[:, 2:] = D.T
    return out


def compute_null_statistics_from_draws(stacked: np.ndarray, draws: sparse.csr_matrix) -> np.ndarray:
    """The null statistics, as one sparse-dense matmul.

    `draws @ stacked` computes every resample's segment sums of `a`, `w` and
    each row of `D` at once, because a 0/1 row of `draws` dotted with a column
    is exactly that resample's sum over its treated cells.

    This replaces gathering `D[:, flat_idxs]` and reducing it. The gather was
    the single hottest operation in the package -- it materializes a
    `(p, sum(lengths))` temporary, 158 MB at real dataset scale, per pair --
    and the
    matmul needs no temporary at all. **Measured 42.7 ms -> 11.2 ms**, 3.8x,
    on a real-scale call.

    Empty resamples need no special handling here: an empty CSR row sums to
    zero on its own, where `np.add.reduceat` would have returned the element
    at the repeated offset and needed correcting.

    Not bit-identical to the gather: a sparse matmul accumulates in a
    different order, so results differ by ~1e-13 absolute on the statistic.
    That is far below the Monte Carlo noise the p-values already carry.
    """
    if isinstance(draws, tuple):
        # The dose test: weights and squared weights over the same placements.
        t, t2 = draws
        if t.shape[0] == 0:
            return np.empty(0)
        if t.nnz == 0:
            return np.full(t.shape[0], np.nan)
        sums = t @ stacked
        sums[:, 1] = t2 @ np.ascontiguousarray(stacked[:, 1])
        return statistics_from_segment_sums(sums)
    if draws.shape[0] == 0:
        return np.empty(0)
    if draws.nnz == 0:
        return np.full(draws.shape[0], np.nan)
    return statistics_from_segment_sums(draws @ stacked)  # (B, p + 2)


def compute_null_statistics_block(stacked: np.ndarray, draws: sparse.csr_matrix) -> np.ndarray:
    """The null statistics of a block of resamples, as rows of the whole stage's matmul.

    `statistics_from_segment_sums(draws @ stacked)`, without the shortcut
    `compute_null_statistics_from_draws` takes for a matrix with no entries:
    that shortcut returns a NaN whose bits can differ from the NaN the matmul
    gives an empty resample (they do on x86). Each row's statistic depends on that row alone,
    so a stage evaluated in consecutive blocks gives, bit for bit and NaN
    payloads included, the rows of one matmul over the stage. A block with no
    rows gives an empty array. See docs/design.md, "The trans background".
    """
    if draws.shape[0] == 0:
        return np.empty(0)
    return statistics_from_segment_sums(draws @ stacked)


def statistics_from_segment_sums(sums: np.ndarray) -> np.ndarray:
    """The null statistics, given each resample's segment sums of `stacked`.

    Split out because there are two ways to obtain those sums and only one
    way to turn them into statistics. The CRT reaches them through a sparse
    matmul against a per-target draw matrix; permutations reach them by
    reading one column out of a per-gene prefix-sum array
    (`PermutationPrefixSums`). Keeping the arithmetic in one place means the
    two routes cannot drift.
    """
    top = sums[:, 0]
    lower_left = sums[:, 1]
    d_rows = sums[:, 2:]
    lower_right = np.einsum("bk,bk->b", d_rows, d_rows)
    with np.errstate(invalid="ignore"):
        return top / np.sqrt(lower_left - lower_right)


def compute_null_full_statistics_flat(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    flat_idxs: np.ndarray,
    lengths: np.ndarray,
    B: int,
) -> np.ndarray:
    """Vectorized core: see module docstring. `(flat_idxs, lengths, B)` is the
    output of `flatten_synthetic_idxs`, which callers looping over many genes
    for the same target's synthetic draws should compute once and reuse."""
    if flat_idxs.size == 0:
        return np.full(B, np.nan)
    top = _segment_sums(a[flat_idxs], lengths, B)
    lower_left = _segment_sums(w[flat_idxs], lengths, B)
    # per-row (covariate-dimension) segment sums of D, then sum of squares over rows
    D_row_sums = _segment_sums(D[:, flat_idxs], lengths, B)
    lower_right = np.sum(D_row_sums**2, axis=0)
    return top / np.sqrt(lower_left - lower_right)


def compute_null_full_statistics(
    a: np.ndarray, w: np.ndarray, D: np.ndarray, synthetic_idxs: list[np.ndarray]
) -> np.ndarray:
    """synthetic_idxs: a list of B (possibly ragged, i.e. differently-sized)
    0-based integer index arrays -- one synthetic treated-cell set per resample.
    This targets sceptre's `use_all_cells=True` case (the only one the
    complement-control-group CRT path uses): each resample's own set size is
    used directly, rather than a fixed external n_trt.

    Convenience wrapper around `compute_null_full_statistics_flat` for callers
    with a single synthetic_idxs list to consume once; prefer flattening once
    and calling `compute_null_full_statistics_flat` directly when the same
    synthetic_idxs will be reused across many (a, w, D) triples."""
    flat_idxs, lengths, B = flatten_synthetic_idxs(synthetic_idxs)
    return compute_null_full_statistics_flat(a, w, D, flat_idxs, lengths, B)


# How much more one element costs on the scan than on the sparse matmul.
# It is what decides between the two routes, because counting elements does
# not: see "When the permutation prefix scan pays, and when it does not" in
# `docs/design.md` for the measurement behind the value.
SCAN_BREAK_EVEN = 8.0


def prefix_scan_pays(total_trt: int, m: int, break_even: float = SCAN_BREAK_EVEN) -> bool:
    """Is one shared prefix scan cheaper than one draw matmul per target?

    `total_trt` is the sum of `n_trt` over every target a gene will be tested
    against and `m` is the width of the shared permutation rows, so the scan
    touches `B * m * (p + 2)` elements once against the matmuls' combined
    `B * total_trt * (p + 2)`. `break_even` is the two routes' cost ratio per
    element, so the scan wins only when the targets together demand that
    multiple of a row.
    """
    return m > 0 and total_trt >= break_even * m


class PermutationPrefixSums:
    """One gene's segment sums along the *shared* permutation rows.

    Every target reads the same permutation rows and differs only in how far
    along each row it reads: a target with `n_trt` cells takes `row[:n_trt]`.
    So the segment sums a target needs are a **prefix sum** of the gene's
    `stacked` values gathered along those rows, and the sums for *every*
    target are columns of one cumulative sum::

        G = stacked[perms[lo:hi, :m]]   # (B, m, p + 2)
        C = G.cumsum(axis=1)            # prefix sums along each row
        sums_for_n_trt = C[:, n_trt - 1] # (B, p + 2), a read

    This is what R's structure implies and pysceptre did not do. The CRT
    cannot do it -- its draws are genuinely per-target, with no shared
    ordering to accumulate along -- which is why the per-target matmul
    existed in the first place.

    The arithmetic looks decisive and is not. A gene with `t` targets paid
    `t` matmuls of `B * n_trt * (p + 2)`; it pays instead one gather-and-scan
    of `B * m * (p + 2)` and `t` reads. But a scanned element costs several
    times what the sparse matmul spends on one, so counting elements picks
    the wrong route whenever a gene has few targets, and picks it by a wide
    margin for a single one.
    `prefix_scan_pays` is the gate, and the caller applies it before building
    this at all.

    **Bounded, and it falls back rather than growing.** The array is
    `B * m * (p + 2) * 8` bytes, where `m` is the *largest* target, and that
    is per worker. On day0 (`m = 1,772`, `p + 2 = 13`) the stages are far
    apart: 92 MB at `B1 = 499`, 921 MB at `B2 = 4999`, 4.6 GB at
    `B3 = 24999`. Stages past the first are also rare -- 1,257 and 8 pairs of
    34,886 -- so they are not worth the memory. `statistics` returns `None`
    above `max_bytes` and the caller uses the per-target draw matrix for that
    stage, which is the path the CRT uses anyway.

    **`max_bytes` must be set from the real `m`, not a guess.** The first
    default here was 64 MB, chosen against an `m` of a few hundred, and on
    day0 it declined *every* stage-1 scan -- so this class never once ran on
    the dataset it was written for, and the tests missed it because their
    fixtures used `m = 120`, where the scan is 1.2 MB and the gate cannot
    fire. A profile caught it: `csr_matvecs` was still 58% of runtime after
    the change that was supposed to remove it. The default is now 256 MB,
    which admits stage 1 up to `m` of about 4,900 while still declining
    day0's stage 2 by a factor of 3.6.
    """

    __slots__ = ("_stacked", "_perms", "_max_bytes", "_cache")

    def __init__(self, stacked: np.ndarray, perms: np.ndarray, max_bytes: float = 256e6):
        self._stacked = stacked
        self._perms = perms
        self._max_bytes = max_bytes
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def _scan(self, lo: int, hi: int) -> np.ndarray | None:
        key = (lo, hi)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        rows = self._perms[lo:hi]
        if rows.size == 0:
            return None
        nbytes = rows.shape[0] * rows.shape[1] * self._stacked.shape[1] * self._stacked.itemsize
        if nbytes > self._max_bytes:
            return None
        scan = np.cumsum(self._stacked[rows], axis=1)
        self._cache[key] = scan
        return scan

    def statistics(self, lo: int, hi: int, n_trt: int) -> np.ndarray | None:
        """Null statistics for `[lo, hi)` for a target of `n_trt` cells.

        `None` means "too large to scan, use the draw matrix instead".
        """
        if n_trt <= 0:
            return None
        scan = self._scan(lo, hi)
        if scan is None:
            return None
        if n_trt > scan.shape[1]:
            raise ValueError(
                f"target needs {n_trt} cells but the shared permutation rows hold "
                f"only {scan.shape[1]}; the draws were built for a different target set"
            )
        return statistics_from_segment_sums(scan[:, n_trt - 1, :])
