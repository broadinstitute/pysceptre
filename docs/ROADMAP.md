# Roadmap

Agreed improvement plan. Tiers are priority order, not dependency order.
Evidence for each measured claim is in the item; unmeasured items say so.

Two standing constraints apply to everything below:

- **Never densify.** Keep large matrices sparse or stream them. This project
  has been bitten twice: a 38,606-gene x 131k-cell densify needed ~38 GiB and
  was OOM-killed, and `no_approximation` materializing all CRT draws needs
  5.2 GB per target (see T1.1).
- **Modern on-disk formats.** Parquet for tabular data, zarr for chunked
  nd-arrays. The raw `.bin` + sidecar `.txt` layout the first export scripts wrote is
  legacy (see T3.4).

## Tier 1 -- correctness and safety

### T1.1 `no_approximation` can exhaust memory

Reachable since #2. Measured at real scale (33,066 pairs, one-sided, alpha=0.1):

| | |
|---|---|
| `B_total` per target | 1,653,799 draws |
| Memory per target | 5.2 GB |
| x default `target_chunk_size=200` | 1.05 TB |
| At `target_chunk_size=1` | 5.2 GB |

Transient cost is worse: RSS grew 674 MB while materializing 158 MB of draws.
R does not hit this because it processes one target at a time.

- **Guard (short term):** refuse or warn when
  `B_total * chunk_size * median_n_trt` exceeds a memory budget, and
  auto-shrink `target_chunk_size` on this path.
- **Stream (proper fix):** an empirical p-value needs only a running count of
  `#{null >= obs}`, so draws never need to be materialized at once. Slice the
  draws into batches and update counters for every gene paired with the
  target. Bounded memory, no statistical change. Restructures the per-target
  loop, so it is its own PR.

**Reprioritised -- this is worth more than originally scoped.** It was filed as
a `no_approximation` fix, but profiling a real run shows draws dominate the
target stage on the *default* `skew_normal` path too: 16.5 MB of the 20.7 MB
per target, so a 193-target chunk holds 3.2 GB of draws out of a 3.99 GB
working set. Streaming would cut the dominant memory term for **every**
analysis, not just the pathological one. It is currently the single
highest-value memory change available.

### T1.4 `chunk_memory_gb` under-predicts actual RSS -- PARTLY ADDRESSED

Measured: a 4.0 GB budget produced a 9.58 GB peak RSS -- roughly 2.4x.
The guard is behaving correctly (it capped the chunk at 193 targets); the
budget simply counts *logical array bytes* and ignores two things:

- construction transients -- `crt_index_sampler_fast` was measured growing RSS
  by 674 MB while materializing 158 MB of logical draws, about 4x;
- allocator retention -- freed arenas are not promptly returned to the OS, so
  a high-water mark accumulates across stages.

**Partly addressed.** The knob was renamed from `max_memory_gb` to
`chunk_memory_gb`, because it governs chunk sizing rather than process memory
and the old name invited exactly this confusion; its default dropped from 4.0
to 1.0, which measured both faster and leaner; and the h5ad input removed the
largest ungoverned term. Peak went 9.77 GB -> 3.78 GB.

What remains: the per-column factor still under-predicts at small chunk sizes
because roughly 1 GB of the gene stage is a floor from per-gene
precomputation churn that no chunk size reduces, and freed arenas are not
returned to the OS so the peak is cumulative across phases rather than the
largest phase.

A user asking for 4 GB should not get 9.6 GB. Two options: document it
explicitly as a logical-bytes budget rather than an RSS guarantee, or apply a
calibrated safety factor. **Measure the budget-to-RSS relationship across
several budget values before choosing a factor** -- do not guess a constant.

Accounting for that peak, for reference:

| component | |
|---|---|
| target stage working set | 3.99 GB (193 x 20.7 MB) |
| gene stage working set | 1.02 GB |
| retained response CSR | 0.27 GB |
| parquet load transient | ~0.36 GB plus COO/CSR copies |
| unaccounted (transients + allocator) | ~4 GB |

### T1.2 R ground truth for `no_approximation`

The only path with no value-for-value R comparison; the committed fixture
holds `skew_normal` draws only. Extend `scripts/dump_r_ground_truth.R`.
Regenerating `ground_truth.json` means recording the sceptre version in the
commit, per the gotcha in `CLAUDE.md`.

### T1.3 Surface degenerate fits

`estimate_theta` computes warning flags that `fit_all_genes` discards
(`_method` is unused), and `compute_D_matrix` does `1/sqrt(eigvals)` with no
guard against a near-singular `Zt_wZ` from collinear covariates. Silent `inf`
in a scientific pipeline is the bad outcome.

Not an issue: the test statistic itself. `lower_left - lower_right` is a
variance and stays non-negative for the real `D`; an earlier NaN report came
from a benchmark using a random `D` that violated the invariant.

### T1.5 Exact CRT sampling everywhere -- OPEN

Since 0.3.0 `crt_index_sampler` takes the exact sampler only above 0.2% of the
cells, because it costs about five times the fast one per target (measured
51.5 ms against 261.0 ms at day0's dimensions). The threshold could be retired
by making the fast path exact instead: keep its placement, find the repeats in
O(n) after the counting sort (a cell twice in one draw is adjacent there) and
re-place only those. Every high-MOI CRT p-value would then move slightly, so
it needs day0 re-validated against R before it ships. See docs/design.md, "The
CRT sampler draws with replacement".

### T1.6 Guide-level pairwise QC for singleton and bonferroni -- OPEN

A pair passed at target resolution is expanded to every guide of the target
with no guide-level QC. Since 0.3.0 a guide with no cells comes back NaN and
is left out of the Bonferroni factor, but a guide with a few cells is still
tested where R's QC would fail it. `pipeline/pairwise_qc.py` already counts at
any resolution; wiring it into the expansion would give R's `pass_qc` per
guide.

### T1.7 `no_approximation` budgets for the power and calibration checks -- OPEN

R sizes `B3` for the power check from the larger of the discovery and
positive-control counts, and for the calibration check from the requested pair
count; pysceptre uses the pairs each call tests. docs/design.md, "Resampling
budgets", records the difference. An explicit pair count for the budget would
close it.

### T1.8 The gene-set row of the reproducibility table -- OPEN

README's reproducibility table says a different set of genes reproduces
shared pairs only to ~1e-16, blaming gene batching, which `_GENE_BATCH_WIDTH = 1`
has since removed. It was bitwise on Accelerate when checked for 0.3.0;
re-measure on OpenBLAS before changing the row.

### T1.9 Forking the gene pool while a prefetch thread is busy -- OPEN

On Linux the per-chunk gene pool can fork while a prefetch thread is inside a
chunk's preparation (a binomial fit or the sampler). A child inherits any lock
that thread held. Nothing has hung in CI, and the complement path has had the
same shape since prefetching was added, but waiting for in-flight prepares
before forking, or using threads whenever prefetch is active, would remove the
risk at some cost in overlap.

### T1.10 Shared permutation draws as int32 -- OPEN

The shared draws are held as int64 for the whole run, `(B, M)` with `M` the
largest target: 245 MB on Papalexi against the NT cells, at `B = 30,497`. Cell
positions fit int32 whenever the universe is below 2**31 cells, which would
halve it; scipy stores the CSR indices as int32 either way, so results cannot
move.

## Tier 2 -- performance

**Benchmarking is paused** while pysceptre keeps changing -- see
`status.md` in `pysceptre-paper` (private). The work below is still worth doing; measuring it on the
container is what waits, so that one rebuild covers several changes.


Ranked by measured win over effort.

| Item | Win | Confidence |
|---|---|---|
| ~~T2.1 `reduceat` for the D row sums~~ | **superseded**: the gather it reduced is gone entirely (see T2.5) | done |
| ~~T2.2 Wire up flatten-once~~ | **done**: the draw matrix is built once per target | done |
| ~~T2.5 Sparse-matmul null statistic~~ | **42.7 -> 11.2 ms** on the hot call, **1.72x end to end** | measured |
| T2.3 Parallelize `fit_all_targets` | **measured, and mostly blocked** -- see below | measured |
| ~~T2.4 Sparse-aware `fit_all_genes`~~ | **already resolved**; the premise was stale | done |
| T2.7 The trans background on 8 x 16 cores | **estimated** 2.5M -> 0.2M core-s, about 30 min on 128 cores | estimate |
| T2.8 All-pairs runs on the trans engine | **measured** on a laptop before 0.7.0: 0.99 ms a pair in full, 0.21 ms screened, at 14 workers; not yet on Linux | measured |
| T2.9 Gene workers above eight chunks at 16 and 32 workers | **unmeasured**: the threshold rests on 8 workers | unmeasured |
| T2.10 Permutation scans without the memory cap | **estimated**; profile first, and no result can move | estimate |

**Suggested order for the CPU items (2026-10-27):** T2.8's first-stage fix
and its Linux measurement, then T2.9, then a prototype of T2.7's stage-1
kernel on T2.8's simulated shape, then T2.10 once it is profiled. T5.1
stays tabled.

**T2.1/T2.2/T2.5 are done.** The per-pair statistic no longer gathers
`D[:, flat_idxs]` at all: the draws are a `(B, n_cells)` 0/1 CSR matrix and
`draws @ [a, w, D.T]` produces every segment sum in one matmul, with no
158 MB temporary. That subsumes both the `reduceat` work and the
flatten-once work, since the matrix is built once per target.

It also removes the T2.1 caveat rather than guarding it: `np.add.reduceat`
returned the element at the offset rather than `0` for a zero-length segment,
and needed correcting. An empty CSR row sums to zero on its own.

Measured against the previous implementation on 2,400 pairs: `fold_change`,
`z_orig` and `stage` bit-identical, and 2,353 of 2,400 p-values bit-identical.
The 47 that moved moved by at most **8.3e-17**, against a resampling
resolution of `1/(B1+1) = 2e-3` -- so no empirical quantile flipped, and
Spearman rho is exactly 1.0. A sparse matmul accumulates in a different order
than a gather, which is where the last bits come from.

**T2.3 is mostly blocked, and the measurement says why.** `fit_all_targets`
splits into RNG draws and a deterministic counting sort. At day0 scale
(567,690 cells, B = 5,498):

| | per target |
|---|---|
| `rng.binomial` + `rng.integers` | **37.8 ms** |
| counting sort (numba) | 2.5 ms |
| slice into list | 1.7 ms |

So ~90% of the stage is the RNG draw. The trick that made gene-level
parallelism free -- keep the stream sequential in the parent, distribute the
deterministic work -- recovers only the other 10% here, worth about 2% of a
run.

Parallelizing the draws themselves means giving each target its own stream
(`SeedSequence.spawn` on the target index). That is defensible and would
actually *improve* an invariant, making results independent of chunk size as
well as worker count. But it changes **every p-value once**, so it costs a
re-run of the validation numbers. At an estimated ~13% of runtime that is a
poor trade while a preprint is pending; revisit if the target stage becomes
dominant after further per-pair gains.

Note the RNG cost is not obviously reducible either: `rng.binomial(B, p)` over
every cell is irreducible per target, and replacing it with a Poisson
approximation would add a second statistical approximation on top of the
sampler's existing with-replacement one. Not worth it for speed alone.

**T2.4 is already resolved, and its premise was stale.** It claimed
`fit_all_genes` "builds a dense `(n_cells, n_genes)` `Y` regardless of what
the caller passed". It does not, on two counts: `Y` is per *chunk*, sized by
`gene_chunk_size_for_budget`, and only genes appearing in `pairs` are fit at
all. At transcriptome-wide shape (38,606 genes x 131,055 cells):

| budget | chunk | `Y` | full densify would be |
|---|---|---|---|
| 0.5 GB | 47 genes | 0.05 GB | 40.5 GB |
| 1.0 GB | 95 genes | 0.10 GB | 40.5 GB |
| 4.0 GB | 381 genes | 0.40 GB | 40.5 GB |

The remaining densification is inherent to IRLS rather than an oversight: the
working response `z = eta + (y - mu) / mu` and the weights are dense because
`mu` is, so holding `y` sparse saves nothing. Nothing to do here.

### T2.5 Retained gene precomputation -- DONE

Resolved by storing what upstream stores. `perform_response_precomputation`
in sceptre returns only `fitted_coefs` and `theta`; `mu`, `w`, `a` and `D` are
rebuilt inside its per-pair loop. pysceptre now keeps the same two things.

| | retained per gene | 244 genes | genome-wide |
|---|---|---|---|
| before | 10.5 MB | 2.56 GB | 405 GB |
| after | 80 B | 0.02 MB | 3.1 MB |

Measured (131k cells, p=6) settling how to hold the pieces:

| | cost |
|---|---|
| recompute all four arrays | 1.59 ms |
| memory-map `D` alone from local disk | 1.04 ms |

Reading back just the largest array costs about as much as recomputing
everything from `p+1` numbers, so **parquet, zarr and memmap are all the wrong
answer here** -- there is nothing to spill. Parquet would be doubly wrong: it
is columnar and compressed, so each access decompresses a 6.3 MB array, and it
is built for analytical scans of tabular data rather than random access to
numeric arrays in a hot loop. (Parquet/zarr remain right for the *export*
files -- T3.4.)

pysceptre recomputes once per gene per target chunk rather than once per pair,
by iterating gene-outer inside each chunk. That is ~3,660 rebuilds at that
scale against sceptre's 33,066:

| | rebuilds | cost |
|---|---|---|
| sceptre, per pair | 33,066 | ~0.9 min |
| pysceptre, per gene per chunk | 3,660 | ~0.1 min |

Output is bit-for-bit identical, row order included.

### T2.7 The trans background in about half an hour on 128 cores -- PLANNED

**Why.** `run_specificity_check` needs a background of the order of 1e8
element x gene pairs on a transcriptome-wide screen. On a 1.55M-cell screen
with 69 covariates (10.5k elements x 10.8k genes, 1.0e8 QC-passing trans
pairs), `run_trans_analysis` with its two screens is estimated at 2.3M to 2.7M
core-s: about 640 to 750 cores for an hour. The aim is 128 cores for about
half an hour, as **8 jobs of 16 cores**, each well under 128 GB, because jobs
of that shape schedule far more easily than whole nodes.

**Already in place.** The trans engine, its screens and the gene-fit cache
(docs/design.md, "The trans background"); `glm_solver="structured"`, which
makes gene and target fits cheap enough to be a one-time cost of minutes
rather than node-hours, and makes a target's fit independent of its chunk
(docs/design.md, "Indicator columns in the IRLS"); a compact loader for the
genes a run needs (`scripts/sceptre_io.py`, `load_export_compact`). On that
screen the structured cis re-run gave the same calls as the outer-product
route at BH 0.1 (none gained or lost), the same stage for every pair, and
the same p-value bit for bit for every pair decided in the first or third
stage.

**Design: certified comparisons.** Nothing statistical changes; the cost moves.

1. *Stage 1.* A resample's statistic is compared with the observed one
   through a cheap route, about 8 numbers per cell (`a`, `w`, the dense
   covariates and the indicator codes) and a per-gene `p x p` matrix `M`,
   instead of `draws @ stacked` over `p + 2` columns. A rigorous bound on the
   rounding error of both routes, from the standard bounds on sums and inner
   products (valid in any summation order, with or without FMA), decides the
   comparison whenever the two statistics are further apart than the bound;
   anything closer goes through the current route. Counts, early stops,
   floors, escalations and the stage-1 and stage-3 p-values are then the
   current route's own, bit for bit. Undecided comparisons are expected to be
   rare enough to cost nothing measurable (estimate from simulation).
2. *`M` per gene*, from the same `Z^T W Z` and eigendecomposition as
   `compute_precomputation_pieces`, under one BLAS thread, computed once. The
   bound holds only if it is that route's `M`.
3. *Draws* from a sampler split at birth: bitwise `crt_index_sampler_fast`'s
   rows, first stage stored by row (`int32` cells), second stage by cell
   (`uint16` counts and row ids), so stage 2 is one sequential sweep per gene.
4. *Stage 2.* The skew-normal fit's decisions (fit accepted, `p <= cutoff`,
   `p < 0.05`, the stage) are certified by an interval enclosure of the fit,
   with the current route as the fallback for anything undecided. This rests
   on one stated assumption: scipy's `skewnorm` tail is within 1e-8 relative
   of the exact value at the cutoff, which needs widening for cutoffs at or
   below about 2e-6. The second-stage p-values themselves are not bitwise
   (typically within about 5e-8 relative), and neither is `z_orig` (about
   1e-11); every decision the specificity check reads is.
5. *Layout.* Targets are split 8 ways by total treated cells. Each job fits
   and draws its own eighth of the targets (structured fits, a minute or
   two), then sweeps every gene once, rebuilding `mu`, `w` and `a` per gene.

**Gene blocks (an addition, unmeasured).** Step 1's kernel can take a block
of genes against each target's draw listing, so each listed cell's index
and covariate values are read once per block rather than once per gene, and
it can count stage-1 exceedances as it goes instead of returning every
resample's statistic. Eugene Katsevich's experimental CUDA branch does both
(`ekatsevi/pysceptre`, branch `codex/gasperini-allpairs-gpu`, after 0.6.0;
its `docs/gpu-cartesian.md`), from compact `a` and `w` planes and the
inverse-information form of the variance, the route step 1 takes. Neither
idea needs a GPU, and its kernels are a reference for this one. Since 0.7.0
the discovery engine has the second idea and a step toward the first: a
gene job runs the first stage of all its targets in one pass over `stacked`
and gets the counts from bounds (docs/design.md, "One stage-1 pass per gene
job" and "Stage-1 counts from bounds"). What remains is several genes per
pass. The block
width is a parameter to measure against the budget below, not a given:
every gene of a block holds its `a` and `w`, about 25 MB a gene at 1.55M
cells.

**Budget per job (estimates).**

| | resident counts | streamed counts |
|---|---|---|
| draws for an eighth of the targets | 17 to 19 GB | 17 to 19 GB |
| counts of every tested gene | 27 GB | about 1 GB window |
| covariates, `M`, indicator codes | about 2 GB | about 2 GB |
| 16 workers' gene records | 2 to 3 GB | 2 to 3 GB |
| **total** | **about 50 GB** | **about 25 GB** |

The draws are counted from the listings they hold (499 and 4,999 resamples
over 9.9M treated cells in all); the counts are 4.47e9 stored nonzeros at 6
bytes each, read from the screen's own file. Time: about 1.7e5 to 2.8e5 core-s
in all, 22 to 37 minutes of compute on 128 cores, from prototype kernels timed at the
screen's dimensions on simulated data with 16 workers per node (12 us per
first-stage resample alone, 18 us under that load), and from simulated rates
for the fraction of pairs with a fold change below 1 (about half), the
first-stage rows a pair needs before it stops (about 109) and the escalation
rate (about 2%). An 8-way split rebuilds every gene 8 times rather than 4,
about 1.5 extra minutes in all. The split suits the hardware as well as the
queue: on a 32-core node the per-resample slowdown under load was about the
same with 32 workers as with 16 (1.57 against 1.51), but a stage-2 pair took
74 ms with 32 workers against 48 ms with 16.

**Streaming the counts.** Every job needs every gene, so the counts are the
part of memory the target split cannot divide. The `.h5mu` keeps them in
HDF5 chunks with 64-bit cell indices, which cannot be mapped at fixed
offsets: export them
once to a gene-major raw file (offsets, `int32` cells, `uint16` counts) and
read each gene as the sweep reaches it, either through `np.memmap` behind the
response-matrix interface the engine already reads (`shape`, `dtype`, `nnz`,
`rows`, `__getitem__`) or with explicit read-ahead. To measure: rows equal to
the compact loader's bit for bit; resident memory; read throughput from
shared storage with one job and with eight at once; whether the sweep ever
waits on a read.

**Gates, in order.**

1. Real-data rates from pilot shards on today's engine: the fraction of
   pairs with a fold change below 1, first-stage rows per pair, the
   escalation rate, the skew-normal rejection rate. Each 10% change in rows
   or escalations moves the total by about a minute.
2. The streaming test above, on today's engine.
3. Exactness on real data, on the reference CPU class with one BLAS thread:
   about 20 genes against about 4 chunks of targets, every resample of every
   pair through both routes. Every difference within its bound; counts,
   stops, floors, escalations, stage-3 p-values and skew-normal decisions
   equal. Include genes whose dispersion is clamped and the alphabetical
   ordering of the batch dummies.
4. A one-job rehearsal on real data: an eighth of the targets against a few
   hundred genes, for seconds per gene under load and peak memory.
5. Production with a built-in audit: a sample of pairs through the current
   route, compared decision for decision.

**Implementation, in order.** Each step lands with tests on synthetic data
that hold it bitwise (or decision for decision, for stage 2) to the current
route.

1. The stage-1 kernel and its bound (numba), taking each cell's indicator
   codes from the covariate matrix itself rather than assuming a column
   order, with the bound's correction term computed without cancellation,
   and asserting its preconditions once per run (non-negative covariates and
   counts, exact one-hot dummies, `a >= -w`, no dose weights).
2. The `M` pass, with a check that it reproduces the route's `D`.
3. The split sampler.
4. The stage-2 kernel and the certified skew-normal decisions, with
   knife-edge cases that must fall back.
5. A route in `pipeline/trans.py` that uses them, refusing what it cannot
   certify; a screened row keeps its meaning.
6. The runner: 8 target blocks, streamed counts, restartable parts, the
   audit.
7. docs/design.md: the bound, what is and is not bitwise, and the measured
   figures from the gates.

**Risks.** Memory bandwidth on a node shared with other jobs (only 16 workers
on a half node were measured); a mis-specified per-cell sum would pass the
bound, since the bound covers rounding only (the defence is taking the
columns from the covariate matrix, a per-gene self-test and the audit); the
bits of `M` and `mu` depend on the CPU class, the BLAS thread count and the
covariate matrix's layout, so production runs where the reference ran.

Related: T2.6 on the many-covariates branch (the per-chunk rebuild at large
`p`), which the structured solver and this design both address; T2.8, whose
all-pairs runs the same kernel would speed up.

### T2.8 All-pairs runs on the trans engine -- OPEN

**Why.** Every gene against every target (64.5M pairs on a Gasperini export
of 12,915 genes x 4,993 targets) is a trans run in all but name.
`run_discovery_analysis` tests it chunk by chunk, with a worker pool per
chunk and threads above eight chunks (T2.9). `iter_trans_analysis` prepares
every target of a call first and then maps the genes over one pool, `fork`
on Linux, and a pair it tests in full matches `run_discovery_analysis` bit
for bit under the conditions its docstring states.

**Measured, on a laptop, before 0.7.0** (whose faster discovery engine these
figures predate). Negative binomial counts with no effects,
simulated on that screen's own target cell sets, gRNA nonzero counts and
batch labels, with each cell's UMI and nonzero counts simulated too (205,584
cells, p = 5, 98.4% of pairs passing pairwise QC), in pilots of 250 to 400
genes against 250 to 400 targets with the gene fits cached, on a 14-core
Apple M4 Max (Accelerate, numba):

| | full | screened |
|---|---|---|
| wall per pair, 14 workers | 0.99 ms | 0.21 ms |
| wall per pair, 8 workers | 1.2 ms | 0.24 ms |
| CPU per pair, 8 workers | 9.8 ms | 1.8 ms |
| 63.5M QC-passing pairs, 14 workers, fits included (extrapolated) | about 18 h | about 4 h |

About 1.9% of pairs escalate. Screened against full on 61,196 pairs: fold
changes, `z_orig` and every unscreened p-value bit for bit, every floor at
or below the full p-value, and the same knockdown calls (fold change below
1) at p of 0.05, 0.01, 1e-3 and 1e-4. Only 2.3% of the pairs were tested in
full; about half were screened by their fold change and half stopped early.

**What it lacks as a discovery route.**

- It is built as the specificity check's background. `reference_pairs`
  fixes the target fit chunks (`trans_fit_chunks`), so an all-pairs caller
  has to supply a layout; the README documents it only for the specificity
  check, where a reference run supplies it.
- CRT with the skew-normal approximation, the complement control group and
  the union strategy only, and numba is required.
- **A screened pair has no p-value** (`p_value` is NaN, with a floor or a
  fold change screen), so a BH adjustment over the complete family needs
  full mode. Screened mode answers knockdown calls against a cutoff, which
  is what the specificity check reads; it is not a cheaper discovery run. In
  the pilot above, 301 pairs with a fold change of 1 or more had a full-mode
  p-value at or below 0.01 and none under the screens.
- No multiple-testing correction, as for `run_discovery_analysis`: the
  caller adjusts the complete family (README, "Reproducibility and
  incremental analysis").

**Work, in order.**

1. *Serve a full pair's first stage from the prebuilt blocks.* `FlatDraws`
   prebuilds only the screened mode's `block_rows` blocks (32 rows by
   default), so a pair tested in full builds its target's `[0, B1)` matrix
   again on every call, once per gene: a fresh array of ones, the index
   pointers and the CSR. A sparse product is formed row by row, so taking
   those rows from the blocks should keep the bits at no memory cost; the
   change lands with a test that holds it bit for bit to today's route.
   Gain unmeasured.
2. *Measure on Linux* at 16 and 32 workers: `run_discovery_analysis`
   against `iter_trans_analysis` in full mode on the same family, recording
   wall time, `(user + sys) / wall` and peak memory. This also gives T2.9
   its numbers.
3. *Document the route*, or add a thin entry point that builds the layout
   itself: `reference_pairs` and shards for an all-pairs family, with gene
   fits cached by `fit_gene_cache`, in docs/design.md next to "The trans
   background".

**Shards.** A machine that cannot hold every target's draws runs shards
(`fit_chunk_ids`). Each shard fits only its own chunks' targets and rebuilds
every gene's pieces once, a fixed cost measured at about 3.7 ms of CPU per
gene per shard on the shape above (from three shard widths), about 48 s of
CPU a shard for 12,915 genes.

Related: T2.7, whose stage-1 kernel would speed these runs up as well.

### T2.9 Gene workers above eight chunks at 16 and 32 workers -- OPEN

`gene_job_backend` switches the per-chunk gene pool to threads once a run
has more than eight chunks (`_THREAD_ABOVE_N_CHUNKS`), since a CRT run
builds one pool per chunk and a fork per chunk then costs more than the GIL.
The threshold rests on two measurements at 8 workers on an `n2-standard-16`
(docs/design.md, "Choosing a parallel backend"). At 16 or 32 workers that
many threads share one GIL, and each chunk's fork starts two or four times
as many processes; which costs more there is not measured.
`PYSCEPTRE_BACKEND=fork` cannot settle it on a caller's machine: it sets the
platform default, and `gene_job_backend` still returns threads above eight
chunks.

1. Measure fork against threads on a many-chunk CRT run at 16 and 32
   workers on Linux, recording occupancy as the 8-worker runs did.
2. Let an explicit `PYSCEPTRE_BACKEND` win over the chunk count, and move
   the threshold if step 1 says to.

**Prerequisite: T1.9.** Threads above eight chunks also keep most forks away
from its risk: forking while a prefetch thread may hold a lock. A run of
217 chunks under `fork` would take that risk 217 times, so T1.9's fix comes
first. T2.8's route forks once per call, after every target is prepared,
and does not have this problem.

### T2.10 Permutation scans without the memory cap -- OPEN

Under permutations a gene's null sums for every target are one prefix scan
along the shared rows (`PermutationPrefixSums`), used when the gene's
demand clears `prefix_scan_pays`. The scan is `B * m * (p + 2) * 8` bytes,
`m` the largest target, and above `max_bytes` (256 MB) every pair falls
back to its own draw matrix for that stage. That admits stage 1 only while
`m * (p + 2)` stays under about 64,000 (an `m` of about 4,900 at day0's
`p + 2 = 13`). Later stages are declined on both shapes at hand: day0's
stage 2 by a factor of 3.6, and at `m = 4,376` and `p + 2 = 7` stage 2's
scan is 1.2 GB, so each escalating pair builds and multiplies its own
4,999-row matrix.

0. *Profile first*: an all-pairs permutation run on T2.8's simulated shape,
   split into scans, per-pair matrices and per-pair overhead. If the
   per-pair overhead dominates, nothing below is the fix.
1. *Stream the scan in row blocks.* Each row's cumulative sum is its own,
   so blocks of rows give the same values as one scan, in bounded memory.
2. *Gate a later stage on its own demand*, the summed `n_trt` of the pairs
   that reached it, rather than on the whole gene's. That puts `_gene_job`
   in two passes, every pair's first stage before any pair's second.

The scan and the matrix route are bit-identical (docs/design.md, "When the
permutation prefix scan pays, and when it does not"), so neither change can
move a result. **Estimated, not measured**: with about 2% of an all-pairs
gene's 4,993 targets escalating, stage 2's demand is about 100 targets of
about 950 cells, nearly three times what `SCAN_BREAK_EVEN` asks of a scan
of `m = 4,376`. A cis gene, with about 147 targets, stays on the matrices.

### Note on the performance figures

`README.md`'s performance table does not reproduce. Running
the synthetic benchmark the table cites -- 586,309 cells / 292 genes /
3,026 targets / 34,177 pairs -- took **11.0 minutes** (662 s) against the
table's **~1 hour**. (That script has since been removed: its constants were
copied from the real day0_grna20 dataset, which we now hold, so simulating it
was pointless.)

| | this run | README table |
|---|---|---|
| total | **11.0 min** | ~1 hour |
| peak RSS | 13.88 GB | not recorded |
| swaps | 0 | not recorded |
| stage 1 / stage 2 pairs | 33,491 / 686 | not recorded |

It was **not** R sceptre: the table breaks down by pysceptre's own function
names, and this is pysceptre's own benchmark script reproducing the same
shape, with `fit_all_targets` dominant in both.

Of the ~49-minute gap, about 5.6 minutes is attributable to code -- #6 made
the per-pair statistic 3.4x faster, and the table allots that stage 8 minutes.
The rest is almost certainly the machine, and specifically its memory:

- The benchmark needs **~14 GB peak**. On a 16 GB VM that is borderline and on
  anything smaller it swaps, which is slow enough to explain a 5x gap on its
  own. This run recorded `0 swaps` only because the machine has 39 GB.
- That run also predates #12/#13, when `fit_all_targets` was unbounded and
  measured 13.1 GB by itself over 586k cells. A constrained VM would have
  swapped hardest in exactly the stage the table singles out as slowest
  (48 of ~60 minutes), while the much smaller gene fit stayed fast. Bounding
  it has addressed the worst of that.

The table is left as it stands rather than overwritten: it records someone's
real measurements, and replacing them with numbers from different hardware
would trade one unattributed table for another. What it needs is the hardware
it was measured on, or a re-run somewhere documented. This run was a 14-core
Apple silicon laptop with 39 GB.

## Tier 3 -- release

- ~~**T3.1 PyPI publish.**~~ **done.** `release.yml` publishes through trusted
  publishing, and `v0.1.0` is out. It fires on a GitHub **Release**, not on a
  tag push, so a branch or a tag alone cannot publish.
- **T3.2** `py.typed` marker.
- **T3.3** CHANGELOG.
- **T3.4 Parquet/zarr for the export.** The scripts currently write raw
  float64 `.bin` blobs with `.txt` sidecars for labels, which carries no dtype,
  shape, or column metadata. Zarr for the matrices, parquet for the tabular
  files.
- **T3.5 Docs site on GitHub Pages, built by Actions. -- DONE.**

  `mkdocs.yml`, the seven pages under `docs/` and `.github/workflows/docs.yml`
  are in place, `mkdocs build --strict` passes, and the repository is public,
  so the `deploy` job can run. The `build` job runs on every PR regardless.

  Documentation of the *software*. The manuscript now lives in its own
  repository and `CLAUDE.md` is contributor instructions -- neither is
  documentation, so neither is in scope, and the two non-documentation
  files still under `docs/` are excluded by an explicit list rather than
  by a glob that happens not to reach them today.

  Pages, as built:

  - **Home** -- what it is, and the one-paragraph version of why it exists.
  - **Installation** -- the `uv` and `pip` paths, the `fast` and `io` extras
    and what each buys, and the Python versions actually tested.
  - **User guide** -- `run_discovery_analysis` end to end on a small example,
    the calibration and power checks, and how to read the result frame.
    Largely a lift of `README.md`, which stays the canonical source.
  - **Tutorials** -- placeholder to begin with. `TUTORIAL.md` is the seed;
    the obvious additions are a real screen end to end and the
    scanpy/MuData interop path.
  - **API reference** -- generated from docstrings, and the part worth
    building. They carry the *why* of each port decision: what R does, why
    this differs, what was measured. That is exactly what a user cannot get
    from a signature and can currently only reach by reading source.
  - **Scope and limitations** -- lifted from `README.md`, because the fastest
    way to mislead someone is to let them assume the unimplemented paths
    work.

  `mkdocs-material` with `mkdocstrings[python]`. Deploy with
  `actions/deploy-pages` on push to `main`, in a workflow separate from
  `ci.yml` so a docs failure never blocks a merge.

  Two project rules that reach the site:

  - Publishing docstrings publishes their measured numbers, so "docs
    accuracy is a hard rule" starts applying to the site, and a stale figure
    becomes a public claim rather than an internal note.
  - `[tool.ruff.format]` excludes `*.md` because formatting rewrites the
    hand-aligned snippets in `README.md` and `TUTORIAL.md`. The docs
    pipeline must render markdown, never rewrite it.

  `README.md` and `TUTORIAL.md` remain canonical: the installation, guide,
  scope and tutorial pages **include their sections by marker**
  (`pymdownx.snippets`) rather than copying them, so the two cannot drift.
  `--strict` fails the build on a broken link, which is what makes a
  source-to-docs pointer verifiable rather than aspirational.

  An obvious eighth page, not built: **Validation**. `README.md` has the
  section and the docs link out to it on GitHub; it was left out only
  because it was not on this list.

- **T3.6 Move design rationale out of the source and into the docs. --
  STARTED.**
  Docstrings describe the function; the reasoning and the measurements go to
  the documentation, with a one-line pointer left in the code wherever a
  choice would otherwise look arbitrary. Source should read as code.

  `docs/design.md` is the home, with stable anchors for the pointers to
  point at. Done so far, because the API reference would otherwise have
  published a figure known to be false: `parallel_backend`,
  `gene_job_backend` and `_THREAD_ABOVE_N_CHUNKS` in `pipeline/discovery.py`.

  Remaining, a module at a time rather than as a sweep: the rest of
  `pipeline/discovery.py`, `glm/irls.py` and
  `test_statistic/score_stat.py` carry the most. Each move should check the
  pointer still lands where the reasoning went -- `mkdocs build --strict`
  checks the link, not the meaning.

## Tier 5 -- exploratory (low priority)

### T5.1 GPU support for the heavy stages -- TABLED

Tabled deliberately, not forgotten: profiling the CPU path removed most of the
case for it.

The item was written when `docs/ROADMAP.md` and `README.md` both put
`fit_all_targets` at ~48 minutes, i.e. 80% of a one-hour run -- a big enough
prize to justify a GPU port. Measured at the benchmark's own scale (586,309
cells, p=6), that stage is about **5.5 minutes**, so the ceiling on *any*
parallelization of it is minutes rather than tens of minutes.

CPU-side measurements that closed the case:

| stage | measured (586k cells) | what the old table claimed |
|---|---|---|
| `fit_all_genes` | 0.5 min (292 genes) | 5.4 min |
| `fit_all_targets` | 5.5 min (2,875 targets) | 48 min |
| per-pair statistic | 3.1 min (34,886 pairs, stage-1) | 8 min |

Thread-level parallelism was also measured and is weak: 2.9x at 8 workers,
because the numba counting sort and numpy's `Generator` both hold the GIL.
Real parallelism would need processes plus `shared_memory` for the response
and covariate matrices -- plausibly ~3x end to end on 14 cores, and still the
first thing to try before any accelerator.

If this is ever revisited, the constraints recorded earlier still hold:
generate draws on-device (they are the large object), VRAM makes T1.1
streaming a prerequisite, `threadpool_limits(1)` is CPU-BLAS-specific and does
not carry over, and the CPU fallback must keep working via the same optional
extra pattern numba uses.

**2026-10-27.** A CUDA route for complete gene-by-target families now
exists outside this repository, in Eugene Katsevich's experimental branch
(`ekatsevi/pysceptre`, `codex/gasperini-allpairs-gpu`, after 0.6.0). It is
left there for now. As written its CRT route allows at most 16 design
columns and keeps every draw bank on the device (its
`docs/gpu-cartesian.md`), so it does not reach T2.7's screen. Its main ideas
need no GPU and are in T2.7 (gene blocks) and T2.10. Revisit once those and
T2.8 are measured.

### Ideas from rapidglm (T5.2 to T5.4)

Found on 2026-12-15 while reading the docs of
[rapidglm](https://github.com/morphic-bio/rapidglm) 1.7.0 (commit `bfa4ae1`,
MIT): its `METHODS.md` ("Resampling", "Mergeable null start") and its
`docs/SCEPTRE_*.md` and `docs/CRT_STEPS.md`. Only the docs were read, not its
C++ source, and no rapidglm figure below was reproduced here. Most of its
speed-ups pysceptre already has: draws shared by a target's genes (its opt-in
`reuse_draws`, sceptre's own law and pysceptre's default), streams keyed by
target, O(inclusions) CRT sampling, and a stage-1 pass in cache-sized blocks
of cells. Its 5.6 to 6.1x is against R sceptre on its own machine, at a
discovery Jaccard of 0.85 to 0.90 with R; no comparison with pysceptre
exists. Code ported from it needs a `THIRD_PARTY_LICENSES` entry.

### T5.2 First-stage early stop in discovery, opt-in -- IDEA

`run_trans_analysis` already ends a pair's first stage once it cannot
escalate (`p_exact_below`, checked every `block_rows = 32` resamples) and
reports `p_value` NaN with a `p_value_floor`. Discovery needs a p-value for
BH, so the idea is rapidglm's `sequential_screen`: report the Besag-Clifford
sequential p-value h/l (two-sided: twice the side that stopped), raised to at
least the smallest p-value a full stage-1 stop can give. A pair that
escalates keeps today's result exactly; a stopped pair's p-value is valid
but is no longer sceptre's, so this is an option, never the default.
Unmeasured: rapidglm turns off its batch scoring in this mode, and
pysceptre's stage 1 reads draws in cell order ("One stage-1 pass per gene
job" in `docs/design.md`), so the gain is not known.

### T5.3 Warm start for the NT-cells per-pair refit -- IDEA

The NT-cells path refits each pair's GLM from scratch, as R does.
rapidglm's "mergeable null start" fits the gene once on all cells, then
starts each pair from that fit: one Fisher-scoring step and one Newton step
in log theta from the pair's totals (the NT cells' totals summed once per
gene), then Newton refinement to the same convergence criteria, and a cold
fit as fallback. rapidglm reports 2.3x on that path with KS acceptance of the
skew-normal fit and 1.25x with its stricter default (Replogle K562 pilot, 16
threads). The IRLS on `dev` takes no starting coefficients;
`relaxed-discovery` has a warm start for the binomial fits only. Results
agree to convergence tolerance, not bit for bit, so it belongs on the relaxed
branch; `test_low_moi_vs_r.py` compares coefficients at `rtol=1e-6`.

### T5.4 Check the skew-normal tail on real discoveries -- IDEA

A finding, not a speed-up. On 100 Gasperini targets x 7,418 genes rapidglm
counted the tail over 1 to 4 million draws for 26 pairs. For 7 of them, all
with positive statistics where the null has a heavy right tail, the p-value
of the KS-accepted skew-normal fit was 8 to several thousand times too small,
and sceptre 0.99.0 called 5 of the 7 discoveries. Its default since 1.0.0 is
a stricter tail check (`fit_check=strict`, `METHODS.md`, "Resampling").
The first step is cheap: repeat the tail count on pysceptre's own
discoveries. Changing the acceptance rule would depart from sceptre and is a
decision for the paper, not a port.

## Tier 4 -- scope extensions

Reprioritised: the preprint now drives this tier. The calibration check is
committed; the rest waits on dataset and scope decisions tracked in
`status.md` in `pysceptre-paper` (private).

Each changes what the package is. Listed, not sized -- these need a scientific
call on whether they are wanted.

| Item | Ports | Why it matters |
|---|---|---|
| **Calibration check** | `run_calibration_check` | **COMMITTED -- required for the preprint.** Establishes that p-values are calibrated rather than merely concordant with R. Reuses the existing engine unchanged; only negative-control target construction and reporting are new. See `status.md` in `pysceptre-paper` (private). |
| Positive-control pairs | PC pair handling | R sizes `B3` off `max(discovery, positive_control)`; we collapse that for lack of a PC set. |
| `singleton` gRNA integration | `grna_integration_strategy` | Currently union-only. |
| `permutations` mechanism | permutation resampling | Would make `B3=24999` meaningful. |
| Covariate-matrix builder | `model.matrix()` equivalent | Explicitly out of scope today. |
| gRNA assignment | `assign_grnas` | **DONE.** sceptre's three methods (mixture, thresholding, maximum) and, not from sceptre, fishash are ported and validated against their R, behind one `assign_grnas` entry point with sceptre's default. An evaluation against Gaussian mixtures and the lab's CMO procedure runs from `scripts/fishash_eval/`. |
