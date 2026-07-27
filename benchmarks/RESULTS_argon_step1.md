# Argon step-1 retrieval benchmark — results

Run 2026-07-27 on the machine described in `HANDOFF.md`. Reproduce with:

```bash
PYTHONPATH=/Users/manor/VSCode/gasfir/src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python benchmarks/argon_step1_legacy.py
```

```bash
PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python benchmarks/argon_step1_jax.py
```

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python benchmarks/compare_argon_step1.py
```

Dataset: 20 Argon pulses, `FWHM_OC == 2 and wavel < 1000`, seed 42 → 220–920 nm,
5.0e13–1.7e14 W/cm². Free: `a0, a2, a3`. `dt = 2`, `dT = 0.5` both sides.

Provenance: commit `4e6f15a` (kernel helicity weighting, fittable
`m_eff`/`alpha_pol`) landed from another session while this benchmark was
running. Re-checked at that commit: `chi2_start` is unchanged at
`1.240554e+04` and the warm residual is 58.6 ms against the 57.3 ms recorded
below, so the numbers here are valid at HEAD. Expected — the helicity term is
structurally zero at `n_pol = 1`, and this run uses `m_eff = 1`,
`alpha_pol = 0`.

## Validity of the comparison

χ² at the common start point agrees to 5 significant figures — legacy
`1.240565e+04`, JAX `1.240554e+04` (1e-5 relative, consistent with the
fast-math floor documented in `test_equivalence.py`). The two sides are
evaluating the same model, so the timings compare like with like.

The two CMA-ES drivers are also verified identical, not merely similar:
`check_cma_parity.py` runs legacy `gasfir.retrieval.run_global_search` and
`argon_config.run_cma` on a synthetic objective and gets bit-identical results
(301 evals, same `f`, same `x`). The legacy side drives the real
`run_global_search`; only the JAX side uses the mirrored copy, because
`gasfir.retrieval` needs `lmfit` and the numba kernels.

## Headline

| | legacy (numba) | gasfir-jax |
|---|---|---|
| precompute (Layers 1+2) | **0.5 s** | 7.95 s |
| first residual (JIT/XLA) | **0.09 s** (cached) | 10.02 s |
| residual, warm, median of 10 | 73.1 ms | **58.8 ms** (1.24×) |
| CMA-ES, 301 evals | 21.7 s (72 ms/eval) | **19.5 s (65 ms/eval)** |
| best red-χ² | 561 | 561 |
| **end-to-end, per run** | **22.3 s** | 37.5 s |

**JAX wins per evaluation and loses the run, by more than first measured.** It
is ~1.2× faster per residual but pays ~17 s more fixed cost *every run*, so
break-even sits somewhere around **1200–2300 evaluations** depending on which
per-eval estimator you use. A 300-eval step-1 on 20 pulses is nowhere near it.

Two asymmetries drive this and both were missed in the first pass:

- **Legacy's JIT is disk-cached.** `kernels.py` uses `@njit(..., cache=True)`
  at 8 sites, so the 2.39 s first-residual cost is paid once *ever*, not once
  per run; steady state is 0.09 s. JAX recompiles on every process start
  because no persistent compilation cache is configured. Setting
  `jax_compilation_cache_dir` would claw back most of the 10 s and is the
  single cheapest win available.
- **The per-eval gap is smaller than the run-to-run noise was.** See below.

### Timing noise — read this before quoting any speedup

The first legacy run measured 27.2 s / 90 ms per eval; an identical rerun
measured 21.7 s / 72 ms, a 25 % swing on a bit-identical computation (same 301
evaluations, same χ² to all digits). The effect being measured is comparable in
size to the noise, so single-run wall clocks are not trustworthy here.

Repeated warm-residual timing (n = 10 each, same machine, same session):

| | min | median | max |
|---|---|---|---|
| legacy | 69.7 ms | **73.1 ms** | 78.3 ms |
| gasfir-jax | 54.6 ms | **58.8 ms** | 69.8 ms |

That gives **1.24×**, not the 1.37× quoted from the first run — which had
compared legacy's slowest sample against a near-median JAX one. Per-evaluation
inside the search the gap is narrower still (72 vs 65 ms, 1.11×), since JAX
carries ~6 ms of Python/CMA bookkeeping per evaluation that legacy does not.

Anything below ~1.3× on this machine needs repeated runs to claim at all.

## Global search

| run | evals | wall | ms/eval | red-χ² |
|---|---|---|---|---|
| legacy CMA-ES | 301 | 21.7 s | 72 | 561 |
| jax CMA-ES | 301 | 19.5 s | 65 | 561 |
| jax DE | 448 | 28.6 s | 64 | 607.7 |
| jax multi-start GN | 305 | 63.8 s | 209 | 561 |

Budget-matched at 301 evaluations: legacy CMA 561, JAX CMA 561, JAX DE 608.2.

Time to red-χ² ≤ 572.2 (2 % above best): legacy CMA **13.6 s**, JAX CMA
**6.8 s**, JAX DE never. Within a common 20 s: legacy 561.3, JAX CMA 561,
JAX DE 608.2.

The CMA-ES trajectory is seeded and identical on both sides, so the χ² sequence
is the same and only the time axis differs — the 2× on time-to-target is just
the per-eval ratio compounded over the evaluations needed, and inherits the same
noise caveat. Both framings still agree on ordering: JAX CMA-ES gets there
first, legacy CMA-ES second, DE never.

### DE got *more* budget and still lost

`init="sobol"` makes scipy round the DE population up to the next power of two
(`popsize * n = 45 → 64`), so `maxiter=6` costs 448 evaluations, not the 315
`argon_config` targets — 1.49× CMA's budget. DE still finished at red-χ² 607.7
against CMA's 561, and never reached the CMA optimum. On a 3-parameter problem
with a boundary minimum, CMA-ES is simply the better tool; the handoff's
decision to skip legacy DE costs nothing.

### The minimum sits on a boundary

Both CMA runs and GN drive `a3` to its lower bound 0 (legacy 0.0054, JAX 4.6e-7,
GN exactly 0.0) with `a0 ≈ 13.3–13.4`, `a2 ≈ 2.96`. DE's `a3 = 2.55` is just a
worse point, not a second basin. Any polish step should either free the bound or
drop `a3`.

## Bucketing by pulse duration

Rows sorted by FWHM (a.u.) and cut into 4 contiguous groups, one `Grid` each:

| bucket | pulses | wavelength | grid | elems/pulse |
|---|---|---|---|---|
| 0 | 5 | 220–390 nm | 581 × 290 | 0.17 M |
| 1 | 5 | 420–570 nm | 847 × 423 | 0.36 M |
| 2 | 5 | 610–720 nm | 1069 × 534 | 0.57 M |
| 3 | 5 | 780–920 nm | 1365 × 682 | 0.93 M |

Total kernel work 10 M elements against 19 M for a single shared grid — a
**1.84× reduction**, and it removes the memory ceiling that OOM-killed the
earlier 100-point run. With `chunk_size=4` the run never came close to trouble.

This is the structural point from `HANDOFF.md` §4.2: legacy sizes its grid per
pulse for free, `vmap` needs one shared grid, and bucketing is how JAX buys most
of that back. It does not fully close the gap — within a bucket, the shorter
pulses still ride the bucket's widest grid — so more buckets would recover more,
at the cost of one XLA compilation each.

## Exact Jacobian

`jacfwd` over the full residual: 292 ms for a (20, 3) Jacobian, 5.1× a residual
evaluation, against 344 ms for the 6 evaluations a central difference would
need. So it is *cheaper* than central FD and exact — but multi-start GN still
took 63.8 s for 8 starts (305 residual evals plus 8 × ~12 Jacobians) to land on
the same red-χ² 561 that CMA-ES found in 19.5 s. On 3 parameters GN's per-start
overhead is not repaid. Its value should show up on the full parameter set
(`a0…a6`), where CMA-ES scales badly and gradients do not.

## Bug found in legacy `retrieval.py` — now fixed

`run_global_search`'s DE branch was broken. `_scalar_objective` denormalised its
argument, but the DE call passed the **physical** bounds:

```python
de_res = differential_evolution(_scalar_objective, bounds=bounds, ...)
```

so DE's `u ∈ [1, 40]` for `a0` became `theta = 1 + 39u ∈ [40, 1561]` — an
interval *disjoint* from the intended `[1, 40]` except at the endpoint — and
lmfit then silently clamped every sample back to 40. Measured on a synthetic
objective with a known minimum: all 315 evaluations sat at `a0 = 40.0` exactly
(`unique = 1`), and the reported optimum `a0 = 38.88` was a value never
evaluated. `a2`/`a3` fared little better: 4/5 of their range clamped to the
upper bound, the live fifth compressed 5×, and reported values off by a factor
of `width`. Nothing raised — the clamp that should have been the tripwire is
what hid it.

**Fixed** in `/Users/manor/VSCode/gasfir`: `_scalar_objective` is physical
again, and a `_scalar_objective_norm` wrapper applies `_denormalise` at the
CMA-ES call site only. Verified both ways —

- CMA-ES bit-identical before and after (`check_cma_parity.py`: 301 evals,
  `f = 2.083618754e-05`, same `x` to 8 decimals; and the real Argon run returns
  χ² `9.537126e+03` with identical `a0/a2/a3` digits).
- DE recovers the true minimum: `[12.76, 1.71, 3.84]` against truth
  `[12.3, 1.7, 3.9]`, error 0.46, with `a0` now sampled at 261 distinct values
  over `[1.32, 39.60]` — versus error 26.6 before.

Any historical legacy result produced with `method="differential_evolution"` is
suspect, not merely slow.

Separately, `run_global_search` never sets `opts["seed"]`, so legacy CMA-ES
defaults to `seed='time'` and is irreproducible run to run. The benchmark pins
it with a documented constructor shim (`argon_step1_legacy.pin_cma_seed`) rather
than editing the legacy repo; this changes which points are visited, not how
many or how costly.

## Where the JAX time actually goes

JAX's ~17 s of per-run fixed cost splits two ways, and both are addressable:

1. **XLA compilation, 10.0 s.** Paid on every process start only because no
   persistent cache is set. `jax.config.update("jax_compilation_cache_dir",
   ...)` should recover most of it, and would put JAX on the same footing as
   legacy's `cache=True` numba. Cheapest available win; do this first.
2. **Precompute, 7.95 s = 398 ms/pulse**, against the ~12 ms/pulse
   `HANDOFF.md` §7 quotes for Layer 1. A 30× discrepancy that wants profiling.

Together they are worth far more than any optimiser tuning: the per-eval gap is
only ~7–14 ms, so fixed cost dominates everything below ~1000 evaluations. Fix
both and JAX wins this benchmark outright; fix neither and it loses at any
realistic step-1 budget.
