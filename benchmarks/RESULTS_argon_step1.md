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
| precompute (Layers 1+2) | **0.67 s** | 7.95 s |
| first residual (JIT/XLA) | **2.39 s** | 10.02 s |
| residual, warm (20 pulses) | 78.4 ms | **57.3 ms** (1.37×) |
| CMA-ES, 301 evals | 27.2 s (90 ms/eval) | **19.5 s (65 ms/eval)** |
| best red-χ² | 561 | 561 |
| **end-to-end cold start** | **30.3 s** | 37.5 s |

**JAX wins per evaluation and loses the run.** It is 1.39× faster per residual
but pays 14.9 s more fixed cost, so at this problem size it only comes out ahead
past **583 evaluations**. A 300-eval step-1 on 20 pulses is below break-even.

That flips as soon as the budget or the dataset grows — both fixed costs are
one-off, and the per-eval gap widens with pulse count — but it is the honest
answer for the benchmark as specified.

## Global search

| run | evals | wall | ms/eval | red-χ² |
|---|---|---|---|---|
| legacy CMA-ES | 301 | 27.2 s | 90 | 561 |
| jax CMA-ES | 301 | 19.5 s | 65 | 561 |
| jax DE | 448 | 28.6 s | 64 | 607.7 |
| jax multi-start GN | 305 | 63.8 s | 209 | 561 |

Budget-matched at 301 evaluations: legacy CMA 561, JAX CMA 561, JAX DE 608.2.

Time to red-χ² ≤ 572.2 (2 % above best): legacy CMA **17.5 s**, JAX CMA
**6.8 s**, JAX DE never. Within a common 20 s: legacy 565.8, JAX CMA 561,
JAX DE 608.2.

So the two framings agree here, which is the less interesting outcome but the
cleaner one: JAX CMA-ES reaches the same optimum in 2.6× less search time.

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

## Bug found in legacy `retrieval.py`

`run_global_search`'s DE branch is broken. `_scalar_objective` (line 748)
denormalises its argument, but the DE call at line 761 passes the **physical**
bounds:

```python
de_res = differential_evolution(_scalar_objective, bounds=bounds, ...)
```

so DE searches a box `width` times too large (`a0` up to `1 + 40*39 ≈ 1561`
instead of 40) and the returned `de_res.x` is written back to `params` without
being denormalised — the reported optimum is not in physical units. The CMA-ES
branch is correct; only DE is affected. Introduced when normalisation was added
for CMA-ES. Not exercised by this benchmark (legacy runs CMA only).

Separately, `run_global_search` never sets `opts["seed"]`, so legacy CMA-ES
defaults to `seed='time'` and is irreproducible run to run. The benchmark pins
it with a documented constructor shim (`argon_step1_legacy.pin_cma_seed`) rather
than editing the legacy repo; this changes which points are visited, not how
many or how costly.

## Where the JAX time actually goes

The 7.95 s precompute is 398 ms/pulse, against the ~12 ms/pulse `HANDOFF.md` §7
quotes for Layer 1. That is the single biggest lever on the end-to-end number —
closing it would move break-even from 583 evaluations to well under 200 and make
JAX win the benchmark outright. Worth profiling before any further optimiser
work.
