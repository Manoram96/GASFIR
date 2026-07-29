# Argon step-1 retrieval: legacy GASFIR vs GASFIR-JAX

Superseded numbers from earlier revisions of this file are listed in
[Corrections](#corrections) rather than deleted, because two of them were quoted
for a while and the reason they were wrong is the most useful thing here.

Reproduce with:

```bash
PYTHONPATH=/Users/manor/VSCode/gasfir/src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python benchmarks/argon_step1_legacy.py
PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python benchmarks/scan_retrieval.py --medium Ar
```

---

## How to measure this at all

**Wall-clock ratios between two processes on this machine are not usable.** It
drifts up to 2x, and a heavyweight run leaves the machine warmer for whatever
follows. Three protocols were tried:

| protocol | verdict |
|---|---|
| legacy in one process, JAX in another | **useless** — produced both the most flattering and the harshest numbers in this file |
| alternating processes (interleaved) | direction reliable, magnitude inflated ~1.4x by mutual heating |
| in-process, per-evaluation, with before/after baselines | **the only stable one** |

Instrumented in-process, both implementations drift ~1.12x over 88 sustained
evaluations, so the drift cancels in the ratio. Everything quoted below as a
ratio uses that protocol; anything else is labelled.

## Validity: the two sides compute the same model

chi2 at a common start point agrees to 5 significant figures — legacy
`1.240565e+04`, JAX `1.240554e+04`, i.e. 1e-5 relative, consistent with the
fast-math floor documented in `test_equivalence.py`.

The CMA-ES drivers are verified identical, not merely similar:
`check_cma_parity.py` runs legacy `run_global_search` against the port's driver
on a synthetic objective and gets the same evaluation count and optimum. That
check exists because it caught a real bug — see
[CMA-ES parity](#cma-es-parity-bug-fixed).

## Headline

51 pulses, `I = 1e14 W/cm2`, 2-cycle, CEP 0, 200-1200 nm every 20 nm.
88 CMA-ES evaluations, 4 free parameters, **matched accuracy**.

| | baseline before | per-evaluation | baseline after | drift |
|---|---|---|---|---|
| legacy, uniform dT=0.125 | 1382 ms | **1516 ms** | 1550 ms | 1.12x |
| JAX, spectral dT + `exact_window` | 989 ms | **1055 ms** | 1089 ms | 1.13x |
| ratio | 1.40x | **1.44x** | 1.42x | — |

JAX is **1.44x faster per evaluation**, at slightly *better* accuracy
(8.26e-4 vs 8.95e-4 max relative error against a dT=0.03125 reference) on
**40 % less work** (87.2M vs 146.2M kernel elements).

This is a reversal. At uniform dT, JAX is **slower**:

| configuration | JAX vs legacy |
|---|---|
| uniform dT, 20 pulses 200-390 nm | 2.4x slower |
| uniform dT, 20 pulses 220-920 nm | 1.7x slower |
| uniform dT, 51 pulses 200-1200 nm | 1.54x slower |
| **spectral per-bucket dT, 51 pulses** | **1.44x faster** |

## Why the reversal: dT is the one axis legacy cannot use

Legacy computes `dT_val = min(cap, dT_val)` inside its pulse loop
(`kernels.py:910`), so `dT` only ever *decreases*: one batch gets the finest
value any pulse needs. On a 200-1200 nm scan the 200 nm pulse pins it at 0.125,
which over-resolves the 1200 nm pulse by 2.3x — and 76 % of the work lives in
the four longest-wavelength buckets.

JAX buckets have independent grids, so each takes its own `dT`
(`grids.dT_for_pulses`): 0.118 for the short bucket, 0.25 for 1100-1200 nm.

`dT_required` scales as **lambda^0.409**, fitted to six wavelengths with clean
second-order convergence (p = 2.13 at every one):

| lambda | dT for 1e-3 rel. error |
|---|---|
| 200 nm | 0.1386 |
| 400 nm | 0.1974 |
| 800 nm | 0.2560 |
| 1200 nm | 0.2824 |

The wavelength is taken as the **p90 cumulative-power percentile** of
`|E(omega)|`, not the peak or the carrier, so it is defined for measured,
chirped or multi-colour fields. Peak/centroid/p50 track the *red* component of
a two-colour field and under-resolve the blue by 1.2-1.4x; the spectral edge
over-corrects by 14 % on narrowband pulses. p90 lands within 2 % on 800+400 nm
and is 3-8 % conservative on narrowband — the safe direction.

Requires `exact_window=True`: the law freely picks `dT = dt/m` with odd `m`, and
in legacy integer-snapped mode only even `m` is safe (odd `m` leaves the
truncated `t_min` on a half-lattice point, `nmin` rounds, and every gathered
field lands up to `dT/2` from where `t_grid` says the ionization moment is).

## Where JAX still loses, and where the gap is not closable

Two measured components, at uniform dT:

- **Codegen.** 22.1 ns per *valid* kernel element (XLA) vs 15.9 ns (numba) —
  **numba is 1.39x faster at the same arithmetic**. Legacy compiles with
  aggressive fast-math (`reassoc`, `arcp`, `nsz`) that XLA does not reproduce;
  that is the documented source of the 1e-8 agreement floor.
- **Shared grid.** 4.53M valid elements vs legacy's 4.00M (1.13x), because
  `vmap` needs one grid per bucket while legacy sizes `dt`/`dT` per pulse.

1.39 x 1.13 = 1.57x, matching the large-set measurements. Neither is closable by
restructuring *how much* is computed — only by fast-math flags (untried) or by
giving up shared grids.

### Cost tracks valid elements, not total

Half of the `(n_T, n_t)` rectangle is masked: validity needs
`Ti <= min(tj, 2N - tj)`, a tent in `t`. A `t`-blocking scheme was built to skip
it, was bit-exact, cut element count 1.6x — and **produced no speedup at all**:

| blocks | total elements | valid | time | ns/total | ns/valid |
|---|---|---|---|---|---|
| 1 | 9.05M | 4.53M | 102.7 ms | 11.4 | **22.7** |
| 8 | 5.62M | 4.53M | 100.0 ms | 17.8 | **22.1** |

Time per *valid* element is constant while time per *total* element jumps: the
masked half was already nearly free, because its clipped indices all hit the
same few cache lines. The refactor was reverted. Counting elements is not
counting cost.

## Global search

| run | evals | red-chi2 | note |
|---|---|---|---|
| legacy CMA-ES | 301 | 561 | |
| JAX CMA-ES | 301 | 561 | agrees with legacy |
| JAX DE | 448 | 607.7 | **1.49x more budget, still worse** |
| JAX multi-start GN | 305 | 561 | 8 Sobol starts |

`init="sobol"` makes scipy round the DE population to the next power of two
(`popsize * n = 45 -> 64`), so `maxiter=6` costs 448 evaluations, not 315. DE
still lost. On a 3-parameter problem CMA-ES is simply the better tool, so the
decision to skip legacy DE costs nothing.

### Exact Jacobian

`jacfwd` over the residual: 292 ms for a (20, 3) Jacobian, 5.1x a residual,
against 344 ms for the 6 evaluations a central difference needs. Cheaper than
FD *and* exact. But multi-start GN still took 63.8 s for 8 starts to reach the
same red-chi2 561 that CMA-ES found in 19.5 s — on 3 parameters the per-start
overhead is not repaid. Its value should appear on the full `a0...a6` set.

Reverse mode is the wrong tool here and by a wide margin:

| operation | time | x residual |
|---|---|---|
| residual | 229 ms | 1.0 |
| `jacfwd(residual)` | 1137 ms | 5.0 |
| `jax.grad(chi2)` reverse | 7279 ms | **31.8** |
| `jax.hessian(chi2)` | 168 s | **735** |

Reverse mode tapes the whole `(n_T, n_t)` kernel while the parameter vector is
3-7 long. This is why the port uses forward mode throughout, never forms the
Hessian (`J^T J` gives the covariance at 1.14 s), and samples without gradients.

## Bucketing by pulse duration

Rows sorted by FWHM and cut into contiguous groups, one `Grid` each. On the
20-pulse set: 10M kernel elements against 19M for a single shared grid — a
**1.84x reduction**, and it removes the memory ceiling that OOM-killed an
earlier 100-point run.

It does not fully close the per-pulse-sizing gap: within a bucket the shorter
pulses still ride the bucket's widest grid. More buckets recover more, at one
XLA compilation each.

## Best-fit parameters

51-pulse 1e14 scan, `a0, a1, a2, a3` free, `a4 = 0`, `a5 = a6 = 1`, `E_g` fixed:

| | value | 1-sigma | legacy stored |
|---|---|---|---|
| a0 | 16.508 | 5.14 | 16.4 |
| a1 | **4.469** | 1.67 | **4.4** |
| a2 | 2.754 | 1.13 | 2.8 |
| a3 | **2.651** | 1.53 | 2.6 |

**All four stored constants fall inside the fitted 1-sigma intervals.** An
independent fit on a different dataset reproduces the published set — which is
what `cleanest_value` formalises: those constants were never measured to those
digits, they are the simplest values the error bars could not exclude.

Out-of-sample validation on the interleaved 10 nm offsets (50 pulses, never
fitted): red-chi2 **253.5** against in-sample **279.8**, ratio 0.91. Better out
of sample than in — no overfitting, and the wavelength dependence genuinely
interpolates.

The absolute red-chi2 of ~280 is the model misfitting by ~17x the assumed 1 %
sigma. That is a statement about GASFIR on Argon, not about the pipeline.

## Two bugs found in legacy `retrieval.py`

**DE branch searches the wrong box.** `_scalar_objective` denormalises its
argument, but the DE call passes *physical* bounds, so `u in [1, 40]` for `a0`
becomes `theta = 1 + 39u in [40, 1561]` — disjoint from the intended box except
at one endpoint — and lmfit then silently clamps every sample to 40. Measured on
a synthetic objective with a known minimum: all 315 evaluations sat at
`a0 = 40.0` exactly (`unique = 1`), and the reported optimum `a0 = 38.88` was a
value never evaluated. Nothing raised; the clamp that should have been the
tripwire is what hid it.

Fixed in `/Users/manor/VSCode/gasfir`: `_scalar_objective` is physical again and
a `_scalar_objective_norm` wrapper applies the transform at the CMA-ES call site
only. CMA-ES verified bit-identical before and after (301 evals,
`f = 2.083618754e-05`, same `x` to 8 decimals); DE now recovers
`[12.76, 1.71, 3.84]` against truth `[12.3, 1.7, 3.9]`, error 0.46 against 26.6.

**Any historical legacy result using `method="differential_evolution"` is
suspect, not merely slow.**

**CMA-ES is unseeded.** `run_global_search` never sets `opts["seed"]`, so `cma`
defaults to `'time'` and the run is irreproducible. The benchmark pins it with a
documented constructor shim rather than editing the legacy repo.

## CMA-ES parity bug (fixed)

The port's `run_global_search` originally used `es.optimize(obj)`. That is *not*
equivalent to legacy's explicit `ask`/`tell` loop: it goes through
`ask_and_eval`, which resamples infeasible or non-finite candidates, so the
trajectory diverges and the evaluation count stops matching what the objective
saw. Same seed and budget gave chi2 **2.15e4** against legacy's **9.57e3** until
this was made a plain loop.

## Plateau rule truncates unconverged runs

Inherited verbatim from legacy (`retrieval.py:844-859`). At dT=0.125 it fired at
175/301 evaluations and returned `a3 = 0.559`, red-chi2 566.6 — worse than the
560.8 reachable at `a3 = 0` on the same grid. It silently reports an
unconverged point as final. Either loosen `PLATEAU_THR` or print
"stopped on plateau" prominently.

## a4 is numerically hazardous below -1.5

`a4` enters as `term0**(1.5 + a4)`, and `term0 ~ i/T`, so the pre-exponential
goes as `T^-(1.5+a4)`: below `a4 = -1.5` the exponent flips sign and the tail
*grows* with T.

| a4 | exponent | chi2 (200-260 nm) | chi2 (1140-1200 nm) | non-finite |
|---|---|---|---|---|
| 0 | 1.5 | 3.02e4 | 3.80e4 | 0 |
| -1.5 | 0.0 | 4.38e6 | 3.41e4 | 0 |
| -3.0 | -1.5 | 2.74e10 | 7.42e8 | 0 |
| **-5.0** | **-3.5** | **inf** | **inf** | **1/4, 2/4 pulses** |

A `[-5, 5]` box therefore contains unusable territory. The verbose mode reports
every non-finite evaluation with the parameters that caused it, and the global
search returns `inf` rather than `nan` (`cma` treats `nan` as "unevaluated" and
can stall). That hard reject is safe only because CMA-ES is derivative-free.

## a1 has a resolution floor, not a physical one

`term0 = (a1 + iT)/(T^2 + a1^2)` is `0/0 = NaN` at `a1 = 0, T = 0`, and its peak
has half-width `a1`, so resolving it needs `dT <~ a1/4`. At dT=0.125 that is
`a1 >~ 0.5`; at `a1 = 1.1, dT = 0.5` the measured relative error is **884**.
So an `a1` lower bound is a statement about `dT`, not about physics — searching
lower requires proportionally finer `dT`.

## Where the JAX fixed cost goes

Two per-run costs, both addressable:

1. **XLA compilation.** Paid every process start unless a persistent cache is
   configured; `_compilation_cache.py` now does. Legacy's numba is disk-cached
   (`cache=True` at 8 sites), so its 2.39 s JIT is paid once *ever* and steady
   state is 0.09 s.
2. **Precompute.** Layers 1+2, jitted; 1.9 s for 51 pulses.

Retrieval-loop overhead is *not* one of them: instrumented, the host side costs
0.1 ms per evaluation (0.017 ms denormalise + 0.086 ms dispatch) against ~1055 ms
of compute. An earlier "452 ms/eval of overhead" was an artifact of dividing a
wall-clock total by evaluation count in a run whose neighbour process had heated
the machine.

## Corrections

Claims from earlier revisions of this file, and why they were wrong:

| retracted | actual | cause |
|---|---|---|
| "JAX 1.37x faster per residual" | at uniform dT, JAX is **slower** | compared legacy's slowest sample against a near-median JAX one |
| "JAX 1.24x faster, median of 10" | not reproducible; the same commit measures 2x slower today, while legacy reproduces exactly | single non-interleaved measurement on a machine that drifts 2x |
| "break-even at 583 evaluations" | meaningless — the premise was a per-evaluation JAX advantage that does not exist at uniform dT | built on the above |
| "break-even at 1200-2300 evaluations" | same | same |
| "`a3 -> 0` is robust to resolution" | `a3 = 2.651 +- 1.53` with `a1` free and `a3` allowed negative | the `a3 -> 0` result came from `a1` pinned at 4.4, `a3 >= 0`, and 20 randomly-sampled mixed-intensity pulses. Resolution was never the issue: the `a3` scan is monotone at both dT=0.5 and dT=0.125 *for that setup* |
| "the whole benchmark chain is under-resolved and results suspect" | overstated | per-pulse probabilities are ~1 % off at dT=0.5, but the error is absorbed almost entirely into `a0` (the overall normalisation, which shifts 0.8 %) and never reaches the shape parameters |
| "JAX does 2-3x legacy's arithmetic" | it does, but that arithmetic is nearly free | counted rectangle elements; cost tracks *valid* elements only |

The common thread: every wrong number came from a wall-clock comparison between
two processes, and every one was corrected by in-process instrumentation. That
is the protocol to use.
