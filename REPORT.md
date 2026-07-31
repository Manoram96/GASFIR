# Session report: retrieval port, performance, and measurement discipline

Branch `grid-lattice-and-perf`, 7 commits ahead of `main`.
Companion: `benchmarks/RESULTS_argon_step1.md` holds the measurements; this
document records what changed, what was rejected, and what went wrong.

---

## 1. What was built

### `src/gasfir_jax/retrieval.py` (new, 1567 lines)

A JAX-native port of `gasfir.retrieval`, keeping the `RetrievalConfig` /
`RetrievalResult` shape and dropping `lmfit`, `emcee`, `scipy.optimize` and
`cma`-as-sampler.

The architecture was chosen from measurement, not by translating call sites:

| operation | time | x residual |
|---|---|---|
| residual | 229 ms | 1.0 |
| `jacfwd(residual)` | 1137 ms | 5.0 |
| `jax.grad(chi2)` reverse | 7279 ms | **31.8** |
| `jax.hessian(chi2)` | 168 s | **735** |

Reverse mode tapes the whole `(n_T, n_t)` kernel while the parameter vector is
only 3-7 long. Three consequences:

- **Forward mode throughout.** `jacfwd` of the residual vector, never `grad` of
  the scalar chi2.
- **The Hessian is never formed.** `J^T J` is the covariance at 1.14 s against
  168 s, with no stray factor of two (since `-log L = chi2/2`, the Hessian of the
  negative log-likelihood *is* `J^T J`).
- **Sampling is gradient-free.** NUTS at 31.8 residuals per gradient would cost
  ~2 h per sample at `tree_depth=10`, or 65 h for 1000 samples at depth 5,
  against emcee's ~6 h for a whole chain. The port implements Goodman-Weare in
  JAX instead, `vmap`-ped over walkers.

| phase | implementation |
|---|---|
| 1. global | CMA-ES, explicit `ask`/`tell`, bit-identical to legacy; `evosax` hook for accelerators |
| 2. local | Levenberg-Marquardt on `jacfwd`, active-set bound handling, Laplace covariance from `(J^T J)^-1` |
| 3. uncertainty | affine-invariant ensemble sampler, walkers chunked through `lax.map` |

Also ported: `setup_parameters`, `save_result`/`load_result`,
`compare_to_stored`, `post_process_mcmc`, `validation_metrics`, `autocorr_time`
(Sokal-windowed, no emcee needed), `ChainWriter` (incremental HDF5 with npz
fallback), `cold_start_params`, `generate_latex_summary`, and `cleanest_value` /
`clean_report` — the parameter snapping that justifies the stored constants.

**Deliberately not ported:** `_make_safe_residual` (NaN-to-large-finite is
discontinuous under autodiff; replaced by box *projection* in the local solver
and an `inf` reject in the derivative-free global phase only), `make_emcee_pool`,
`_LogProbability`, `_build_emcee_minimizer_result`, `_require_lmfit`.

**Not implemented:** `generate_corner_plot` and `generate_trace_plot` are written
with lazy imports but **unverified** — `matplotlib`/`corner` are not installed.

### `src/gasfir_jax/resources.py` (new, 359 lines)

Execution planning from the machine, not from constants. The premise:

| axis | parallelises | consumes |
|---|---|---|
| `t`/`T` | the `(n_T, n_t)` array | cores/SMs, inside one op |
| pulses | `vmap` in a bucket | memory |
| outer (population, walkers) | independent items | memory, or whole devices |

**Cores are consumed by the innermost axis alone.** One pulse on a 1M-element
grid exposes ~10^6-way parallelism against ~10 cores, so XLA saturates the CPU on
that array by itself; batching pulses or walkers adds no threads, only footprint.
So the plan is driven by memory and device count, never by core count:

- **across devices** → the outer axis (independent, zero communication)
- **within a device** → the pulse axis, up to the memory budget
- **cores** → left to XLA, never explicitly divided

SLURM-aware (`SLURM_CPUS_PER_TASK`, `SLURM_MEM_PER_NODE` ÷ tasks-per-node,
`SLURM_MEM_PER_CPU`), then GPU `memory_stats()`, then `psutil` *available*
memory. Multi-node via `jax.process_count()`. Every knob overridable by env var.

`jacobian_mode()` picks batched vs column-by-column Jacobian from the node's
memory rather than a parameter count — a 512 GB node or an 80 GB GPU takes the
single fused pass; only a memory-starved one pays sequential passes. Verified to
give identical results either way.

### `grids.dT_for_pulses` / `spectral_wavelength_nm` (new)

`dT` chosen from the pulse's own spectrum. `dT_required ~ lambda^0.409` (six
wavelengths, clean second-order convergence, p = 2.13 at each), with the
wavelength taken as the **p90 cumulative-power percentile** of `|E(omega)|`.

Why p90 and not the obvious choices, all measured:

| estimator | fails how |
|---|---|
| peak / centroid / p50 | track the *red* component of a two-colour field, under-resolve the blue by 1.2-1.4x |
| spectral edge (~p99) | over-corrects, mispredicts by 14 % on narrowband pulses (moves with cycle count while the requirement does not) |
| **p90** | within 2 % on 800+400 nm, 3-8 % conservative on narrowband — the safe direction |

Defined for measured, chirped or synthesised waveforms, where `FWHM_OC` and
"the wavelength" do not exist.

### `pulses.DataPulse` (new)

Ports `gasfir.pulse.DataPulse` for sampled waveforms, with **cubic Hermite**
rather than linear interpolation: `E` is derived as `-dA/dt` by `jacfwd`, and the
derivative of a linear interpolant is piecewise *constant* — a staircase that
would wreck the quadrature. Round-trip against the analytic two-colour field
over 8192 samples: 3.5e-8 on `A`, 2.4e-5 on `E`, 2.2e-8 on the probability.
Samples are a differentiable leaf.

### Smaller changes

- **`grids.nmin` floor bug (fixed).** Used `//` on a float ratio, so `dT = 1/3`
  gave `floor(-1020.0000000000001) = -1021` and shifted every gathered field one
  `dT` from where `t_grid` claimed. Latent at dyadic `dT`, silent when it fires.
  Same defect already fixed in `Ti_index`; `nmin` was missed.
- **`Grid.exact_window`** (default `False`). Derives `t_grid` *from* the integer
  index lattice instead of pinning it to `int(t_min)`, which is what lets `dT` be
  an arbitrary float. Default off because the `int()` truncations reproduce
  `kernels.py:918-930` and `test_grid_matches_legacy` compares against goldens.
- **Adaptive index baking** (`kernel.py`). Baked numpy constants below 2M
  elements/pulse, rebuilt in-trace above: at 0.93M baking is 10.8 % faster at
  runtime (7/7 interleaved rounds) and compiles in 2.6 s; at 6.34M runtime is
  within noise but compile hits 45 s against 1.7 s.
- **`chunk_size="auto"`** (`observables.py`), sized by `resources.plan_kernel`.

---

## 2. Headline result

51 pulses, 200-1200 nm, 88 CMA-ES evaluations, matched accuracy, measured
in-process with before/after baselines:

| | per-evaluation |
|---|---|
| legacy, uniform dT=0.125 | 1516 ms |
| JAX, spectral dT + `exact_window` | **1055 ms** |
| | **1.44x faster** |

At *better* accuracy (8.26e-4 vs 8.95e-4) on **40 % less work**.

At uniform dT, JAX is 1.5-2.4x **slower**. The reversal comes entirely from
per-pulse `dT`, which legacy structurally cannot do: its
`dT_val = min(cap, dT_val)` only ever decreases, so one batch gets the finest
value any pulse needs.

Two deficits remain, neither closable by restructuring:

- **codegen**, 22.1 ns/valid element (XLA) vs 15.9 ns (numba) = 1.39x — numba's
  fast-math (`reassoc`, `arcp`, `nsz`) that XLA does not reproduce
- **shared grid**, 4.53M valid elements vs 4.00M = 1.13x — `vmap` needs one grid
  per bucket

Untried: XLA fast-math flags; GPU.

---

## 3. Bugs found

### In legacy `gasfir` (fixed there)

**DE searches the wrong box.** `_scalar_objective` denormalises its argument but
the DE call passes physical bounds, so `a0`'s search range became `[40, 1561]` —
disjoint from `[1, 40]` except at one endpoint — and lmfit silently clamped every
sample to 40. All 315 evaluations sat at `a0 = 40.0` exactly; the reported
optimum `a0 = 38.88` was never evaluated. Fixed by moving the transform to the
CMA-ES call site. CMA-ES verified bit-identical before/after; DE now recovers the
true minimum (error 0.46 vs 26.6). **Any historical legacy DE result is
suspect.**

**CMA-ES unseeded** — `opts["seed"]` never set, so `cma` defaults to `'time'`.

**Plateau rule truncates unconverged runs.** Fired at 175/301 evaluations and
returned a point 1 % worse in chi2 than was reachable, reported as final.

### In my own port (fixed)

**`es.optimize()` broke CMA parity.** It routes through `ask_and_eval`, which
resamples infeasible candidates, so the trajectory diverged from legacy's: same
seed and budget gave chi2 2.15e4 against 9.57e3. Replaced with an explicit
`ask`/`tell` loop.

**LM burned its iteration cap.** Bound-pinned parameters were left in the linear
system, so it solved for steps that clipping discarded, banking progress too
small to trip `lm_tol` but never zero. Active-set handling plus a
*projected*-gradient convergence test cuts a pathological case from 60 iterations
to 3.

**AD memory not accounted for.** `plan_kernel` sized chunks for the primal only,
but `jacfwd` holds `1 + n_params` copies. Chunk 2 on a 6.34M grid is 3.2 GB
primal and **19.5 GB** under a 5-parameter Jacobian, against 16 GB of RAM — this
put the machine into 7.5 GB of swap. Fixed by `set_tangent_width` plus a
columnwise Jacobian option (peak 2x instead of `1+n`x).

**Laplace and MCMC described different posteriors.** `scale_covar` inflated the
Laplace errors by `sqrt(redchi) ~ 24` while the sampler kept the original sigma.
They now share one sigma.

---

## 4. Rejected after measurement

Recorded because the rejections were as informative as the acceptances.

| idea | why rejected |
|---|---|
| **Sparse T-grid** (`dT` growing with `T`) | 13 % error on the 400 nm pulse, 20x worse than the uniform grid it replaced. It coarsens at T = 5-40 where the amplitude is still within 1-2 orders of peak. A schedule coarsening only past T=80 *did* work, but the safe onset is not a constant. Superseded by uniform-grid `lambda^0.409` scaling. Removed. |
| **`T_fraction`** (truncating T) | Cheap — 1.55x at 0.6 with 1.8e-4 error — but keyed to the wrong variable. `a1_injection` describes the *window*; the T range that matters is set by the kernel's damping. On delayed pulse pairs the required-T/a1 ratio swings 0.03-0.29, so any fixed fraction is simultaneously wasteful and fragile. Removed. |
| **`t`-blocking** (skip the masked half) | Bit-exact, 1.6x fewer elements, **zero speedup**. Time per *valid* element is constant (22.7 → 22.1 ns) while time per *total* element jumps — the masked half was already nearly free, because its clipped indices hit the same cache lines. Reverted. |
| **NUTS via numpyro** | 31.8x reverse-mode gradient makes it ~10x slower than the ensemble sampler here. Not installed. |
| **`optimistix` LM** | No box-constraint support in 0.1.0, and the bounds here are physics (`a1 > 0.5` is a resolution floor, `a4 < -1.5` overflows). Installed, measured as unnecessary, uninstalled. |
| **`evosax` population `vmap`** | No gain on CPU (one grid already saturates the cores); kept as a config hook for accelerators. |
| **`Pulse.w0_dominant`** | Dead code, and actively misleading — `SumOfPulses` returned `min(w0)`, the *longest* wavelength, so wiring it to a `dT` rule would have sized a two-colour field by its red component. Removed. |

---

## 5. Measurement discipline

The single most important outcome. **Wall-clock ratios between two processes on
this machine are not usable** — it drifts up to 2x, and a heavyweight run leaves
the machine warmer for its successor.

| protocol | verdict |
|---|---|
| separate processes | useless; produced both the most flattering and the harshest numbers |
| interleaved processes | direction reliable, magnitude inflated ~1.4x |
| in-process with before/after baselines | the only stable one |

Every wrong number in this project came from the first, and every one was
corrected by the third. Specifically retracted:

- "JAX 1.24x faster per residual" — a single non-interleaved measurement. Legacy
  reproduces its original figure exactly (73.1 → 72.1 ms); JAX does not
  (58.8 → 121 ms), and the *base commit* measures 124.5 ms today, so the code
  never regressed. **It was never faster at uniform dT.**
- "break-even at 583 / 1200-2300 evaluations" — built on the above.
- "`a3 -> 0` is robust" — that came from `a1` pinned at 4.4, `a3 >= 0`, and 20
  randomly-sampled mixed-intensity pulses. With `a1` free and `a3` allowed
  negative on a clean 1e14 scan, `a3 = 2.651 +- 1.53`.
- "452 ms/eval of retrieval overhead" — an artifact. Instrumented, the host side
  costs **0.1 ms** (0.017 denormalise + 0.086 dispatch) against ~1055 ms compute.
- "JAX does 2-3x legacy's arithmetic" — true by element count, but those elements
  were nearly free.

Two hypotheses for the phantom overhead were also wrong: that the outer
`jax.jit` hurt by inlining the buckets (it is the *fastest* option, 944 vs
1155 ms un-jitted), and that cost grew with evaluation count (40 vs 88
evaluations gave 1028 vs 1055 ms).

---

## 6. Incidents during cleanup

Three failures, same root cause: destructive commands used without a verified
backup, and shell/regex operations trusted without checking they matched.

1. **`find … -delete` deleted `.git/refs/heads/archive/coulomb`.** `-delete`
   implies `-depth`, which disables `-prune`, so the `.git` exclusion did
   nothing. Commit objects survived; the branch was rebuilt from `163d010`.
2. **`git reset --hard` discarded uncommitted work.** Lost the spectral-dT block
   in `grids.py`, adaptive baking in `kernel.py`, `chunk_size="auto"`, and the
   `__init__` exports. Two were recovered from the archive commit;
   **the `grids.py` spectral-dT code was unrecoverable and is a rewrite**,
   verified functionally (`dT_for_pulses` returns 0.285714 at 1100 nm, matching
   the pre-loss measurement) but not byte-identical.
3. **Three `git rm` calls failed silently** on zsh glob no-match, and success was
   reported from a count measuring the wrong thing.

The correct sequence is commit-then-clean, never clean-then-hope.

---

## 7. State and open items

**Removed from the working branch:** 8 tracked benchmark JSONs (regenerable, and
stale the moment the code moved — several encoded retracted conclusions), 4
probes whose findings now live in the library, `argon_scan.py` (superseded by
`scan_retrieval.py`), two stray root logs. `.gitignore` covers
`benchmarks/results_*.json` and `*_output.txt`.

**Retired: the Coulomb tail.** Confirmed by its author to supersede `a4` in
principle, and confirmed not to work in practice, so it is closed rather than
pending. Kept on `archive/coulomb` (15 files, 8 commits) as the record of a tried
idea — recover with `git checkout archive/coulomb -- <path>` — precisely so it is
not attempted again from scratch.

Its own `derivations/COULOMB_STATUS.md` gives the reason: representing the
Coulomb factor by a Schwinger integral unfreezes `a1 -> a1 + 2 lambda` and
evaluates the kernel at N quadrature nodes, measured at **~12x the stable kernel**
in a batched retrieval (not the ~2.6x a single-pulse probe suggests — the batched
path is memory-bandwidth bound). A large constant factor for a few-percent
correction. Unless the lambda-integral collapses in closed form, it does not pay.
That document also declares its own Argon retrieval numbers void.

**Consequence, and it closes an open item:** `a4` is *not* superseded. It remains
the phenomenological parameter it always was, so freeing it in the hydrogen fit
was legitimate. The `a4` numerical hazard stands on its own and is unrelated to
the Coulomb attempt: `a4` enters as `term0**(1.5 + a4)` with `term0 ~ i/T`, so
below `a4 = -1.5` the pre-exponential grows with T and overflows — see
`benchmarks/RESULTS_argon_step1.md`.

**Open:**

- Hydrogen (`H_TDSE`, 8e13) hit an `a0`-`a1` degeneracy: `a0` ran to its bound
  with 1-sigma 109 on a value of 100, because `term0 ~ 1/a1` enters as
  `term0^(1.5+a4)` so growing `a1` shrinks the prefactor and `a0` compensates.
  Needs the bound widened and the correlation reported, or `a1` fixed.
- Corner/trace plots unverified (`matplotlib`/`corner` absent).
- `post_process_mcmc` cannot re-apply burn-in from flat samples — warns rather
  than pretending. Changing burn-in needs the full chain, which `ChainWriter`
  now preserves.
- No real MCMC has been run; error bars to date are Laplace only.
- XLA fast-math flags untried — the most likely route at the remaining 1.39x
  codegen gap.
- GPU untested, where the `evosax` hook and batched Jacobian should pay.
