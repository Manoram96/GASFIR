# Handoff: Argon step-1 retrieval benchmark

**Purpose of this document.** The benchmark is a self-contained task that
generates a lot of tool output (long runs, OOM retries, tuning). Doing it in
the main development chat would crowd out the context needed for the port
itself. Hand this file to a fresh session.

Everything described below is committed at `d85e1c2` on `main`.

---

## 1. The task

Compare **time-to-solution for step 1 of retrieval only** — the global
parameter search. **No least-squares polish, no emcee.**

| Side | Optimiser(s) |
|---|---|
| Legacy GASFIR (numba) | **CMA-ES only** — DE is impractically slow there |
| GASFIR-JAX | **DE _and_ CMA-ES** |

**Dataset:** Argon, 20 points, all 2-cycle pulses below 1000 nm.
Filter and sampling are already fixed in `benchmarks/argon_config.py`
(`FILTER = "FWHM_OC == 2 and wavel < 1000"`, `N_POINTS = 20`, `SEED = 42`) so
both environments see byte-identical pulses. 1040 rows match the filter.

**Parameters varied:** `a0 ∈ [1,40]`, `a2 ∈ [0,5]`, `a3 ∈ [0,5]`.
`E_g = 0.5791543` and `a1 = 4.4` held fixed, matching the legacy Argon setup.

---

## 2. Environments

Two conda envs, both already built. `conda` is not on PATH in the agent shell;
use full paths.

```
legacy:  /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python
jax:     /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python
```

The legacy package is **not** in this repo — it lives in the original,
untouched repo and must be put on the path explicitly:

```bash
PYTHONPATH=/Users/manor/VSCode/gasfir/src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python benchmarks/argon_step1_legacy.py
```

For the JAX side, `PYTHONPATH=src` (or `pip install -e .`).
`cma` 4.4.4 is installed in both.

---

## 3. State of the benchmark files

| File | State |
|---|---|
| `benchmarks/argon_config.py` | **Done.** Shared filter, sampling, bounds, budgets, and a `run_cma()` helper that normalises parameters to `[0,1]^n` the same way legacy does (`retrieval.py:725`). Import it from both sides. |
| `benchmarks/argon_step1_legacy.py` | **Runs, but is still configured for the old spec** — 100 points, no filter, DE instead of CMA-ES. Needs rewiring to `argon_config`. |
| `benchmarks/argon_step1_jax.py` | **Unfinished and never completed a run.** Also on the old spec. Contains a working duration-bucketing helper worth keeping. |
| `benchmarks/results_legacy.json` | Stale — from the 100-point DE run. Overwrite. |

### Results already in hand (100 points, DE, legacy) — for context only

```
precompute (ret_residual_function): 0.96 s
first residual (incl. numba JIT):   0.58 s
residual, warm:                     496 ms   (100 pulses)
DE: 138.3 s over 256 evaluations  =  540 ms/eval
```

Useful as a sanity anchor: legacy costs roughly **5 ms per pulse per residual**.

---

## 4. Traps already hit — do not rediscover these

1. **The 100-point JAX run was OOM-killed (exit 137).** The kernel is
   `(n_T × n_t)` *per pulse*. A single shared grid must cover the longest pulse,
   so a 1190 nm 3-cycle pulse forces a ~3.5 M-element kernel onto every pulse in
   the batch, and `vmap` over 100 of those wants ~6 GB before temporaries.

   Three mitigations, all already available:
   - `ionization_probability_batch(..., chunk_size=N)` — uses `jax.lax.map` to
     vmap in chunks of `N`. Start at 4.
   - **Duration bucketing** — `build_buckets()` in `argon_step1_jax.py` splits
     rows into groups by pulse duration, one `Grid` per group, so short pulses
     get small grids. This matters a lot for a heterogeneous dataset and is
     genuinely the right design, not a workaround.
   - The new spec (20 points, all 2-cycle, <1000 nm) makes this far milder:
     worst-case grid is ~1467 × 732 ≈ 1.07 M elements/pulse.

2. **This is the one place legacy has a structural advantage.** Legacy sizes
   `dt`/`dT` per pulse from its wavelength (`kernels.py:910`), so a 200 nm pulse
   gets a small grid. The shared-grid requirement of `vmap` gives that up unless
   you bucket. Say so in the write-up rather than hiding it.

   (Legacy's own version of this is buggy — `dt_val = min(2.0, dt_val)` inside
   the loop means the value ratchets downward and the grid depends on pulse
   *ordering*. Worth a footnote, not worth reproducing.)

3. **Grid resolution must match on both sides or the comparison is void.**
   With wavelengths 200–990 nm, legacy's sticky-min logic settles on
   `dt = 2, dT = 0.5`. Use those for JAX too. `refine=2` is plenty here.

4. **Warm up before timing.** Legacy pays ~0.6 s of numba JIT on the first
   residual; JAX pays XLA compilation. Both scripts already time a first call
   separately and then a warm average — keep that.

---

## 5. Suggested approach

1. Rewire both scripts to import from `argon_config` (`load_sample()`,
   `VARY`, `BOUNDS`, `FIXED`, `START`, `run_cma()`, `CMA_MAXFEVALS`).
2. Legacy: CMA-ES only.
3. JAX: bucket (4 buckets is plenty for 20 points), `chunk_size=4`, then run
   **both** DE and CMA-ES.
4. Report, per side: precompute time, warm residual time, wall clock for the
   global search, evaluations used, and final χ².

**Make the headline number honest.** A fixed `maxfevals` on both sides isolates
per-evaluation cost, which is the clean measurement. But the question you
actually care about is *time to a given χ²* — so also report where each
optimiser got for its wall clock. Those can tell different stories, and if they
do, that is the interesting result.

**Worth adding if time allows:** JAX can also do multi-start Gauss–Newton with
an exact `jacfwd` Jacobian, which is what you would really use for step 1 once
gradients exist. There is a working implementation at the bottom of
`argon_step1_jax.py`. Measured earlier on a different problem: `jacfwd` costs
about the same as a central-difference Jacobian but is exact, so the gain shows
up as convergence in fewer iterations rather than as a faster Jacobian.

---

## 6. Prompt to open the new chat with

> Run the Argon step-1 retrieval benchmark described in
> `benchmarks/HANDOFF.md` in `/Users/manor/VSCode/gasfir_jax`. Read that file
> first — it has the spec, the environment paths, and the memory traps already
> hit. Rewire both benchmark scripts to use `benchmarks/argon_config.py`, run
> legacy with CMA-ES and JAX with both DE and CMA-ES, and report the comparison.

---

## 7. Context on the codebase (enough to be dangerous)

Three-layer design, built so an optimiser step recomputes as little as possible:

| Layer | What | Cost | Reruns when |
|---|---|---|---|
| 1 `PulseFields` | dense-grid `A`, `E`, `∫A`, `∫AᵢAⱼ`, `∫EᵢEⱼ` | ~12 ms/pulse | pulse changes |
| 2 `ContractedFields` | `m_eff` / `α` tensors folded in | ~0.1 ms | medium changes |
| 3 kernel | the `(n_T × n_t)` hot loop | ~4 ms | every parameter update |

`build_dataset()` in `src/gasfir_jax/datasets.py` runs Layers 1+2 once and is
the template for loading stored CSV tables. Fitting `a0…a6` then touches only
Layer 3 — that is the whole point of the architecture and what the benchmark is
really measuring.

Read `README.md` for the API, `DIVERGENCES.md` for where this deliberately
differs from legacy, `PORTING_PLAN.md` for the roadmap.

---

## 8. Also landed this session, not yet tested — separate follow-up

`src/gasfir_jax/quasistatic.py` is new and **has no tests yet**. It verifies
correct by hand but that needs pinning down:

- `quasistatic_rate` and `adk_rate` reproduce legacy's
  `get_quasi_static_rate_for_field` to all displayed digits at `m_eff = 1`
  (checked at F = 0.02, 0.04, 0.06, 0.08 a.u.).
- The saddle point is **found, not hard-coded**: `φ'(T)=0` is Newton-solved with
  `jax.grad(..., holomorphic=True)`, and the Gaussian width comes from the
  autodiff second derivative. So the same code works for any kernel model.
- `monochromatic_moments` gives `E₀cos(ωt)` in closed form, for a
  *non-adiabatic* quasi-static rate where the `a3`/`ξ₂` term contributes
  (it vanishes identically in the static limit). Its `ω → 0` reduction to
  `static_moments` is derived in the docstring but **not yet tested**.
- For `m_eff ≠ 1` this module deliberately differs from legacy: legacy's
  hard-coded QS places `m_eff` differently from its own kernel phase term.
  This follows the kernel. Untested — solids need checking.

Do that in the main chat, not this one.
