# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

Reconstructed from the git history of the `grid-lattice-and-perf` branch. The
package has not had a tagged release yet, so everything here is pre-`0.1.0`.

### Added

- **Retrieval pipeline** (`gasfir_jax.retrieval`): CMA-ES → Levenberg–Marquardt →
  Goodman–Weare ensemble sampling, replacing legacy's lmfit/cma/emcee stack. Bit-
  identical CMA-ES trajectory to legacy, verified by `benchmarks/check_cma_parity.py`.
- **Stratified validation reporting**: cross-tabulation of a held-out residual by
  two categorical axes, rendered as aligned text, LaTeX `tabular` and heatmaps.
  Reduced χ² is also reported as **RMS relative error in percent**, which is the
  same information in units anyone can act on.
- **Combined LaTeX report** (`generate_latex_report`): one compilable document
  carrying the parameter table, correlation matrix, corner plot, walker traces,
  held-out cross-tables and caveats.
- **Chain checkpointing**: sampling writes progress every 25 steps, so an
  interrupted run still leaves a usable chain and the burn-in fraction can be
  reconsidered without re-sampling.
- **Bound strictness as a dial** (`Parameter.taper`): `0` is a hard wall, a width
  `w` makes going `w` past the edge cost 1 in χ², `inf` ignores the bound.
  Implemented as extra residual rows so every phase optimises the same function.
- **Memory calibration** (`calibrate_bytes_per_element`) from XLA's own
  `memory_analysis`, plus **cgroup limit detection** — SLURM often enforces
  `--mem` through a cgroup without exporting `SLURM_MEM_PER_NODE`, and the psutil
  fallback then reports the whole node.
- **Spectral `dT` selection**: the excursion step is chosen from the pulses' own
  power spectrum. Measured at 40% less work for *better* accuracy than a uniform
  value, which has to satisfy the bluest pulse present.
- **`SumOfPulses` and `DataPulse`**: two-colour fields, and measured fields
  interpolated with cubic Hermite splines so they stay differentiable.
- **Single-photon exclusion** in validation (`MIN_PHOTON_ORDER`): the hydrogen
  table reaches 50 nm, where one photon exceeds `I_p` and the model does not apply.
- **Sphinx documentation**, this changelog, and a CI pipeline.

### Changed

- **XLA fast-math on by default** — 1.51×. Equivalent to what legacy's numba
  kernel already compiles with, which is why the port was 1.39× slower per element
  without it. `GASFIR_JAX_NO_FAST_MATH=1` opts out.
- **Finite differences are the default Jacobian** (`lm_jacobian_mode="fd"`), making
  the pipeline free of automatic differentiation. Measured 3.34× faster per
  Jacobian (5000 ms vs 16701 ms) and a fifth of the memory (1.62 GB vs 3.24 GB
  columnwise, 9.73 GB batched). `lm_fd_step = 1e-6`, not scipy's `sqrt(eps)`,
  which measures 73× worse because the residual is not accurate to machine epsilon.
- **`lm_tol` 1e-10 → 1e-8**, matching scipy's `ftol`. Relative improvements below
  1e-8 are floating-point noise when reduced χ² is O(10³).
- **`lm_max_iter` 60 → 120**: from a poor start the polish was still improving 1.6%
  per iteration at 60, so the cap and not the tolerance was truncating the fit.
- **Persistent compilation caching off by default.** It was designed for
  `/dev/shm` and measured at 166 MB there; on macOS it fell through to `$TMPDIR`
  and reached **40 GB in 4608 entries**, filling a 228 GB disk. Opt in with
  `GASFIR_JAX_CACHE=1`; bounded either way.
- **Combined effect: 2.87× faster than legacy** per evaluation, 556 ms vs 1593 ms.

### Fixed

- **`nmin` floor bug** in `grids.py`: `//` on a float ratio landing a hair below an
  integer (`dT = 1/3` gave `-1020.0000000000001` → `-1021`), shifting every
  gathered field sample one `dT` from where `t_grid` reported it. Silent — the
  kernel ran and integrated the wrong thing.
- **Legacy DE normalisation bug**: `_scalar_objective` denormalised internally
  while differential evolution was handed physical bounds, so it searched the wrong
  box and lmfit clamped `a0` for all 315 evaluations.
- **CMA-ES `cma_seed = 0` silently means "time"** — cma's own documentation. A seed
  of 0 makes a run irreproducible; it now warns.
- **CMA-ES refuses fewer than two free parameters.** At one, cma's bound-transform
  initialisation is unreliable: 3 of 15 runs raised `not yet initialized`.
- **Finite differences at a cliff**: a probe landing in a non-finite region now
  retries the opposite direction rather than abandoning the column.
- **Unbounded sampling** clipped its own initial walker ball, putting every walker
  on the same wall with zero ensemble spread — after which a stretch move can never
  move that coordinate again. And `Parameters.updated` clipped the *reported*
  median back to the bound.
- **LaTeX escaping**: `%` from `METRIC_SPECS` commented out the `\label` that
  followed it, `<`/`>` needed T1 `fontenc`, and the escaper was applied twice.
- **Heatmap colour scaling** switched to log against the *median* rather than the
  minimum, which a single outlier defeated.

### Removed

- **The equivalence suite and its 229 MB of reference data.** It proved the port
  faithful and that job is finished — reconfirmed independently against legacy's
  own numba code, agreeing in χ² to 3–4 significant figures across a 4× grid
  difference. Frozen data can only say "the same as before", never "correct".
  Regenerable with `tests/golden/generate.py`, which is kept.
- **The explicit Coulomb tail.** Not because it failed to derive — the closed
  form works, costs one sqrt and one log per grid point, and is checked
  symbolically — but because `a4` was measured to already account for all but
  ~4% of it. `a4` stands as a real parameter, not a placeholder. Parked on
  `archive/coulomb`; the reasoning and the retracted argon numbers are written
  up under Theory → The Coulomb tail (`docs/theory/coulomb.rst`).
- The sparse T-grid and `T_fraction` knobs: measured, no speedup.

### Known limitations

- `a0` and `a4` are degenerate at correlation 0.98 when both are free; the data
  determines `0.483 log10(a0) − 0.876 a4 = 0.802 ± 0.048` and little about either
  alone. Breaking it needs more than one intensity or duration.
- The execution plan is decided once and frozen — `chunk_size="auto"` resolves at
  trace time — so a run that becomes memory-starved later dies rather than adapting.
- GPU is untested. The fast-math flags are `--xla_cpu_*` and are inert there.
