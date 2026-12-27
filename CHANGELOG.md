# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Changed

- The version is set once, in `src/gasfir/__init__.py`; `pyproject.toml`
  reads it from there.  On a tag, CI checks that the built version is the
  tag's before anything is uploaded.
- `CITATION.cff` gives the software and the paper to cite, and the README
  says that GitLab is where the code is developed (other copies are mirrors).
- The software has a Zenodo DOI, 10.5281/zenodo.25691991 (every version), shown as
  a badge in the README and the docs and in a new "Citing GASFIR" section.

## [2.1.0] - 2026-12-27

### Added

- **`gasfir.retrieval.fit(pulses, Y, medium)`** fits a parameter set to the
  yields of any list of pulses, as GASFIR 1.x's `retrieve(data_NA=...)` did,
  without writing a residual or a `Parameters` object.  The defaults come from
  the medium: a published set gives the starting values, `E_g` and cell; a new
  element gets `E_g` from the NIST table; a new solid needs `E_g` and a cell
  and is fitted to `n_e` per atom.  The pulses are split into duration groups
  with their own grids, and the search boxes are `FIT_BOUNDS`.  `start`,
  `fixed`, `bounds`, `sigma`, `config` and `phases` change the defaults.
  `a0` is searched linearly; `log_a0=True` searches `log10(a0)` and reports
  `a0`.
- **`gasfir.datasets.load_yields(table)`** returns `(pulses, Y)` from a
  DataFrame or CSV file.  Tables take an optional `shape` column (`cos8` by
  default, `cos4`, ...; `cosN` is read as `N`), also in `build_dataset`.
- `build_dataset` takes `sigma=`, the absolute uncertainty of each target.
- **`fit()` validates and reports, as GASFIR 1.x's `retrieve` did.**
  `validation=(pulses, Y)` predicts held-out pulses with the result and
  prints the RMS relative error by regime (Keldysh parameter below and above
  1, photon order below and above 4, duration, and for a solid the electron
  density), with the fitted pulses as a baseline.
  At the end of a fit `write_fit_report` writes to `output_dir` (by default
  the medium name) the LaTeX fit summary (`generate_fit_summary`: parameters,
  validation table, correlation matrix, figures), the corner plot with the
  adopted values and correlations (`generate_publication_corner`), the trace
  plot, the relative-error map of every pulse (`generate_error_map`, the
  thesis figure) and the result as JSON.  `report=False` writes nothing.

### Changed

- **jax limited to tested releases (`jax < 0.12.1`).**  Patch releases are now
  tested before the upper limit moves; until now any jax 0.12.x was allowed.
  jax 0.12.1 and 0.12.2 run the batched kernel about twice as slowly as
  0.12.0.1 on the same number of CPU cores (16 pulses: 1.4 s against 0.7 s),
  so pip now resolves 0.12.0.1.
- **Fixed `rate_vs_theta` and `cycle_averaged_rate` under jax 0.12.1 and
  0.12.2.**  With the fast-math flags these jax versions miscompiled the
  saddle-point loop: points that had converged exactly came out as rate 0, and
  `cycle_averaged_rate` was about 25 % low.  An optimization barrier between the
  rate and the convergence test avoids it and changes no value.  The tests
  pass on jax 0.11.0, 0.12.0.1, 0.12.1 and 0.12.2.
- **Solids return the electron density.**  The published solid sets are
  fitted to the excited electron density per atom, `n_e = ∫Γ dt`, not to
  `1 - exp(-n_e)`.  `probability_from_pulse`, `ionization_probability`,
  `ionization_probability_batch`, the pulse method `.ionization_probability()`
  and the TIPTOE probabilities now return `n_e` when given a solid set (one
  with a cell) or its name.  `return_electron_density` defaults to `None` for
  this and still overrides it.  A bare `KernelParams` carries no cell, so it
  still gives the probability; `residuals` and `chi2` take
  `return_electron_density` for fitting solid data.

- **`probability_from_pulse`, `ionization_probability`, `ionization_rate` and
  the pulse methods `.ionization_probability()` / `.ionization_rate()` default
  to `dT="auto"`**, like `rate_from_pulse` already did.  Before, they used
  `dT=0.25`, so the rate and the probability of one pulse came from different
  grids.  For an optical pulse `"auto"` picks `dT = 0.0625`, which moves the
  README's hydrogen probability from 1.064600e-02 to 1.065502e-02 and uses
  four times as many excursion-time points.  Pass `dT=0.25` for the old
  behaviour.
- Automatic `dT` works under `jax.grad`.  A pulse built inside the
  differentiated function cannot have its spectrum read, so `dT_for_pulses`
  falls back to `DT_MAX`, the value it gives any pulse above about 150 nm
  anyway.  The gradient matches a finite difference to about 1e-11.
- **Allows jax 0.12** (`jax < 0.12.1`, see above).  jax 0.12 runs the body of every
  compiled loop (`lax.map`, `lax.scan`) on one CPU core, because it raised
  XLA's `xla_cpu_small_while_loop_byte_threshold` from 1024 bytes to 1e9.
  Importing gasfir now sets it back to 1024 under jax 0.12
  (`gasfir.resources.keep_loops_parallel`), which makes jax 0.12 as fast as
  0.11.2: the README TIPTOE scan takes 15.9 s on about 8 cores, against 75.2 s
  on one core without it (`benchmarks/RESULTS_jax_loop_threads.md`).  A value
  of your own in `XLA_FLAGS` wins.  The upper limit moves only after each new
  jax minor version has been checked, since XLA aborts on an option it does not
  know.
- **Documentation**: Getting started keeps the rate and probability of one
  pulse and the pulse overview.  Differentiation, TIPTOE, comparing mediums,
  batching and polarization move to their own pages in a new Examples section.
  The development pages follow v1's again: how to contribute through a merge
  request, how to run the tests, and how a release is made.

### Fixed

- `benchmarks/scan_retrieval.py` fits a solid to `n_e`, as the published solid
  sets were fitted.  It compared `1 - exp(-n_e)` with the target, which differs
  once `n_e` is no longer small (about 3 % at `n_e = 0.07`).

- `DataPulse` honours a CEP shift.  It used to ignore the `cep_shift` that
  `SumOfPulses(cep_shifts=...)` and `PumpProbe.at_delay` pass to it, so a
  CEP scan with a measured pulse returned the same field at every phase.  The
  shift now rotates the carrier phase of the samples (analytic signal); for a
  sampled `cos^N` pulse it matches the closed form to about 1e-8.
- `rate_vs_theta` reports a saddle on the wrong branch (`Im T_s <= 0`) as
  `residual = inf`.  Such points were already set to zero rate, but their
  residual could be below `tol`, so they were not flagged.
- `GASFIR_MEM_FRACTION` now also applies when the memory budget comes from
  psutil or a cgroup limit; those paths always used 0.6.
- `apply_bound_taper(only=...)` raises on a parameter name it does not know
  instead of skipping it.
- `test_gradients.py` and `test_polarization.py` import their helpers
  relative to the test package, so the test suite also runs from a copy of
  `tests/` outside the source tree (the TestPyPI check in the release guide).
- `plan_delay_chunk` is listed in `gasfir.resources.__all__`.
- Documentation errors found in an audit against the code: missing `a5`/`a6`
  terms in the theory pages, the quarter-cycle average in
  `cycle_averaged_rate`, the conditions on the β expansion, pulse envelopes,
  `DataPulse` spacing, stale numbers in the retrieval and TIPTOE pages, and the
  speed comparison with v1.  Cross-references that pointed to `gasfir.X`
  instead of the module page now resolve, and the build fails on one that does
  not (`nitpicky`).  A new API page lists everything importable from `gasfir`.
- The README and the package metadata link to the online documentation at
  <https://gasfir.readthedocs.io> again, as in v1.  PyPI shows the Homepage,
  Documentation, Repository and Changelog links (2.0.0 was uploaded without
  them).  The Changelog link and the README's links open the documentation:
  GitLab's file pages ask anonymous visitors to sign in.
- PyPI's Homepage link opens the documentation.  The documentation's front page
  shows the status badges and the link to the GitLab repository, and every page
  links to its source on GitLab.

### Removed

- `RetrievalConfig.evosax_strategy` and `RetrievalConfig.global_method`.  The
  evosax path could not run (it converted traced arrays with `np.asarray`
  inside `jax.jit`) and was never tested; `global_method` was never read.
  Phase 1 always uses the `cma` driver.

## [2.0.0] - 2026-11-18

GASFIR v2.0 is a complete JAX-native architecture succeeding GASFIR v1.1.1,
making the strong-field ionization kernel, pulse representations, and
quasi-static / Keldysh models end-to-end differentiable and vectorised across
CPUs and GPUs.

### Added

- **JAX-native architecture (`gasfir` v2.0.0)**: end-to-end differentiable and
  vectorised kernel, layered field precomputation (`PulseFields`,
  `ContractedFields`), and batch execution across CPUs and GPUs.
- **Published parameter store (`gasfir.parameter_sets`)**: 10 atomic and 4
  crystalline solid parameter sets with per-atom `a0`, crystal `Cell` metadata,
  standard aliases (`PARAMETER_ALIASES`), and direct conversion to
  `KernelParams` via `ParameterSet.to_kernel_params()`.
- **NIST atomic database (`gasfir.atomic_data`) & unit helpers (`gasfir.units`)**:
  ground-state ionization potentials for all 118 elements, static dipole
  polarizabilities, `get_ionization_potential`, and `AtomicUnits` conversion
  helpers between atomic and laboratory units (length, time, energy, electric
  field, and intensity).
- **Expanded pulse suite & diagnostics (`gasfir.pulses`)**:
  - `FlatTopPulse` (`create_flattop_pulse`) with smooth cubic Hermite ramps.
  - `FlatFrequencyPulse` (`SincPulse` alias) for Tukey-windowed sinc pulses.
  - `PolarizedPulse` for embedding 1-D pulses along arbitrary 2-D/3-D
    crystallographic or Cartesian directions.
  - Pulse diagnostic helpers (`keldysh_parameter`, `ponderomotive_energy`,
    `peak_field_au`, `peak_intensity_Wcm2`, `central_wavelength_nm`,
    `get_electric_field`, `get_vector_potential`).
- **Vectorised `PumpProbe`, `TIPTOE`, and `NPS` (`gasfir.pulses`)**:
  - Nyquist delay grid generation (`return_delay_array`).  `TIPTOE` and `NPS`
    default to `fast=True`, which spaces the delays by the probe frequency
    alone, six per probe period: a weak probe enters their signals linearly,
    so the signals hold the probe's frequencies and a weak second harmonic.
    For an 800 nm pump and 700 nm probe this is 5.1× fewer delays and a
    5.7× faster signal, with the full signal rebuilt to 1.4e-4 of its peak
    (`benchmarks/RESULTS_tiptoe_fast.md`).  `fast=False` (the default for `PumpProbe` in
    `"general"` mode) uses
    $\omega_{\max} = \max(\omega_{\mathrm{pump}}, \omega_{\mathrm{probe}}, E_g)$,
    for strong probes.
  - Vectorised `precompute` across all delays into a `PumpProbeBatch`.
  - Time window from the pulse durations (`PumpProbe.time_window`): the pump's
    interval plus `PUMP_PROBE_MARGIN_AU` (20 a.u.) on each side when
    `fast=True`, the union of pump and probe at every delay when `fast=False`.
    It replaces the `window_scale` factor (the pump's interval doubled), and
    is 4.2× faster per TIPTOE evaluation for an 800 nm pump and 700 nm probe
    at a smaller largest error (`benchmarks/RESULTS_tiptoe_window.md`).
  - `TIPTOE`: collinear pump–probe differential ionization yield
    $\Delta P(\tau) = P(\text{pump} + \text{probe}(\tau)) - P(\text{pump})$.
  - `NPS`: orthogonal 2-D pump–probe residual drift current
    $J_i(\tau) = \int \Gamma(t; \tau) \sum_j (M^{-1})_{ij} A_j(t; \tau)\,\mathrm{d}t$,
    supporting isotropic $m_{\mathrm{eff}}$ or custom anisotropic `inv_mass`
    tensors and an impulsive `gate_only=True` mode.
- **Three-phase retrieval pipeline (`gasfir.retrieval`)**: global CMA-ES search
  with multi-start restarts $\to$ Levenberg–Marquardt local polish (using
  calibrated finite-difference Jacobians by default, with forward-mode AD
  selectable via `lm_jacobian_mode`) $\to$ Goodman–Weare ensemble MCMC
  sampling.  It keeps v1.1's sampling fixes: one chain, extended until it is
  50 autocorrelation times long and resumable from its checkpoint, and
  optional joint rounding of correlated parameters (`snap_jointly`), started
  from the best point found rather than from the posterior medians.
- **Stratified validation & LaTeX reporting (`generate_latex_report`)**:
  cross-tabulation of held-out residuals by duration, Keldysh regime,
  wavelength, and photon order, rendered as aligned text tables, LaTeX
  `tabular` files, heatmaps, and a standalone compilable report.
- **MCMC chain checkpointing (`ChainWriter`)**: incremental HDF5/`.npz`
  checkpointing and `post_process_mcmc` with `burn_fraction` re-slicing.
- **Configurable soft parameter bounds (`Parameter.taper`)**: smooth Gaussian
  bound penalties for bounded optimization.
- **Execution planner & cluster resource detection (`gasfir.resources`)**:
  automatic memory-budget chunking, per-element memory calibration
  (`calibrate_bytes_per_element`), SLURM/cgroup memory limit detection, and
  opt-in LRU-bounded persistent XLA compilation caching (`GASFIR_CACHE=1`,
  `GASFIR_CACHE_MAX_BYTES`).
- **Spectral `dT` selection (`gasfir.grids.dT_for_pulses`)**: automatic
  excursion-step selection from the 90th percentile of the pulse power
  spectrum, per duration bucket, capped at `DT_MAX` = 0.0625 a.u. so that a
  small `a1` stays resolved.  At the default accuracy target the cap applies
  above about 150 nm.
- **Anisotropic media & arbitrary polarization**: unified bilinear-form kernel
  supporting 1-D, 2-D, and 3-D fields, automatic polarization-subspace
  reduction, and full $(3, 3)$ crystal inverse-mass and Stark polarizability
  tensors in `contract_medium`.
- **Quasi-static & Keldysh analysis (`gasfir.quasistatic`, `gasfir.keldysh`)**:
  Newton saddle-point solver on the exact kernel phase, closed-form
  non-adiabatic GASFIR Keldysh exponent $f(\gamma, \beta)$, and cycle-averaged
  saddle-point rates with truncation bounds.

### Changed

- **Requires `jax < 0.12`**: jax 0.12 runs code inside compiled loops
  (`lax.map`, `lax.scan`) on one CPU core.  gasfir loops over pulses and MCMC
  walkers that way, so TIPTOE scans, batch fits and sampling run about 5×
  slower on a CPU (`benchmarks/RESULTS_jax_loop_threads.md`).  The limit will
  be lifted once gasfir's loops no longer depend on this.  Gradients through
  the saddle-point solver (`quasistatic_rate`, `monochromatic_rate`, the
  Keldysh rates) are already safe under jax 0.12, which made the gradient of
  `hypot` at the origin NaN.
- **Unified polarization kernel**: linear, elliptical/circular, and 3-D
  polarizations share a single bilinear-form implementation rather than
  separate scalar and circular kernels.
- **Quadrature-based pulse field integrals**: pulse vector-potential moments
  ($\int A\,\mathrm{d}t$, $\int A_i A_j\,\mathrm{d}t$,
  $\int E_i E_j\,\mathrm{d}t$) are computed via mean-detrended cumulative
  Simpson quadrature with $E(t) = -\mathrm{d}A/\mathrm{d}t$ via `jax.jacfwd`,
  replacing hand-derived $\cos^N$ closed-form antiderivatives.
- **Per-atom `a0` normalization for crystalline solids**: all solid parameter
  sets store `a0` per atom alongside explicit unit-cell metadata
  (`gasfir.normalization.Cell`), with conversion across `"per_atom"`,
  `"per_cell"`, `"per_bohr3"`, and `"per_cm3"`.
- **Performance**: XLA fast-math enabled by default on CPU
  (`GASFIR_NO_FAST_MATH=1` opts out), 1.56× on its own.  On the same grid, v2
  evaluates about 1.5× faster than GASFIR v1.x on CPU (51-pulse Argon scan:
  1093 vs. 1652 ms at `dT = 0.125`; `benchmarks/RESULTS_v1_speedup.md`), and an
  NVIDIA A100 GPU is 444× faster than a single CPU core on 100-pulse batches.
  The default `dT` is twice as fine as v1's, so a default evaluation costs
  more than v1's did.

### Fixed

- **Oscillatory-integral Taylor branch coefficient**: corrected the
  small-$\Delta\phi$ Taylor coefficient in `integrate_oscillating` from `1/8`
  (first-order) to `1/12` (second-order).
- **Stark phase $T$-scaling**: unified the static-polarizability phase term
  across the grid and quasi-static kernels so the Stark shift scales linearly
  with excursion half-time $T$.
- **Grid window index rounding**: fixed integer index truncation on
  `t_min / dt` ratios landing just below an integer boundary in `Grid`.
