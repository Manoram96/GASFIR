# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project uses
[semantic versioning](https://semver.org/).

## [2.0.0] - 2026-11-16

GASFIR v2.0 is a complete JAX-native architecture succeeding GASFIR v1.0.2,
making the strong-field ionization kernel, pulse representations, and
quasi-static / Keldysh models end-to-end differentiable and vectorised across
CPUs and GPUs.

### Added

- **Unified JAX package (`gasfir` v2.0.0)**: renamed internal package to `gasfir`
  with `GASFIR_*` environment variables (retaining `GASFIR_JAX_*` fallback).
- **Complete published parameter store (`gasfir.parameter_sets`)**: all 14 atomic
  and solid parameter sets (`H_diabatic`, `H_SFA`, `H_QS`, `Ar_SAE`, `He_Hacc5`,
  `Ne_Hacc4_QS`, `K_QS`, `Rb_QS`, `Cs_QS`, `Fr_QS`, `SiO2_Ulmic`, `SiO2_TBmBJ`,
  `Diamond_TBmBJ`, `Si_TBmBJ`) carry their complete fitted parameters
  (`E_g, a0, a1..a4, m_eff`), per-atom `a0` with crystal `Cell` metadata,
  standard aliases (`PARAMETER_ALIASES`), and direct conversion to `KernelParams`
  via `ParameterSet.to_kernel_params()`.
- **NIST atomic database (`gasfir.atomic_data`) & SI unit helpers (`gasfir.units`)**:
  ground-state ionization potentials for all 118 elements, static dipole
  polarizabilities, `get_ionization_potential` (resolving `parameter_sets` names,
  NIST symbols/names, and simulation dataset keys), and SI conversion functions
  (`au_to_m`, `m_to_au`, `au_to_angstrom`, `angstrom_to_au`, `au_to_s`, `s_to_au`,
  `au_to_joule`, `joule_to_au`, `au_to_Vm`, `Vm_to_au`, `intensity_Wcm2_to_au`,
  `au_to_intensity_Wcm2`).
- **Complete pulse suite & diagnostics (`gasfir.pulses`)**:
  - `FlatTopPulse` (`flatTopPulse` alias) and `create_flattop_pulse`.
  - `FlatFrequencyPulse` (`SincPulse` alias) for Tukey-windowed sinc pulses.
  - `PolarizedPulse` for embedding 1-D pulses along arbitrary 2-D/3-D polarization
    vectors.
  - Pulse diagnostic methods (`keldysh_parameter`, `ponderomotive_energy`,
    `peak_field_au`, `peak_intensity_Wcm2`, `central_wavelength_nm`,
    `get_electric_field`, `get_vector_potential`).
- **Vectorised `PumpProbe`, `TIPTOE`, and `NPS` (`gasfir.pulses`)**:
  - Bandgap-aware Nyquist delay grid generation (`return_delay_array`) using
    `w_max = max(w_pump, w_probe, E_g)`.
  - Vectorised `precompute` across all delays into a `PumpProbeBatch`.
  - `TIPTOE`: collinear pump–probe differential ionization yield
    `P(pump + probe(tau)) - P(pump)`.
  - `NPS`: orthogonal 2-D pump–probe residual drift current
    `J_i(tau) = int Gamma(t_b; tau) sum_j (M^-1)_{ij} A_j(t_b; tau) dt_b`,
    supporting isotropic `I / m_eff` or custom anisotropic `inv_mass` tensors and
    an impulsive `gate_only=True` mode.
- **Retrieval pipeline (`gasfir.retrieval`)**: CMA-ES → Levenberg–Marquardt →
  Goodman–Weare ensemble sampling, with bit-identical CMA-ES trajectory to v1.x
  verified by `benchmarks/check_cma_parity.py`.
- **Stratified validation reporting & LaTeX report (`generate_latex_report`)**:
  cross-tabulation of held-out residuals by categorical axes, rendered as aligned
  text, LaTeX `tabular`, heatmaps, and a standalone compilable LaTeX report.
- **Chain checkpointing (`ChainWriter`)**: incremental HDF5/npz checkpointing
  every 25 steps and `post_process_mcmc` with `burn_fraction` re-slicing.
- **Bound strictness as a dial (`Parameter.taper`)**: soft Gaussian bound
  penalties implemented as extra residual rows.
- **Memory calibration (`calibrate_bytes_per_element`)** and **cgroup limit
  detection** for SLURM clusters.
- **Spectral `dT` selection**: excursion step chosen from the p90 cumulative
  power spectrum, reducing work by 40% at better accuracy.
- **Anisotropic media end to end**: full `(3, 3)` inverse-mass and Stark
  polarizability tensors through `contract_medium` (batched), automatic
  projection of a diagonal crystal mass tensor onto off-diagonal terms for
  tilted orthogonal pulses, automatic polarization-dimension inference,
  elliptical pulse helpers, and NPS orthogonal-polarization / probe-polarization
  benchmarks.  The anisotropic kernel derivation is written out in
  `derivations/anisotropic_gasfir_derivation.tex` and machine-verified step by
  step by `derivations/verify_anisotropic_derivation.py` (SymPy).
- **Theory documentation**: `docs/theory/model.rst` states the full v2 model
  (rate integral, field quantities, phase, pre-exponential, parameter table)
  with a measured validity discussion of the quasi-static and cycle-averaged
  saddle-point reductions.

### Changed

- **XLA fast-math on by default** — 1.51× speedup on CPU (`GASFIR_NO_FAST_MATH=1`
  opts out).
- **Finite differences are the default Jacobian** (`lm_jacobian_mode="fd"`,
  `lm_fd_step=1e-6`), measured 3.34× faster per Jacobian and 5× lower peak memory
  than forward-mode AD.
- **`lm_tol` 1e-10 → 1e-8** and **`lm_max_iter` 60 → 120**.
- **Persistent compilation caching off by default** (`GASFIR_CACHE=1` opts in,
  with LRU size cap `GASFIR_CACHE_MAX_BYTES`).
- **Combined CPU speedup: 2.87× faster than v1.x** per evaluation (556 ms vs
  1593 ms); **444× faster on an NVIDIA A100 GPU** than 1 CPU core.

### Fixed

- **`nmin` floor bug** in `grids.py` on float ratios landing just below an integer.
- **v1.x DE normalisation bug** where differential evolution searched unnormalised
  bounds while `_scalar_objective` denormalised internally.
- **Oscillatory-integral Taylor branch coefficient** corrected from `1/8` (first
  order) to `1/12` (second order).
- **Stark phase `T`-scaling** unified across grid and quasi-static kernels.
- **CMA-ES `cma_seed = 0` warning** and minimum 2-parameter check.
- **Finite differences at a cliff** retrying the opposite step direction when a
  forward step lands in a non-finite region.
- **`save_result` / `load_result`** now round-trip `Parameter.taper`, `snap`,
  `snap_joint`, and `chisqr_snapped`.
- **Batched saddle-point rates returned scattered NaNs** under fused XLA CPU
  codegen: `jnp.abs` on complex128 evaluates as 0/0 at the origin once fused,
  which poisoned `solve_saddle` whenever a Newton step hit exact convergence.
  All complex magnitudes now go through `hypot`; batched `quasistatic_rate` is
  all-finite across every stored parameter set (regression-tested).
- **`run_local_polish`** resets `_TANGENT_WIDTH` to `0` on exit.
