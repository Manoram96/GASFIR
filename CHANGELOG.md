# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.1] - 2026-10-13

### Fixed
- Kernel: in the GASFIR kernel loop `EF[tp]`, `EF[tm]` were read before the
  bounds check; Numba does not check bounds, so near the grid ends this read
  past the array (undefined behaviour; values unused, results unchanged).
  Found by running the tests with `NUMBA_DISABLE_JIT=1`.

### Changed
- CI: coverage moved from `test` to a new `coverage` job that runs with
  `NUMBA_JIT_COVERAGE=1` and an empty Numba cache, so `@njit` kernels are no
  longer counted as untested (lines counted when compiled).  Local run: 34 %
  → 42 %, 97 tests pass in ~5 min.
- `.gitattributes`: data, plot exports (`*.html`), notebooks and scratch /
  retrieval-run folders excluded from the repository language statistics
  (the Data/withFit plotly HTML files made the project show as ~93 % HTML).

## [1.1.0] - 2026-10-13

### Fixed
- Retrieval: after MCMC each parameter was rounded on its own within its
  marginal 1-σ interval (`get_cleanest_value` on the median).  For
  correlated parameters this leaves the joint optimum (SiO2_TBmBJ: χ² 12.2 at
  the least-squares optimum, 278 after rounding).  New
  `snap_parameters_jointly`: starts from the best point (maximum-posterior
  sample or least-squares input), rounds one parameter at a time within its
  *conditional* σ (given those already rounded), re-optimises the rest with
  least squares, and checks the total χ² increase (budget
  `emcee_snap_dchi2`, default 1; falls back to unrounded values).
- emcee chain too short and repeatedly discarded: after each `emcee_nsteps`
  the drift check compared the posterior with the reference values (for cold
  starts the generic defaults, so it always "drifted"), then reset the HDF5
  chain and restarted from a 1e-4 ball at the rounded medians.  Now one chain
  is extended in `emcee_nsteps` segments until it is `emcee_n_tau` (50)
  autocorrelation times long and τ changed < 5 % over a segment (at most
  `emcee_max_autocorr_loops` segments).  The chain is never reset; an existing
  HDF5 chain is continued, so an unconverged run can simply be rerun.
  `emcee_extend_chain=False` restores the old loop (restarts now from the
  best point).
- Rounding after MCMC prefers parameter-store values only (not cold-start
  defaults or a user's starting point, which would be kept unrounded).

### Changed
- Default MCMC behaviour of the retrieval (results differ from 1.0.2): one
  chain extended to convergence instead of drift restarts, and joint instead
  of per-parameter rounding.  Set `emcee_extend_chain=False` and
  `emcee_snap="independent"` to reproduce 1.0.2.

### Added
- Parameter set `SiO2_TBmBJ` (alpha-quartz, retrieved from SALMON TBmBJ
  TDDFT excitation data with the 1.1.0 retrieval; a0 = 60 per 18-atom cell of
  1525.2 bohr^3, stored per bohr^3 with lattice constant 1 like
  `SiO2_Ulmic`).
- `RetrievalConfig.emcee_snap` / `run_mcmc(snap=...)` /
  `post_process_mcmc(snap=...)`: `"joint"` (default), `"independent"`
  (previous behaviour) or `"none"`.  `post_process_mcmc` uses the Gaussian
  (chain-covariance) variant, as no model is evaluated there.
- `RetrievalConfig.emcee_extend_chain`, `emcee_n_tau`; `run_mcmc(extend_chain=,
  n_tau=)`.
- tests/test_retrieval_snap.py (joint rounding; chain extended to 50 τ and
  resumed from HDF5).

## [1.0.2] - 2026-06-10

### Fixed
- README: use an absolute URL for the changelog link so it renders as a
  working link on the PyPI project page (relative links 404 there).

## [1.0.1] - 2026-06-10

### Changed
- Updated crystal reference parameters in the parameter store (Si_TBmBJ,
  SiO2_Ulmic) to the latest retrieved values.

### Added
- Pre-commit hooks (black/isort auto-format on commit, test reminder on push)
  and pinned linter versions for reproducible CI.

### Fixed
- Documentation: corrected exact-SFA invocation (`kernel_type="exact_SFA"`)
  and removed references to non-existent functions.

## [1.0.0] - 2026-06-01

First stable release, accompanying the published paper
(Agarwal, Scrinzi & Yakovlev, *Phys. Rev. A* **113**, L021101, 2026).

### Added
- Comprehensive test suite with unit, integration, and performance tests
- GitLab CI/CD pipeline for automated testing, building, and publishing
- Sphinx-based documentation with auto-generated API docs
- Development scripts for setup, release management, and documentation generation
- TestPyPI publishing strategy for development and testing
- Manual PyPI publishing for stable releases only
- Code quality tools (black, isort, flake8, mypy)
- Security scanning with safety and bandit
- Performance testing framework
- Development environment setup script
- Installation script for development versions from TestPyPI

### Changed
- Refactored test structure into organized test classes
- Updated all documentation to reflect current API
- Improved error handling and validation in tests
- Enhanced README with comprehensive development guidelines
- Updated installation instructions for TestPyPI development versions

### Removed
- Legacy `LaserField` class (replaced with `Pulse` and `CosNPulse` classes)
- Old test files and legacy code references

## [0.6.0] - 2024-01-01

### Added
- Core ionization rate calculation functions
- Pulse creation and management utilities
- Parameter store for different atomic/molecular systems
- Fitting functions for parameter optimization
- Basic test framework

### Technical Details
- Implemented GASFIR, exact SFA, and quasi-static methods
- Added support for multiple pulse types (CosNPulse, SumOfPulses)
- Integrated Numba for performance optimization
- Added parameter fitting capabilities with lmfit

## [0.5.0] - 2023-12-01

### Added
- Beta version with core functionality
- Basic ionization rate calculations
- Laser field modeling capabilities

### Changed
- Improved performance with Numba optimization
- Enhanced parameter handling

## [0.4.0] - 2023-11-01

### Added
- Alpha version with experimental features
- Initial implementation of GASFIR algorithm
- Basic API structure

### Changed
- Refactored code structure
- Improved documentation

## [0.3.0] - 2023-10-01

### Added
- Early development version
- Core mathematical implementations
- Basic testing framework

## [0.2.0] - 2023-09-01

### Added
- Initial prototype
- Basic ionization calculations
- Simple laser field models

## [0.1.0] - 2023-08-01

### Added
- Project initialization
- Basic project structure
- Initial documentation

---

## Release Notes

### Version 0.6.0
This is the first stable release of GASFIR, providing a comprehensive toolkit for strong field ionization calculations. The package includes:

- **Three ionization methods**: GASFIR, exact SFA, and quasi-static
- **Flexible laser modeling**: Support for single and multiple laser pulses
- **High performance**: Numba-optimized calculations
- **Extensive parameter sets**: Pre-built parameters for common atoms and molecules
- **Comprehensive API**: Easy-to-use functions for all calculations
- **Parameter fitting**: Tools for optimizing parameters to experimental data

### Breaking Changes
- None (first release)

### Migration Guide
- Not applicable (first release)

### Known Issues
- None reported

### Future Plans
- Additional parameter sets for more materials
- Enhanced visualization tools
- Integration with experimental data analysis
- GPU acceleration support
- Extended documentation and tutorials 