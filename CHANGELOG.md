# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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