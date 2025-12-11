# GASFIR: General Approximator for Strong Field Ionization Rates

[![PyPI version](https://badge.fury.io/py/gasfir.svg)](https://badge.fury.io/py/gasfir)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://gasfir.readthedocs.io)
[![Tests](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/pipeline.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)
[![Coverage](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/coverage.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)

A comprehensive Python package for calculating ionization rates and probabilities in atoms and molecules under strong laser fields. GASFIR implements three different methods:

1. **GASFIR** (Gaussian Smoothed Field Ionization Rates)
2. **Exact SFA** (Strong Field Approximation)
3. **QS** (Quasi-Static)

## Features

- **Multiple Ionization Methods**: Support for GASFIR, exact SFA, and quasi-static calculations
- **Flexible Laser Field Modeling**: Create single or multiple laser pulses with various parameters
- **Pre-built Parameter Sets**: Ready-to-use parameters for common atoms and molecules
- **High Performance**: Optimized with Numba for fast calculations
- **Comprehensive Documentation**: Detailed API documentation and examples
- **Extensive Testing**: Thorough test suite with high coverage
- **CI/CD Pipeline**: Automated testing, building, and publishing to PyPI

## Quick Start

### Installation

```bash
pip install gasfir
```

For development installation with all optional dependencies:

```bash
pip install gasfir[dev,docs]
```

### Basic Usage

```python
from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

# Create a laser pulse (FWHM specified in optical cycles)
laser = create_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30 optical cycles

# Get parameters for hydrogen
params = get_parameters("Hydrogen_SFA")

# Calculate ionization probability
prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
print(f"Ionization probability: {prob:.6f}")
```

### Multiple Laser Pulses

```python
from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

# Create multiple laser pulses
laser1 = create_pulse(800, 1e14, 0, 30)      # Main pulse
laser2 = create_pulse(400, 5e13, np.pi/2, 20) # Second harmonic

# Calculate ionization probability for each pulse
params = get_parameters("Hydrogen_SFA")
prob1 = get_diabatic_ionization_probability(laser_field=laser1, param_dict=params)
prob2 = get_diabatic_ionization_probability(laser_field=laser2, param_dict=params)
print(f"Main pulse ionization probability: {prob1:.6f}")
print(f"Second harmonic ionization probability: {prob2:.6f}")
```

### Creating CosNPulse Directly

```python
from gasfir import CosNPulse, fwhmOC_to_fwhmAU, get_parameters, get_diabatic_ionization_probability

# Convert optical cycles to atomic units for CosNPulse constructor
fwhm_oc = 30  # optical cycles
fwhm_au = fwhmOC_to_fwhmAU(fwhm_oc, 800)  # Convert to atomic units

# Create CosNPulse directly (requires FWHM in atomic units)
laser = CosNPulse(800, 1e14, 0, fwhm_au, N=8)

# Calculate ionization probability
params = get_parameters("Hydrogen_SFA")
prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
print(f"Ionization probability: {prob:.6f}")
```

### Rate Calculations

```python
from gasfir import create_pulse, get_parameters, get_diabatic_ionization_rate

# Create laser pulse
laser = create_pulse(800, 1e14, 0, 30)
params = get_parameters("Hydrogen_SFA")

# Calculate ionization rate over time
t_grid = laser.get_tGrid_dt(dt=0.1)
rates = get_diabatic_ionization_rate(t_grid=t_grid, laser_field=laser, param_dict=params)

# Plot the results
import matplotlib.pyplot as plt
plt.plot(t_grid, rates)
plt.xlabel('Time (a.u.)')
plt.ylabel('Ionization Rate (a.u.)')
plt.title('Ionization Rate vs Time')
plt.show()
```

## Documentation

Comprehensive documentation is available at [https://gasfir.readthedocs.io](https://gasfir.readthedocs.io).

The documentation includes:
- **Installation Guide**: Detailed installation instructions and troubleshooting
- **User Guide**: Step-by-step tutorials and examples
- **API Reference**: Complete API documentation with examples
- **Development Guide**: Contributing guidelines and development setup

## Development

### Setting Up Development Environment

1. Clone the repository:
   ```bash
   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir
   ```

2. Install in development mode:
   ```bash
   pip install -e ".[dev,docs]"
   ```

3. Run tests:
   ```bash
   pytest tests/ -v
   ```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src/gasfir --cov-report=html

# Run specific test file
pytest tests/test_gasfir.py

# Run performance tests
pytest tests/test_integration.py::TestPerformanceIntegration
```

### Code Quality

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

### Building Documentation

```bash
cd docs
make html
make livehtml  # For live reload during development
```

## CI/CD Pipeline

This project uses GitLab CI/CD for automated testing, building, and publishing:

### Pipeline Stages

1. **Test**: Runs linting, type checking, and tests on multiple Python versions
2. **Build**: Creates distribution packages and builds documentation
3. **Publish**: Publishes to PyPI (production) or TestPyPI (release candidates)

### Automated Tasks

- **Testing**: Runs on all branches and merge requests
- **Security Scanning**: Checks for vulnerabilities in dependencies
- **Performance Testing**: Validates calculation performance
- **Documentation Building**: Auto-generates and builds documentation
- **Package Publishing**: Automatically publishes to TestPyPI for development, PyPI for stable releases

### Release Process

1. Create a new version tag:
   ```bash
   python scripts/release.py patch  # or minor, major
   ```

2. The CI/CD pipeline will automatically:
   - Run all tests
   - Build the package
   - Publish to TestPyPI (for development and testing)
   - Update documentation

3. For production releases:
   - Manual approval required for PyPI publishing
   - Only stable releases (no alpha/beta/rc) are published to PyPI
   - TestPyPI is used for all development and pre-release versions

### Publishing Strategy

- **TestPyPI**: Used for all development, testing, and pre-release versions
  - Automatic publishing on every commit to main branch
  - Automatic publishing for alpha, beta, and release candidate tags
  - Great for testing and development feedback

- **PyPI (Production)**: Used only for stable releases
  - Manual approval required
  - Only for tags matching `vX.Y.Z` (no alpha/beta/rc)
  - Reserved for significant, stable releases

## Contributing

We welcome contributions! Please see our [Contributing Guide](docs/development/contributing.rst) for details.

### Development Workflow

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest tests/`
6. Commit your changes: `git commit -m "feat: add new feature"`
7. Push to your fork: `git push origin feature/your-feature`
8. Create a merge request

### Code Style

We use:
- **Black** for code formatting
- **isort** for import sorting
- **flake8** for linting
- **mypy** for type checking

### Commit Messages

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation changes
- `style:` for formatting changes
- `refactor:` for code refactoring
- `test:` for adding tests
- `chore:` for maintenance tasks

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use GASFIR in your research, please cite:

```bibtex
@software{gasfir2024,
  title={GASFIR: General Approximator for Strong Field Ionization Rates},
  author={Agarwal, Manoram},
  year={2024},
  url={https://gitlab.mpcdf.mpg.de/gaf/gasfir}
}
```

## Support

- **Documentation**: [https://gasfir.readthedocs.io](https://gasfir.readthedocs.io)
- **Issues**: [GitLab Issues](https://gitlab.mpcdf.mpg.de/gaf/gasfir/issues)
- **Email**: manoram.agarwal@mpq.mpg.de

## Acknowledgments

This work was supported by the Max Planck Institute for Quantum Optics (MPQ).

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for a detailed list of changes.

