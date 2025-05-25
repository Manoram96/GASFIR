# GASFIR: General Approximator for Strong Field Ionization Rates

GASFIR is a Python package for calculating ionization rates and probabilities in atoms and molecules under strong laser fields. It implements three different methods:

1. GASFIR (General Approximator for Strong Field Ionization Rates)
2. Exact SFA (Strong Field Approximation)
3. QS (Quasi-Static)

## Features

- Calculate ionization rates and probabilities for arbitrary laser pulses
- Pre-defined parameters for common atomic, molecular gases and solids 
- Support for multiple pulse configurations
- Efficient computation using Numba JIT compilation
- Caching of intermediate results for better performance
- Comprehensive API for laser field manipulation
- Unit conversions between SI and atomic units

## Installation

```bash
pip install gasfir
```

## Quick Start

```python
import numpy as np
from gasfir import LaserField
from gasfir.kernels import IonRate, IonProb, get_parameters

# Create a laser pulse
laser = LaserField()
laser.add_pulse(
    central_wavelength=800,  # nm
    peak_intensity=1e14,     # W/cm^2
    CEP=0,                   # rad
    FWHM=30,                 # fs
    envelope_N=8             # cos^N envelope
)

# Method 1: Use pre-defined parameters for a specific medium
params = get_parameters("Hydrogen")  # or "Helium", "Neon", etc.

# Method 2: Define custom parameters
custom_params = {
    'E_g': 0.5,      # Ionization potential (a.u.)
    'tau': 1.0,      # Time constant for Gaussian smearing
    't0': 1.0,       # Normalization factor
    't1': 0.1,       # xi1 term multiplier
    't2': 0.1,       # xi2 term multiplier
    't3': 0.5,       # Denominator power
    't4': 1.0,       # xi1 power
    't5': 1.0,       # xi2 power
    'αPol': 0.0,     # Polarizability
    'e1': 1.0,       # Exponential decay for term1
    'e2': 1.0        # Exponential decay for term2
}

# Calculate ionization probability
prob = IonProb(laser, params)
print(f"Ionization probability: {prob:.2e}")

# Calculate ionization rates
t = np.linspace(-100, 100, 1000)  # Time grid in atomic units
rates = IonRate(t, laser, params)
```

## API Reference

### LaserField Class

The main class for defining laser pulses and calculating their properties.

```python
class LaserField:
    def __init__(self, cache_results=True):
        """Initialize laser field with optional caching."""
        
    def add_pulse(self, central_wavelength, peak_intensity, CEP, FWHM, 
                 envelope_N=8, t0=0.0):
        """Add a new pulse to the field.
        
        Args:
            central_wavelength: Central wavelength in nm
            peak_intensity: Peak intensity in W/cm^2
            CEP: Carrier-envelope phase in radians
            FWHM: Full width at half maximum in fs
            envelope_N: Power of cosine envelope (default: 8)
            t0: Time offset (default: 0.0)
        """
        
    def Vector_potential(self, t):
        """Calculate vector potential at given time(s)."""
        
    def Electric_Field(self, t):
        """Calculate electric field at given time(s)."""
```

### Kernel Functions

```python
def IonRate(t_grid, laser_field, param_dict, dT=0.25, 
           kernel_type="GASFIR", ret_tgrid=False):
    """Calculate ionization rates.
    
    Args:
        t_grid: Time grid for ionization moments
        laser_field: LaserField object
        param_dict: Dictionary of kernel parameters
        dT: Time step for integration
        kernel_type: "GASFIR" or "exact_SFA"
        ret_tgrid: Whether to return time grid
    
    Returns:
        Array of ionization rates
    """

def IonProb(laser_field, param_dict, dt=2.0, dT=0.25,
           filterTreshold=0.0, kernel_type="GASFIR", ret_Rate=False):
    """Calculate total ionization probability.
    
    Args:
        laser_field: LaserField object
        param_dict: Dictionary of kernel parameters
        dt: Time step for rate calculation
        dT: Time step for kernel integration
        filterTreshold: Threshold for filtering rates
        kernel_type: "GASFIR" or "exact_SFA"
        ret_Rate: Whether to return rates array
    
    Returns:
        Total ionization probability
    """
```

## Parameter Dictionary

The parameters can be obtained in two ways:

1. Using pre-defined parameters for common gases:
```python
params = get_parameters("Hydrogen")  # or "Helium", "Neon", etc.
```

2. Defining custom parameters:

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| E_g | Ionization potential (a.u.) | 0.5 |
| tau | Time constant for Gaussian smearing | 1.0 |
| t0 | Normalization factor | 1.0 |
| t1 | xi1 term multiplier | 0.1 |
| t2 | xi2 term multiplier | 0.1 |
| t3 | Denominator power | 0.5 |
| t4 | xi1 power | 1.0 |
| t5 | xi2 power | 1.0 |
| αPol | Polarizability | 0.0 |
| e1 | Exponential decay for term1 | 1.0 |
| e2 | Exponential decay for term2 | 1.0 |

### Available Media

The following media have pre-defined parameters:
- Hydrogen
- Helium
- Neon
- Argon
- Krypton
- Xenon
(More can be added based on experimental data)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use GASFIR in your research, please cite:

```bibtex
@article{gasfir2024,
    author = {Agarwal, Manoram},
    title = {GASFIR: General Approximator for Strong Field Ionization Rates},
    year = {2024},
    journal = {In preparation}
}
```