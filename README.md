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
- Unit conversions between atomic units

## Installation

```bash
pip install gasfir
```

## Quick Start

```python
import numpy as np
from gasfir import LaserField, get_diabatic_ionization_rate, get_diabatic_ionization_probability, get_parameters, AtomicUnits

# convert FWHM in femtoseconds to atomic units
fwhm_au= 9/AtomicUnits.fs  # 30 fs in atomic units
# Method 1: Create a laser pulse
laser = LaserField()
laser.add_pulse(
    central_wavelength=800,  # nm
    peak_intensity=5e14,     # W/cm^2
    CEP=0,                   # rad
    FWHM=fwhm_au,            # au
    envelope_N=8             # cos^N envelope
)
# Method2: Generate LaserField object using x_data and y_data
from gasfir import PulseFitter
x_data = np.linspace(-100, 100, 1000)  # Time data in atomic units
y_data = np.cos(0.5*np.pi*x_data/200)**2*np.cos(0.25*x_data)  # Simulated electric field data
fitter = PulseFitter(x_data, y_data)
fitter.fit()  # Fit the data
laser = fitter.get_pulse()  # Get the fitted pulse


# Method 1: Use pre-defined parameters for a specific medium
print(get_parameters()) # List available media
params = get_parameters("Helium")  # or "Helium", etc.

# Method 2: Define custom parameters
custom_params = {
    'E_g': 0.5,      # Ionization potential (a.u.)
    'a1': 1.0,      # Time constant for Gaussian smearing
    'a0': 1.0,       # Normalization factor
    'a5': 0.1,       # xi1 term multiplier
    'a6': 0.1,       # xi2 term multiplier
    'a4': 0.5,       # Denominator power
    't4': 1.0,       # xi1 power
    't5': 1.0,       # xi2 power
    'αPol': 0.0,     # Polarizability
    'a2': 1.0,       # Exponential decay for term1
    'a3': 1.0        # Exponential decay for term2
}

# Calculate ionization probability
prob = get_diabatic_ionization_probability(laser, params)
print(f"Ionization probability: {prob:.2e}")

# Calculate ionization rates
t = np.linspace(-100, 100, 1000)  # Time grid in atomic units
rates = get_diabatic_ionization_rate(t, laser, params)
```

## API Reference

### LaserField Class

The main class for defining laser pulses and calculating their properties.

```python
class LaserField:
    def __init__(self, cache_results=True):
        """Initialize laser field with optional caching."""
        
    def add_pulse(self, central_wavelength, peak_intensity, CEP, FWHM, 
                 envelope_N=8, a0=0.0):
        """Add a new pulse to the field.
        
        Args:
            central_wavelength: Central wavelength in nm
            peak_intensity: Peak intensity in W/cm^2
            CEP: Carrier-envelope phase in radians
            FWHM: Full width at half maximum in au
            envelope_N: Power of cosine envelope (default: 8)
            a0: Time offset (default: 0.0)
        """
        
    def Vector_potential(self, t):
        """Calculate vector potential at given time(s)."""
        
    def Electric_Field(self, t):
        """Calculate electric field at given time(s)."""
```

#### Example Usage

```python
# Create a laser field with a single pulse
laser = LaserField()
laser.add_pulse(
    central_wavelength=800,  # nm
    peak_intensity=1e14,     # W/cm^2
    CEP=0,                   # rad
    FWHM=120,                 # au
    envelope_N=8             # cos^N envelope
)
    # Calculate electric field at a specific time
    t = np.linspace(-100, 100, 1000)  # Time grid in atomic units
    electric_field = laser.Electric_Field(t)
```





### PulseFitter Class

The `PulseFitter` class is designed to fit experimental electric field data using multiple cos8 pulses. It returns the corresponding laser field object, allowing for detailed analysis and manipulation of laser pulse parameters.

```python
class PulseFitter:
    """
    A class to fit experimental electric field data with multiple cos8 pulses and return the corresponding laser field object.
    """
    def __init__(self, x_data, y_data, num_pulses=25, phase_shift=0):
        """
        Initialize the pulse fitter.
        
        Args:
            x_data (np.ndarray): Time data points (in atomic units)
            y_data (np.ndarray): Electric field data points (in atomic units)
            num_pulses (int): Number of cos8 pulses to use for fitting
            phase_shift (float): Phase shift to apply to the data so that one gets desired cep, for example: cosine pulse with single strongest peak at t=0
        """
```

#### Methods

- **_setup_parameters**: Sets up initial parameters for the fit, including intensity, wavelength, FWHM, and phase shift.
  
- **_residual**: Calculates the residual for fitting by comparing the experimental data with the fitted pulse's electric field.

- **fit**: Performs the fitting procedure, adjusting parameters to minimize the residuals between the experimental data and the model.

- **get_pulse**: Returns the time grid and the electric field of the fitted pulse. It can also adjust the fitted pulse to a target intensity.

- **plot_results**: Plots the fitting results, comparing the experimental data with the fitted electric field.

#### Example Usage

```python
import numpy as np

# Sample data
x_data = np.linspace(-100, 100, 1000)  # Time data in atomic units
y_data = np.random.normal(size=x_data.shape)  # Simulated electric field data

# Initialize the PulseFitter
fitter = PulseFitter(x_data, y_data)

# Fit the data
fitter.fit()

# Get the fitted pulse
fitted_pulse = fitter.get_pulse()

# Plot the results
fitter.plot_results()
```

This class provides a powerful tool for researchers working with laser fields, enabling them to accurately model and analyze experimental data.


### Kernel Functions

```python
def get_diabatic_ionization_rate(t_grid, laser_field, param_dict, dT=0.25, 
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

def get_diabatic_ionization_probability(laser_field, param_dict, dt=2.0, dT=0.25,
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
def get_quasi_static_rate_for_field(field, param_dict)
"""
    Calculates the ionization rate for a defined pulse based on the provided electric field strengths and parameters.

    Args:
        field (float64/np.ndarray): The grid of electric field strengths.
        param_dict (dict): dictionary of parameters (see get_parameters function).

    Returns:
        np.ndarray: An array of ionization rates corresponding to the input electric field strengths, with shape (field.size).

"""

def get_rate_quasi_static_limit(t_grid, laser_field, param_dict)
"""
    Calculates the quasi-static ionization rates for a defined pulse based on the provided time grid and laser field.

    Args:
        t_grid (np.ndarray): The grid of moments of ionization.
        laser_field (LaserField): An object representing the laser field.
        param_dict (dict): A dictionary containing parameters for ionization rate calculation.

    Returns:
        np.ndarray: An array of quasi-static ionization rates corresponding to the input time grid, with shape (t_grid.size).
"""


def get_probability_quasi_static_limit(laser_field, param_dict, dt=2)
"""
    Calculates the ionization probability for a defined pulse based on the provided laser field and parameters.

    Args:
        laser_field (LaserField): An object representing the laser field.
        param_dict (dict): A dictionary containing parameters for ionization probability calculation.
        dt (float64, optional): The time step at which the ionization rate is computed for integration. Default is 2.

    Returns:
        float64: The total ionization probability for the given pulse.
    """
```


### Parameter Dictionary
```python
    def get_parameters(media_name):
        """Get pre-defined parameters for a specific medium.
        
        Args:
            media_name: Name of the medium (e.g., "Hydrogen", "Helium", etc.)
            
        Returns:
        if media_name in predefined_parameters:
            Dictionary of parameters for the specified medium
        elif media_name==None:
            list of available mediums
        else:
            Raises ValueError if the medium is not recognized. And provides list of available mediums
        """

    """
```

The parameters can be obtained in two ways:

1. Using pre-defined parameters for common gases:
```python
params = get_parameters("Hydrogen")  # or "Helium", "Neon", etc.
```

2. Defining custom parameters:

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| E_g | Ionization potential (a.u.) | 0.5 |
| a1 | Time constant for Gaussian smearing | 1.0 |
| a0 | Normalization factor | 1.0 |
| a5 | xi1 term multiplier | 1.0 |
| a6 | xi2 term multiplier | 1.0 |
| a4 | Denominator power | 0.5 |
| t4 | xi1 power | 1.0 |
| t5 | xi2 power | 1.0 |
| αPol | Polarizability | 0.0 |
| a2 | Exponential decay for term1 | 1.0 |
| a3 | Exponential decay for term2 | 1.0 |

### Available Media

The following media have pre-defined parameters:
- Hydrogen
- SiO2_sbe
- Si_TBmBJ : from TDDFT with Tran-Blaha meta-GGA exchange with Perdew-Wang correlation
- diamond_TBmBJ : from TDDFT with Tran-Blaha meta-GGA exchange with Perdew-Wang correlation
(More can be added based on experimental data)


### Utility Functions
```python
def create_pulse(wavel, intens, cep, fwhmCyc):
    """
    Create a LaserField object with specified parameters.
    Args:
        wavel (float): Central wavelength in nm.
        intens (float): Peak intensity in W/cm^2.
        cep (float): Carrier envelope phase in radians.
        fwhmCyc (float): FWHM of the pulse in optical cycles.
    Returns:
        LaserField: An instance of the LaserField class with the specified parameters.
    """
```

### AtomicUnits Class

    The `AtomicUnits` class provides essential constants and conversion factors between SI units and atomic units, facilitating calculations in quantum mechanics and atomic physics.

    ```python
    class AtomicUnits:
        """Constants in atomic units.
        
        This class provides conversion factors between SI units and atomic units,
        as well as fundamental constants in atomic units.
        """
        
        meter: float = 5.2917720859e-11  # atomic unit of length in meters
        nm: float = 5.2917721e-2  # atomic unit of length in nanometres
        second: float = 2.418884328e-17  # atomic unit of time in seconds
        fs: float = 2.418884328e-2  # atomic unit of time in femtoseconds
        Joule: float = 4.359743935e-18  # atomic unit of energy in Joules
        eV: float = 27.21138383  # atomic unit of energy in electronvolts
        Volts_per_meter: float = 5.142206313e+11  # atomic unit of electric field in V/m
        Volts_per_Angstrom: float = 51.42206313  # atomic unit of electric field in V/Angström
        speed_of_light: float = 137.035999  # vacuum speed of light in atomic units
        Coulomb: float = 1.60217646e-19  # atomic unit of electric charge in Coulombs
        PW_per_cm2_au: float = 0.02849451308  # PW/cm^2 in atomic units
    ```

#### Usage

    You can use the `AtomicUnits` class to easily access these constants in your calculations, ensuring consistency and accuracy when converting between different unit systems.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use GASFIR in your research, please cite:

```bibtex
@article{gasfir2025,
    author = {Agarwal, Manoram},
    title = {GASFIR: General Approximator for Strong Field Ionization Rates},
    year = {2025},
    journal = {In preparation}
}
```

