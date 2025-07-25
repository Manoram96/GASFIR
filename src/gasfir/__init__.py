"""GASFIR: General Approximator for Strong Field Ionization Rates.

This package provides tools for calculating ionization rates and probabilities
in atoms and molecules under strong laser fields.

The package implements three different methods:
1. GASFIR (Gaussian Smoothed Field Ionization Rates)
2. Exact SFA (Strong Field Approximation)
3. QS (Quasi-Static)

Example:
    >>> from gasfir import LaserField
    >>> from gasfir.kernels import get_diabatic_ionization_rate, get_diabatic_ionization_probability
    >>> laser = LaserField()
    >>> laser.add_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30fs
    >>> params = {'E_g': 0.5, 'a1': 1.0, ...}
    >>> prob = get_diabatic_ionization_probability(laser, params)
"""

__version__ = "0.1.0"

from .field_functions import (
    AtomicUnits,
    LaserField,
    PulseFitter,
    create_pulse,
    fwhmOC_to_fwhmAU,
)

from .kernels import (
    get_diabatic_ionization_rate,
    get_diabatic_ionization_probability,
    get_rate_quasi_static_limit,
    get_probability_quasi_static_limit,
    get_quasi_static_rate_for_field,
)


from ._parameter_store import (
    get_parameters,
    _save_parameters
)

from .fitting import (
    residual_P,
    residual_QS,
    get_residuals_concat_QS_NA,
)

__all__ = [
    "AtomicUnits",
    "LaserField",
    "PulseFitter",
    "create_pulse",
    "fwhmOC_to_fwhmAU",
    "get_diabatic_ionization_rate",
    "get_diabatic_ionization_probability", 
    "get_rate_quasi_static_limit",
    "get_probability_quasi_static_limit",
    "get_quasi_static_rate_for_field",
    "get_parameters",
    "residual_P",
    "residual_QS",
    "get_residuals_concat_QS_NA",
]


# def get_diabatic_ionization_probability(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the ionization probability for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the get_diabatic_ionization_probability function.
#         **kwargs: Additional keyword arguments for the get_diabatic_ionization_probability function.

#     Returns:
#         float: The ionization probability.
#     """
#     return _calculate_probability("get_diabatic_ionization_probability", medium_name, laser_field, *args, **kwargs)

# def get_diabatic_ionization_rate(medium_name=None, laser_field=None, t_grid=None, *args, **kwargs): 
#     """
#     Calculate the ionization rate for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         t_grid (array-like): Time grid for the calculation.
#         *args: Additional arguments for the get_diabatic_ionization_rate function.
#         **kwargs: Additional keyword arguments for the get_diabatic_ionization_rate function.

#     Returns:
#         if t_grid is None:
#             tuple: The time grid and the ionization rate.
#         else:
#             float: The ionization rate, interpolated to the provided time grid.
#     """
#     return _calculate_probability("get_diabatic_ionization_rate", medium_name, laser_field, t_grid, *args, **kwargs)

# def get_probability_quasi_static_limit(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the quantum trajectory ionization probability for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the get_probability_quasi_static_limit function.
#         **kwargs: Additional keyword arguments for the get_probability_quasi_static_limit function.

#     Returns:
#         float: The quantum trajectory ionization probability.
#     """
#     return _calculate_probability("get_probability_quasi_static_limit", medium_name, laser_field, *args, **kwargs)

# def get_rate_quasi_static_limit(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the quantum trajectory ionization rate for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the get_rate_quasi_static_limit function.
#         **kwargs: Additional keyword arguments for the get_rate_quasi_static_limit function.

#     Returns:
#         float: The quantum trajectory ionization rate.
#     """
#     return _calculate_probability("get_rate_quasi_static_limit", medium_name, laser_field, *args, **kwargs)

# def _calculate_probability(func_name, medium_name=None, laser_field=None, *args, **kwargs):
#     if medium_name is None:
#         medium_name = input(f"Available mediums: {list(medium_parameters.keys())}. Please choose one: ")
    
#     medium_params = get_medium_parameters(medium_name)
    
#     if laser_field is None:
#         laser_field = create_pulse(
#             wavel=float(input("Enter central wavelength (in nm): ")),
#             intens=float(input("Enter peak intensity (in W/cm^2): ")),
#             cep=float(input("Enter carrier-envelope phase (in radians): ")),
#             fwhmCyc=float(input("Enter FWHM in optical cycles: "))
#         )
    
#     return getattr(kernels, func_name)(laser_field=laser_field, param_dict=medium_params, *args, **kwargs)

