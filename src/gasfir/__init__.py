"""GASFIR: General Approximator for Strong Field Ionization Rates.

This package provides tools for calculating ionization rates and probabilities
in atoms and molecules under strong laser fields.

The package implements three different methods:
1. GASFIR (Gaussian Smoothed Field Ionization Rates)
2. Exact SFA (Strong Field Approximation)
3. QS (Quasi-Static)

Example:
    >>> from gasfir import LaserField
    >>> from gasfir.kernels import IonRate, IonProb
    >>> laser = LaserField()
    >>> laser.add_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30fs
    >>> params = {'E_g': 0.5, 'tau': 1.0, ...}
    >>> prob = IonProb(laser, params)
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
    IonRate,
    IonProb,
    QSRate,
    QSProb,
)


from ._parameter_store import (
    get_parameters,
    _save_parameters
)

from .fitting import (
    residual_P
)

__all__ = [
    "AtomicUnits",
    "LaserField",
    "PulseFitter",
    "create_pulse",
    "fwhmOC_to_fwhmAU",
    "IonRate",
    "IonProb", 
    "QSRate",
    "QSProb",
    "get_parameters",
    "residual_P"
]


# def IonProb(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the ionization probability for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the IonProb function.
#         **kwargs: Additional keyword arguments for the IonProb function.

#     Returns:
#         float: The ionization probability.
#     """
#     return _calculate_probability("IonProb", medium_name, laser_field, *args, **kwargs)

# def IonRate(medium_name=None, laser_field=None, t_grid=None, *args, **kwargs): 
#     """
#     Calculate the ionization rate for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         t_grid (array-like): Time grid for the calculation.
#         *args: Additional arguments for the IonRate function.
#         **kwargs: Additional keyword arguments for the IonRate function.

#     Returns:
#         if t_grid is None:
#             tuple: The time grid and the ionization rate.
#         else:
#             float: The ionization rate, interpolated to the provided time grid.
#     """
#     return _calculate_probability("IonRate", medium_name, laser_field, t_grid, *args, **kwargs)

# def QSProb(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the quantum trajectory ionization probability for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the QSProb function.
#         **kwargs: Additional keyword arguments for the QSProb function.

#     Returns:
#         float: The quantum trajectory ionization probability.
#     """
#     return _calculate_probability("QSProb", medium_name, laser_field, *args, **kwargs)

# def QSRate(medium_name=None, laser_field=None, *args, **kwargs): 
#     """
#     Calculate the quantum trajectory ionization rate for a given medium and laser field.
    
#     Parameters:
#         medium_name (str): Name of the medium (e.g., 'hydrogen_SFA').
#         laser_field (LaserField): An instance of the LaserField class.
#         *args: Additional arguments for the QSRate function.
#         **kwargs: Additional keyword arguments for the QSRate function.

#     Returns:
#         float: The quantum trajectory ionization rate.
#     """
#     return _calculate_probability("QSRate", medium_name, laser_field, *args, **kwargs)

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

