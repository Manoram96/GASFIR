"""GASFIR: General Approximator for Strong Field Ionization Rates.

This package provides tools for calculating ionization rates and probabilities
in atoms and molecules under strong laser fields.

The package implements three different methods:

1. GASFIR (Gaussian Smoothed Field Ionization Rates)
2. Exact SFA (Strong Field Approximation)
3. QS (Quasi-Static)

Example:
    >>> from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters
    >>> laser = create_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30 optical cycles
    >>> params = get_parameters("Hydrogen_SFA")
    >>> prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("gasfir")
except PackageNotFoundError:
    __version__ = "unknown"

from .pulse import (
    AtomicUnits,
    Pulse,
    CosNPulse,
    EllipticalCosNPulse,
    create_pulse,
    OptCyc_au,
    ret_pulse_from_pandas_table,
)

from .kernels import (
    Kernel_jit,
    get_diabatic_ionization_rate,
    get_diabatic_ionization_probability,
    get_diabatic_ionization_probability_vec,
    get_rate_quasi_static_limit,
    get_probability_quasi_static_limit,
    get_quasi_static_rate_for_field,
    precompute_pulse_batch,
    ret_gasfir_P_for_dataFrame,
)


from ._parameter_store import (
    get_parameters,
    _save_parameters
)

try:
    from .retrieval import (
        RetrievalConfig,
        RetrievalResult,
        retrieve,
        setup_parameters,
        get_cleanest_value,
        save_result,
        load_result,
        make_emcee_pool,
    )
except ImportError:
    pass  # retrieval extras not installed; gasfir.retrieval still importable directly

__all__ = [
    "AtomicUnits",
    "Pulse",
    "CosNPulse",
    "EllipticalCosNPulse",
    "create_pulse",
    "OptCyc_au",
    "ret_pulse_from_pandas_table",
    "Kernel_jit",
    "get_diabatic_ionization_rate",
    "get_diabatic_ionization_probability",
    "get_diabatic_ionization_probability_vec",
    "get_rate_quasi_static_limit",
    "get_probability_quasi_static_limit",
    "get_quasi_static_rate_for_field",
    "precompute_pulse_batch",
    "ret_gasfir_P_for_dataFrame",
    "get_parameters",
    # retrieval pipeline (requires gasfir[retrieval])
    "RetrievalConfig",
    "RetrievalResult",
    "retrieve",
    "setup_parameters",
    "get_cleanest_value",
    "save_result",
    "load_result",
    "make_emcee_pool",
]

