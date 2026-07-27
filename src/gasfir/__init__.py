"""GASFIR: General Approximator for Strong-Field Ionization Rates.

Python implementation of the ionization-rate retrieval framework introduced in:

    Agarwal, Scrinzi & Yakovlev,
    "General approximator for strong-field ionization rates",
    Physical Review A 113, L021101 (2026).
    https://doi.org/10.1103/vxgm-kdtt

GASFIR retrieves sub-optical-cycle ionization dynamics from ionization
probabilities of few-cycle laser pulses.  The five-parameter kernel

    K(t, T) = E₊ E₋ exp{iT[2Iₚ + σ²_A(t,T)]} f(t, T)

provides a versatile framework within and beyond the strong-field approximation.

Three calculation methods are provided:

1. GASFIR — semi-analytic kernel (Eqs. 2, 3, 7 of the paper)
2. Exact SFA — full numerical saddle-point integration
3. QS — quasistatic (tunneling) limit; connects to ADK/PPT theory

Core install (``pip install gasfir``)
--------------------------------------
Ionization rates, probabilities, pulse creation, unit conversions, and
parameter retrieval — all without lmfit or any sampling library.

Fitting & retrieval (``pip install gasfir[retrieval]``)
---------------------------------------------------------
Parameter fitting, uncertainty quantification (emcee), and the full
DE / CMA-ES → least-squares → MCMC pipeline::

    from gasfir.retrieval import RetrievalConfig, retrieve
    from gasfir.fitting import ret_residual_function

Example:
    >>> from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters
    >>> laser = create_pulse(800, 1e14, 0, 6)
    >>> params = get_parameters("Hydrogen_SFA")
    >>> prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
"""

from importlib.metadata import PackageNotFoundError, version

# Resolve the installed package version (falls back to "unknown" for an
# editable/source checkout that was never installed).
try:
    __version__ = version("gasfir")
except PackageNotFoundError:
    __version__ = "unknown"

# ---------------------------------------------------------------------------
# Core public API  (no optional dependencies required)
# ---------------------------------------------------------------------------

from ._atomic_data import get_ionization_potential
from ._parameter_store import (
    _save_parameters,
    get_parameters,
)
from .kernels import (
    Kernel_jit,
    get_diabatic_ionization_probability,
    get_diabatic_ionization_probability_vec,
    get_diabatic_ionization_rate,
    get_probability_quasi_static_limit,
    get_quasi_static_rate_for_field,
    get_rate_quasi_static_limit,
    precompute_pulse_batch,
    ret_gasfir_P_for_dataFrame,
)
from .pulse import TIPTOE  # pump-probe delay scanner
from .pulse import (
    AtomicUnits,
    CosNPulse,
    DataPulse,
    EllipticalCosNPulse,
    OptCyc_au,
    Pulse,
    create_pulse,
    ret_pulse_from_pandas_table,
)

# ---------------------------------------------------------------------------
# gasfir.fitting and gasfir.retrieval are intentionally NOT imported here.
# Install gasfir[retrieval] and then:
#
#   from gasfir.fitting   import ret_residual_function, residual_P, ...
#   from gasfir.retrieval import RetrievalConfig, retrieve, ...
# ---------------------------------------------------------------------------

__all__ = [
    # pulse
    "AtomicUnits",
    "Pulse",
    "CosNPulse",
    "DataPulse",
    "TIPTOE",
    "EllipticalCosNPulse",
    "create_pulse",
    "OptCyc_au",
    "ret_pulse_from_pandas_table",
    # kernels
    "Kernel_jit",
    "get_diabatic_ionization_rate",
    "get_diabatic_ionization_probability",
    "get_diabatic_ionization_probability_vec",
    "get_rate_quasi_static_limit",
    "get_probability_quasi_static_limit",
    "get_quasi_static_rate_for_field",
    "precompute_pulse_batch",
    "ret_gasfir_P_for_dataFrame",
    # parameters
    "get_parameters",
    "get_ionization_potential",
]
