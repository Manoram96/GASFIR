"""GASFIR: General Approximator for Strong Field Ionization Rates.

Implementation of the GASFIR model (Agarwal, Scrinzi & Yakovlev, PRA 113,
L021101, 2026) built on JAX for exact forward-mode automatic differentiation,
batched vectorization, and parameter retrieval across atoms and solids.

The layered design keeps recomputation minimal across an optimisation loop::

    Layer 0  Pulse             pulse parameters (differentiable leaves)
    Layer 1  PulseFields       dense-grid A, E, int A, tensor integrals  <- computed ONCE
    Layer 2  ContractedFields  m_eff / alpha contracted into the dense arrays  <- O(n_dense)
    Layer 3  kernel            the (n_T x n_t) hot loop                  <- per evaluation

Only Layer 3 (and the trivial Layer 2 contraction) reruns when kernel
parameters change; Layer 1 is reused untouched.
"""

# x64 MUST be enabled before anything touches a device.  The kernel differences
# large cumulative integrals divided by small T; float32 silently destroys it.
# XLA fast-math, on by default.  Set here rather than inside a function because
# XLA reads XLA_FLAGS when the backend initialises, which happens on the first
# computation -- so this has to run before any of it.  Fast-math lets the
# compiler reorder and approximate floating-point arithmetic for speed; the
# resulting change in the probability is far below the 1e-3 accuracy the grid
# is sized for (see gasfir.resources.FAST_MATH_FLAGS).
# GASFIR_NO_FAST_MATH=1 disables it.
# Under jax 0.12, also set XLA's small-loop threshold back to the 1024 bytes of
# jax 0.11; without it every compiled loop body runs on one CPU core (see
# gasfir.resources.LOOP_THRESHOLD_OPTION).  A value of your own in XLA_FLAGS wins.
from .resources import enable_fast_math as _enable_fast_math  # noqa: E402
from .resources import keep_loops_parallel as _keep_loops_parallel  # noqa: E402

_enable_fast_math()
_keep_loops_parallel()

import jax as _jax

_jax.config.update("jax_enable_x64", True)

# Persistent compilation cache, on NODE-LOCAL storage only -- /dev/shm (RAM)
# where available, else $SLURM_TMPDIR/$TMPDIR.  Never $HOME, so a cluster job
# cannot end up hammering a shared parallel filesystem.  See
# _compilation_cache.py for why jit's own in-RAM cache is not sufficient
# (it is lost when the process exits, so every new process would recompile
# each distinct combination of function, array shapes and static arguments).
# GASFIR_NO_CACHE=1 disables it.
from ._compilation_cache import configure_compilation_cache  # noqa: E402

configure_compilation_cache()

del _jax

from .atomic_data import (  # noqa: E402
    ALPHA_POL,
    IONIZATION_POTENTIALS_EV,
    IP_EV,
    IONIZATION_POTENTIALS_eV,
    get_ionization_potential,
    get_polarizability,
    list_elements,
)
from .grids import Grid, grid_for_pulses  # noqa: E402
from .kernel import KernelParams, gasfir_M  # noqa: E402
from .normalization import (  # noqa: E402
    A0_PER_ATOM_BOUNDS,
    Cell,
    CellRequiredError,
    convert_units,
    gap_bounds,
)
from .observables import (  # noqa: E402
    ionization_probability,
    ionization_probability_batch,
    ionization_rate,
    ionization_rate_batch,
    prepare,
    prepare_batch,
    probability_from_pulse,
    rate_from_pulse,
)
from .parameter_sets import (  # noqa: E402
    PARAMETER_ALIASES,
    PARAMETER_SETS,
    ParameterSet,
    get_parameters,
    list_parameters,
)
from .pulses import (  # noqa: E402
    NPS,
    TIPTOE,
    ContractedFields,
    CosNPulse,
    DataPulse,
    FlatFrequencyPulse,
    FlatTopPulse,
    PolarizedPulse,
    PulseFields,
    PumpProbe,
    PumpProbeBatch,
    SincPulse,
    SumOfPulses,
    contract_medium,
    create_circular_pulse,
    create_elliptical_pulse,
    create_flattop_pulse,
    create_pulse,
    flatTopPulse,
    precompute_fields,
    resolve_polarization,
)
from .quadrature import cumulative_simpson, integrate_oscillating, simpson  # noqa: E402
from .resources import ExecutionPlan, SystemProfile, detect, plan_kernel  # noqa: E402
from .retrieval import (  # noqa: E402
    Parameter,
    Parameters,
    RetrievalConfig,
    RetrievalResult,
    retrieve,
    setup_parameters,
)
from .units import AtomicUnits, OptCyc_au, optical_cycles_to_au  # noqa: E402

__version__ = "2.1.0rc1"

__all__ = [
    "A0_PER_ATOM_BOUNDS",
    "ALPHA_POL",
    "AtomicUnits",
    "Cell",
    "CellRequiredError",
    "ContractedFields",
    "CosNPulse",
    "DataPulse",
    "ExecutionPlan",
    "FlatFrequencyPulse",
    "FlatTopPulse",
    "Grid",
    "IONIZATION_POTENTIALS_EV",
    "IONIZATION_POTENTIALS_eV",
    "IP_EV",
    "KernelParams",
    "NPS",
    "OptCyc_au",
    "PARAMETER_ALIASES",
    "PARAMETER_SETS",
    "Parameter",
    "ParameterSet",
    "Parameters",
    "PolarizedPulse",
    "PulseFields",
    "PumpProbe",
    "PumpProbeBatch",
    "RetrievalConfig",
    "RetrievalResult",
    "SincPulse",
    "SumOfPulses",
    "SystemProfile",
    "TIPTOE",
    "contract_medium",
    "convert_units",
    "create_circular_pulse",
    "create_elliptical_pulse",
    "create_flattop_pulse",
    "create_pulse",
    "cumulative_simpson",
    "detect",
    "flatTopPulse",
    "gap_bounds",
    "gasfir_M",
    "get_ionization_potential",
    "get_parameters",
    "get_polarizability",
    "grid_for_pulses",
    "integrate_oscillating",
    "ionization_probability",
    "ionization_probability_batch",
    "ionization_rate",
    "ionization_rate_batch",
    "list_elements",
    "list_parameters",
    "optical_cycles_to_au",
    "plan_kernel",
    "precompute_fields",
    "prepare",
    "prepare_batch",
    "probability_from_pulse",
    "rate_from_pulse",
    "resolve_polarization",
    "retrieve",
    "setup_parameters",
    "simpson",
]
