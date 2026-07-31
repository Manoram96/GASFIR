"""GASFIR-JAX: differentiable strong-field ionization rates.

A JAX rewrite of GASFIR (Agarwal, Scrinzi & Yakovlev, PRA 113, L021101, 2026)
built for autodiff: exact Jacobians for fitting, gradient-based MCMC, and
gradients with respect to the *laser pulse* as well as the kernel parameters.

The layered design keeps recomputation minimal across an optimisation loop::

    Layer 0  PulseSpec      pulse parameters (differentiable leaves)
    Layer 1  PulseFields    dense-grid A, E, |A|, tensor integrals   <- computed ONCE
    Layer 2  MediumTensors  m_eff / alpha contracted into the dense arrays  <- O(n_dense)
    Layer 3  kernel         the (n_T x n_t) hot loop                 <- per evaluation

Only Layer 3 (and the trivial Layer 2 contraction) reruns when kernel
parameters change; Layer 1 is reused untouched.
"""

# x64 MUST be enabled before anything touches a device.  The kernel differences
# large cumulative integrals divided by small T; float32 silently destroys it.
# XLA fast-math, on by default.  Set here rather than inside a function because
# XLA reads XLA_FLAGS when the backend initialises, which happens on the first
# computation -- so this has to run before any of it.  Measured 1.51x on the
# kernel for a worst-case 1.37e-6 relative error in the probability, 700x below
# the accuracy the grid is sized for; PERFORMANCE.md has the sweep.
# GASFIR_JAX_NO_FAST_MATH=1 disables it.
from .resources import enable_fast_math as _enable_fast_math  # noqa: E402

_enable_fast_math()

import jax as _jax

_jax.config.update("jax_enable_x64", True)

# Persistent compilation cache, on NODE-LOCAL storage only -- /dev/shm (RAM)
# where available, else $SLURM_TMPDIR/$TMPDIR.  Never $HOME, so a cluster job
# cannot end up hammering a shared parallel filesystem.  See
# _compilation_cache.py for why jit's own in-RAM cache is not sufficient
# (it cannot survive process exit, and this suite hits ~1005 distinct
# compilation signatures).  GASFIR_JAX_NO_CACHE=1 disables it.
from ._compilation_cache import configure_compilation_cache  # noqa: E402

configure_compilation_cache()

del _jax

from .grids import Grid  # noqa: E402
from .kernel import KernelParams, gasfir_M  # noqa: E402
from .observables import (  # noqa: E402
    ionization_probability,
    ionization_probability_batch,
    ionization_rate,
)
from .pulses import (  # noqa: E402
    CosNPulse,
    PulseFields,
    SumOfPulses,
    create_pulse,
    precompute_fields,
)
from .quadrature import cumulative_simpson, integrate_oscillating, simpson  # noqa: E402
from .resources import ExecutionPlan, SystemProfile, detect, plan_kernel  # noqa: E402
from .retrieval import (  # noqa: E402
    Parameter,
    Parameters,
    RetrievalConfig,
    RetrievalResult,
    retrieve,
)
from .units import AtomicUnits  # noqa: E402

__version__ = "0.0.1.dev0"

__all__ = [
    "ExecutionPlan",
    "Parameter",
    "Parameters",
    "RetrievalConfig",
    "RetrievalResult",
    "SystemProfile",
    "plan_kernel",
    "retrieve",
    "AtomicUnits",
    "CosNPulse",
    "Grid",
    "KernelParams",
    "PulseFields",
    "SumOfPulses",
    "create_pulse",
    "cumulative_simpson",
    "gasfir_M",
    "integrate_oscillating",
    "ionization_probability",
    "ionization_probability_batch",
    "ionization_rate",
    "precompute_fields",
    "simpson",
]
