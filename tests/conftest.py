"""Shared fixtures and physics constants for GASFIR tests.

All standard test pulses are constructed from first principles using hydrogen
(Ip = 0.5 a.u.) as the reference medium:

  - Wavelength: 10-photon resonance  (ω = Ip/10, λ ≈ 911 nm)
  - Intensities indexed by Keldysh parameter γ:
      γ = 0.25  →  tunnel regime   (~1.4e15 W/cm²)
      γ = 1.0   →  border regime   (~8.8e13 W/cm²)
      γ = 4.0   →  multiphoton     (~5.5e12 W/cm²)
  - Pulse duration: 6 optical cycles
"""

import numpy as np
import pytest
from physics import (
    IP_H_AU,
    N_CYCLES,
    WL_10PH_NM,
    I_BORDER_Wcm2,
    I_MULTI_Wcm2,
    I_TUNNEL_Wcm2,
)

from gasfir import (
    create_pulse,
    get_diabatic_ionization_probability,
    get_parameters,
)

# ---------------------------------------------------------------------------
# JIT warm-up — compile Numba kernels once before any test runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def warmup_numba_kernels():
    """Trigger Numba JIT compilation once before the test suite starts.

    The first call to the SFA/QS/diabatic kernel compiles all @njit functions,
    which takes ~2 minutes on a cold cache.  Running a tiny pulse here (0.1
    optical cycles) pays that cost once so every individual test is fast.
    """
    _laser = create_pulse(wavel=800, intens=1e14, cep=0, fwhmCyc=0.1)
    _params = get_parameters("H_SFA")
    _params["div_p"] = 1
    _params["div_theta"] = 1
    get_diabatic_ionization_probability(pulse=_laser, param_dict=_params)


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def standard_laser():
    """Pulse at the γ=1 border: 10-photon wavelength, 6 optical cycles."""
    return create_pulse(wavel=WL_10PH_NM, intens=I_BORDER_Wcm2, cep=0, fwhmCyc=N_CYCLES)


@pytest.fixture(scope="session")
def standard_params():
    """Minimal custom parameter dict for unit tests (not a fitted set)."""
    return {
        "E_g": IP_H_AU,
        "αPol": 0.0,
        "a1": 1.0,
        "a2": 1.0,
        "a3": 0.0,
        "a0": 1.0,
        "a5": 1.0,
        "a6": 1.0,
        "a4": 1.0,
        "div_p": 2**-4,
        "div_theta": 1,
    }


@pytest.fixture(scope="session")
def time_grid():
    """Coarse time grid spanning the standard pulse."""
    return np.linspace(-100, 100, 1000)


@pytest.fixture(scope="session")
def multi_pulse_laser():
    """Two pulses at the 10-photon wavelength in different regimes."""
    laser_tunnel = create_pulse(WL_10PH_NM, I_TUNNEL_Wcm2, 0, N_CYCLES)
    laser_multi = create_pulse(WL_10PH_NM, I_MULTI_Wcm2, np.pi / 2, N_CYCLES)
    return [laser_tunnel, laser_multi]


@pytest.fixture(scope="session")
def zero_laser():
    """Zero-intensity pulse — edge case for ionization probability = 0."""
    return create_pulse(WL_10PH_NM, 0, 0, N_CYCLES)


@pytest.fixture(scope="session")
def short_laser():
    """Sub-cycle pulse — edge case for very short duration."""
    return create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, 0.1)


@pytest.fixture(scope="session")
def long_laser():
    """Multi-cycle pulse at the γ=1 border (6 cycles)."""
    return create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
