"""Shared fixtures.

Pulse configurations are physics-indexed (Keldysh parameter, photon-resonance
wavelength) rather than arbitrary -- carried over from the legacy suite, which
got this right.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gasfir_jax.grids import Grid
from gasfir_jax.kernel import KernelParams
from gasfir_jax.observables import prepare
from gasfir_jax.pulses import create_pulse

GOLDEN = Path(__file__).parent / "golden"


# ---------------------------------------------------------------------------
# Golden reference data (see tests/golden/generate.py)
# ---------------------------------------------------------------------------

# label -> (wavelength_nm, intensity_Wcm2, cep, fwhm_cycles)
GOLDEN_PULSES = {
    "w800_i1e14_cep0_fw1": (800, 1e14, 0.0, 1.0),
    "w800_i1e14_cep0_fw2": (800, 1e14, 0.0, 2.0),
    "w800_i5e13_cepPi4_fw1": (800, 5e13, np.pi / 4, 1.0),
    "w400_i1e14_cep0_fw2": (400, 1e14, 0.0, 2.0),
    "w2000_i1e14_cep0_fw1": (2000, 1e14, 0.0, 1.0),
}

# name -> (kernel params, m_eff, alpha_pol)
GOLDEN_PARAMS = {
    "H_SFA": (
        dict(a0=3.376633520215513, a1=3.5, a2=2.035789354025642, E_g=0.5,
             a3=0.27574597131861167, a4=0.0),
        1.0, 0.0,
    ),
    "H_diabatic": (
        dict(a0=6.5145636716865285, a1=3.5, a2=3.412961064100051, E_g=0.5,
             a3=3.1901975961759295, a4=-0.5),
        1.0, 0.0,
    ),
    "custom_a4pos": (
        dict(a0=1.0, a1=1.0, a2=1.0, E_g=0.5, a3=0.0, a4=1.0, a5=1.0, a6=1.0),
        1.0, 0.0,
    ),
    # the only case exercising m_eff != 1
    "SiO2_like": (
        dict(a0=0.0194, a1=1.5, a2=0.8, E_g=0.347, a3=-5.68, a4=0.0,
             m_eff=0.235),
        0.235, 0.0,
    ),
    # the only case exercising alpha_pol != 0
    "with_alphaPol": (
        dict(a0=3.376633520215513, a1=3.5, a2=2.035789354025642, E_g=0.5,
             a3=0.27574597131861167, a4=0.0, alpha_pol=0.7),
        1.0, 0.7,
    ),
}

# Combinations where the T-integral is catastrophically ill-conditioned: a3 < 0
# makes the real part of the phase *grow*, so |f0 exp(phase)| peaks ~14 orders
# of magnitude above the final rate.  Double precision retains ~2 digits there,
# and legacy returns an unphysical negative probability.  Both implementations
# compute noise, so comparing them is meaningless.  Legacy's `T_thresh`
# analytic-continuation guard was meant for exactly this and is commented out
# (legacy kernels.py:313).
ILL_CONDITIONED = {("w2000_i1e14_cep0_fw1", "SiO2_like")}

# Parameter sets where this port deliberately differs from legacy, so the golden
# data no longer applies.  `with_alphaPol`: legacy `kernels.py:339` divides the
# Stark term by 2T, giving it the wrong scaling in T; this port follows legacy's
# own quasi-static function and `kernels_circ.py`, which agree with each other
# and with the scaling argument.  See DIVERGENCES.md section 5.  Replacement
# coverage lives in tests/test_stark_consistency.py.
DIVERGENT_PARAMS = {"with_alphaPol"}


def golden(name: str):
    path = GOLDEN / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"golden file {path} missing; run tests/golden/generate.py")
    return np.load(path)


def kernel_params(pdict) -> KernelParams:
    return KernelParams(
        **{k: v for k, v in pdict.items() if k in KernelParams._fields}
    )


def build_case(label: str, n_pol: int = 1):
    """Return ``(pulse, grid)`` for a golden pulse label."""
    wl, inten, cep, fw = GOLDEN_PULSES[label]
    pulse = create_pulse(wl, inten, cep, fw, n_pol=n_pol)
    t_min, t_max = pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25, n_pol=n_pol)
    return pulse, grid


@pytest.fixture(scope="session")
def golden_fields():
    return golden("fields")


@pytest.fixture(scope="session")
def golden_kernels():
    return golden("kernel_matrices")


@pytest.fixture(scope="session")
def golden_rates():
    return golden("rates")


@pytest.fixture(scope="session")
def golden_probabilities():
    return golden("probabilities")


@pytest.fixture(scope="session")
def small_case():
    """A cheap 800 nm, 1-cycle pulse: ~0.35M kernel elements."""
    pulse, grid = build_case("w800_i1e14_cep0_fw1")
    fields = prepare(pulse, grid)
    params = kernel_params(GOLDEN_PARAMS["H_SFA"][0])
    return pulse, grid, fields, params
