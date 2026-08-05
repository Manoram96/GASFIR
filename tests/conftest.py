"""Shared fixtures.

Pulse configurations are physics-indexed (Keldysh parameter, photon-resonance
wavelength) rather than arbitrary -- carried over from the legacy suite, which
got this right.  Parameter sets are the published ones from legacy's
``_parameter_store``, so a test failure can be read against a value someone has
actually used.

The golden-reference fixtures that used to live here were removed with
``test_equivalence.py``: the port has been verified against legacy (see
DIVERGENCES.md) and the frozen ``.npz`` files no longer earn their 229 MB.  What
replaced them is property-based: closed-form checks in
``test_stark_consistency.py`` and ``test_quadrature.py`` that do not need a
reference implementation to be right.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir_jax.grids import Grid
from gasfir_jax.kernel import KernelParams
from gasfir_jax.observables import prepare
from gasfir_jax.pulses import create_pulse

# label -> (wavelength_nm, intensity_Wcm2, cep, fwhm_cycles)
#
# Spread deliberately: 400/800/2000 nm brackets the Keldysh parameter from
# multiphoton to tunnelling at 1e14, the 5e13 case halves the field, and the
# CEP != 0 case is the only one where a 1-cycle pulse is not symmetric.
PULSE_CASES = {
    "w800_i1e14_cep0_fw1": (800, 1e14, 0.0, 1.0),
    "w800_i1e14_cep0_fw2": (800, 1e14, 0.0, 2.0),
    "w800_i5e13_cepPi4_fw1": (800, 5e13, np.pi / 4, 1.0),
    "w400_i1e14_cep0_fw2": (400, 1e14, 0.0, 2.0),
    "w2000_i1e14_cep0_fw1": (2000, 1e14, 0.0, 1.0),
}

# name -> (kernel params, m_eff, alpha_pol).  Published values from legacy's
# _parameter_store, plus two synthetic sets that are the only coverage of
# m_eff != 1 and alpha_pol != 0.
PARAM_SETS = {
    "H_SFA": (
        dict(
            a0=3.376633520215513,
            a1=3.5,
            a2=2.035789354025642,
            E_g=0.5,
            a3=0.27574597131861167,
            a4=0.0,
        ),
        1.0,
        0.0,
    ),
    # The set fitted to TDSE data: H_TDSE and H_diabatic are the same medium.
    "H_diabatic": (
        dict(
            a0=6.5145636716865285,
            a1=3.5,
            a2=3.412961064100051,
            E_g=0.5,
            a3=3.1901975961759295,
            a4=-0.5,
        ),
        1.0,
        0.0,
    ),
    "custom_a4pos": (
        dict(a0=1.0, a1=1.0, a2=1.0, E_g=0.5, a3=0.0, a4=1.0, a5=1.0, a6=1.0),
        1.0,
        0.0,
    ),
    # the only case exercising m_eff != 1
    "SiO2_like": (
        dict(a0=0.0194, a1=1.5, a2=0.8, E_g=0.347, a3=-5.68, a4=0.0, m_eff=0.235),
        0.235,
        0.0,
    ),
    # the only case exercising alpha_pol != 0
    "with_alphaPol": (
        dict(
            a0=3.376633520215513,
            a1=3.5,
            a2=2.035789354025642,
            E_g=0.5,
            a3=0.27574597131861167,
            a4=0.0,
            alpha_pol=0.7,
        ),
        1.0,
        0.7,
    ),
}

# Combinations where the T-integral is catastrophically ill-conditioned: a3 < 0
# makes the real part of the phase *grow*, so |f0 exp(phase)| peaks ~14 orders
# of magnitude above the final rate.  Double precision retains ~2 digits there.
# Any test asserting an absolute accuracy has to skip these.
ILL_CONDITIONED = {("w2000_i1e14_cep0_fw1", "SiO2_like")}


def kernel_params(pdict) -> KernelParams:
    return KernelParams(**{k: v for k, v in pdict.items() if k in KernelParams._fields})


def build_case(label: str, n_pol: int = 1):
    """Return ``(pulse, grid)`` for a pulse label in :data:`PULSE_CASES`."""
    wl, inten, cep, fw = PULSE_CASES[label]
    pulse = create_pulse(wl, inten, cep, fw, n_pol=n_pol)
    t_min, t_max = pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25, n_pol=n_pol)
    return pulse, grid


@pytest.fixture(scope="session")
def small_case():
    """A cheap 800 nm, 1-cycle pulse: ~0.35M kernel elements."""
    pulse, grid = build_case("w800_i1e14_cep0_fw1")
    fields = prepare(pulse, grid)
    params = kernel_params(PARAM_SETS["H_SFA"][0])
    return pulse, grid, fields, params
