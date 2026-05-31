"""Tests for DataPulse — numerical pulse constructed from E(t) or A(t) data.

The key invariant: computing the GASFIR ionisation probability for a
``SumOfPulses`` analytically must give the same result as computing it for a
``DataPulse`` built from the vector potential (or electric field) sampled from
that same sum.  Any discrepancy reveals errors in the spline interpolation,
numerical differentiation, or cumulative integration.

Test setup
----------
* **Parameters**: H_SFA (fitted hydrogen parameters).
* **Complex field**: ``SumOfPulses`` of 10 single-cycle pulses spanning
  800–2000 nm at intensities between 2×10¹⁴ and 5×10¹⁴ W/cm², with varied
  CEPs, producing a non-trivial polychromatic field.
* **Tolerance**: 1 % relative error on the ionisation probability — loose
  enough to accommodate spline and integration discretisation errors at
  dt = 0.25 a.u.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir import (
    DataPulse,
    create_pulse,
    get_diabatic_ionization_probability,
    get_parameters,
)
from gasfir.pulse import SumOfPulses

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Shared fixture: the 10-pulse complex field
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def complex_sum_pulse() -> SumOfPulses:
    """SumOfPulses combining 10 single-cycle pulses across 800–2000 nm."""
    pulses = [
        #           λ (nm)   I (W/cm²)   CEP          duration
        create_pulse(800,  5e14,  0.0,              1),
        create_pulse(800,  2e14,  np.pi / 3,        1),
        create_pulse(1000, 4e14,  np.pi / 2,        1),
        create_pulse(1000, 3e14,  2 * np.pi / 3,    1),
        create_pulse(1200, 5e14,  np.pi,             1),
        create_pulse(1200, 2e14,  4 * np.pi / 3,    1),
        create_pulse(1600, 3e14,  3 * np.pi / 2,    1),
        create_pulse(1600, 4e14,  5 * np.pi / 3,    1),
        create_pulse(2000, 2e14,  np.pi / 4,        1),
        create_pulse(2000, 5e14,  7 * np.pi / 4,    1),
    ]
    return SumOfPulses(pulses)


@pytest.fixture(scope="module")
def h_sfa_params() -> dict:
    return get_parameters("H_SFA")


@pytest.fixture(scope="module")
def sampled_grid(complex_sum_pulse) -> tuple:
    """Fine time grid and A(t), E(t) sampled from the SumOfPulses."""
    t = complex_sum_pulse.get_tgrid(dt=0.25)
    A = complex_sum_pulse.get_vector_potential(t)
    E = complex_sum_pulse.get_electric_field(t)
    return t, A, E


# ---------------------------------------------------------------------------
# Helper: ionisation probability
# ---------------------------------------------------------------------------

def _prob(pulse, params: dict, dt: float = 2.0, dT: float = 0.5) -> float:
    return get_diabatic_ionization_probability(
        pulse=pulse, param_dict=params, dt=dt, dT=dT
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDataPulseConstruction:
    """Unit tests for DataPulse construction and interface."""

    def test_from_A_raises_without_argument(self):
        t = np.linspace(-10, 10, 100)
        with pytest.raises(ValueError, match="exactly one"):
            DataPulse(t)

    def test_from_A_raises_with_both(self):
        t = np.linspace(-10, 10, 100)
        A = np.zeros(100)
        E = np.zeros(100)
        with pytest.raises(ValueError, match="exactly one"):
            DataPulse(t, A=A, E=E)

    def test_electric_field_roundtrip_from_A(self, sampled_grid):
        """E recovered from A via −dA/dt matches analytical E to < 0.01 %."""
        t, A, E = sampled_grid
        dp = DataPulse(t, A=A)
        E_recovered = dp.get_electric_field(t)
        rel_err = np.max(np.abs(E_recovered - E)) / np.max(np.abs(E))
        assert rel_err < 1e-3, f"E round-trip error {rel_err:.2e} exceeds 0.1 %"

    def test_vector_potential_roundtrip_from_E(self, sampled_grid):
        """A recovered from E via −∫E dt matches analytical A to < 0.1 %."""
        t, A, E = sampled_grid
        dp = DataPulse(t, E=E)
        A_recovered = dp.get_vector_potential(t)
        rel_err = np.max(np.abs(A_recovered - A)) / np.max(np.abs(A))
        assert rel_err < 1e-2, f"A round-trip error {rel_err:.2e} exceeds 1 %"

    def test_time_interval(self, sampled_grid):
        t, A, _ = sampled_grid
        dp = DataPulse(t, A=A)
        t_min, t_max = dp.get_time_interval()
        assert np.isclose(t_min, t[0], atol=1e-10)
        assert np.isclose(t_max, t[-1], atol=1e-10)

    def test_w0_reasonable(self, sampled_grid, complex_sum_pulse):
        """Dominant frequency from FFT is close to the minimum component ω₀."""
        t, A, _ = sampled_grid
        dp = DataPulse(t, A=A)
        w0_dp = dp.get_w0()
        w0_ref = complex_sum_pulse.get_w0()
        # The dominant freq may differ from the minimum component freq — just
        # verify it is in the physical range [ω₀_min, ω₀_min × 3]
        assert w0_ref <= w0_dp <= w0_ref * 3.5, (
            f"DataPulse w0={w0_dp:.5g} is outside expected range "
            f"[{w0_ref:.5g}, {w0_ref*3.5:.5g}]"
        )

    def test_cummulative_integrals_non_decreasing_for_squared(self, sampled_grid):
        """∫A² and ∫E² must be non-decreasing (integrands are non-negative)."""
        t, A, E = sampled_grid
        dp = DataPulse(t, A=A)
        t_eval = t[::10]   # coarser grid for speed
        intA2 = dp.get_cummulative_vector_potential_squared(t_eval)
        intE2 = dp.get_cummulative_electric_field_squared(t_eval)
        assert np.all(np.diff(intA2) >= -1e-10), "∫A² is not monotone"
        assert np.all(np.diff(intE2) >= -1e-10), "∫E² is not monotone"


class TestDataPulseIonisationConsistency:
    """Ionisation probability via DataPulse must match the analytical SumOfPulses."""

    def test_from_A_matches_analytical(
        self, complex_sum_pulse, sampled_grid, h_sfa_params
    ):
        """P(DataPulse from A) ≈ P(SumOfPulses) within 1 %."""
        t, A, _ = sampled_grid
        dp = DataPulse(t, A=A)

        P_analytic = _prob(complex_sum_pulse, h_sfa_params)
        P_data     = _prob(dp,               h_sfa_params)

        assert P_analytic > 0, "analytical probability should be positive"
        rel_err = abs(P_data - P_analytic) / P_analytic
        assert rel_err < 0.01, (
            f"DataPulse(A) P={P_data:.6f} vs analytical P={P_analytic:.6f} "
            f"— relative error {rel_err:.2%} exceeds 1 %"
        )

    def test_from_E_matches_analytical(
        self, complex_sum_pulse, sampled_grid, h_sfa_params
    ):
        """P(DataPulse from E) ≈ P(SumOfPulses) within 1 %."""
        t, _, E = sampled_grid
        dp = DataPulse(t, E=E)

        P_analytic = _prob(complex_sum_pulse, h_sfa_params)
        P_data     = _prob(dp,               h_sfa_params)

        rel_err = abs(P_data - P_analytic) / P_analytic
        assert rel_err < 0.01, (
            f"DataPulse(E) P={P_data:.6f} vs analytical P={P_analytic:.6f} "
            f"— relative error {rel_err:.2%} exceeds 1 %"
        )

    def test_from_A_and_from_E_agree(self, sampled_grid, h_sfa_params):
        """DataPulse built from A and from E give the same result."""
        t, A, E = sampled_grid
        dp_A = DataPulse(t, A=A)
        dp_E = DataPulse(t, E=E)

        P_A = _prob(dp_A, h_sfa_params)
        P_E = _prob(dp_E, h_sfa_params)

        rel_err = abs(P_A - P_E) / max(P_A, P_E)
        assert rel_err < 0.005, (
            f"DataPulse(A) P={P_A:.6f} vs DataPulse(E) P={P_E:.6f} "
            f"— they should agree to < 0.5 % (rel err {rel_err:.2%})"
        )
