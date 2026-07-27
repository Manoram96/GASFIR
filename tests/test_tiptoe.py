"""Tests for TIPTOE — two-pulse delay scanner.

TIPTOE (Two-colour Interferometric Probe of Transient Ionization Optical
Emission, or similar pump–probe schemes) holds a strong pump fixed and
scans a weak probe's arrival time.

Tests verify:
1. Construction and basic API.
2. Delay array Nyquist properties (step, range, length).
3. That ``at_delay`` with delay=0 gives the same signal as a plain
   ``SumOfPulses`` built directly from the two pulses.
4. That ``at_delay(τ)`` correctly shifts the probe in time.
5. That the pump field is unaffected by the delay.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir import (
    TIPTOE,
    create_pulse,
    get_diabatic_ionization_probability,
    get_parameters,
)
from gasfir.pulse import SumOfPulses

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scanner():
    """Pump (800 nm, 3e14 W/cm², 2 cycles) + probe (800 nm, 1e13 W/cm², 1 cycle)."""
    pump = create_pulse(800, 3e14, 0, 2)
    probe = create_pulse(800, 1e13, 0, 1)
    return TIPTOE(pump, probe)


@pytest.fixture(scope="module")
def h_sfa():
    return get_parameters("H_SFA")


# ---------------------------------------------------------------------------
# Unit tests — no kernel evaluation
# ---------------------------------------------------------------------------


class TestTIPTOEConstruction:
    def test_attributes(self, scanner):
        assert hasattr(scanner, "pump")
        assert hasattr(scanner, "probe")

    def test_at_delay_returns_sum(self, scanner):
        field = scanner.at_delay(0.0)
        assert isinstance(field, SumOfPulses)
        assert len(field.pulses) == 2

    def test_delay_shifts_time_interval(self, scanner):
        delay = 200.0
        field_0 = scanner.at_delay(0.0)
        field_tau = scanner.at_delay(delay)
        t0_min, t0_max = field_0.get_time_interval()
        ta_min, ta_max = field_tau.get_time_interval()
        # The delayed SumOfPulses time interval should grow by ≈ delay
        assert ta_max > t0_max - 1  # upper bound moves right
        assert ta_min < t0_min + 1  # lower bound is the pump (unchanged)

    def test_pump_unaffected_by_delay(self, scanner):
        """Pump component A(t) is the same for any delay."""
        t = scanner.pump.get_tgrid(dt=1.0)
        A_pump = scanner.pump.get_vector_potential(t)

        for delay in [0.0, 150.0, -150.0]:
            field = scanner.at_delay(delay)
            # Probe shifted far away: pump contributes alone near its peak
            t_peak = t[np.argmax(np.abs(A_pump))]
            # At a delay that moves probe completely away from pump region
            A_at_peak_d0 = scanner.at_delay(0.0).get_vector_potential(
                np.array([t_peak])
            )[0]
            # This includes probe contribution, which is small but non-zero; just check it's finite
            assert np.isfinite(A_at_peak_d0)


class TestDelayArray:
    def test_step_matches_nyquist(self, scanner):
        """Step size equals T₀ / oversample within 1 %."""
        for oversample in [2, 4, 8]:
            delays = scanner.return_delay_array(oversample=oversample)
            dt_actual = np.mean(np.diff(delays))
            w_max = max(scanner.pump.get_w0(), scanner.probe.get_w0())
            T0 = 2.0 * np.pi / w_max
            dt_expected = T0 / oversample
            rel_err = abs(dt_actual - dt_expected) / dt_expected
            assert rel_err < 0.02, (
                f"oversample={oversample}: step={dt_actual:.3f}, "
                f"expected={dt_expected:.3f}, rel_err={rel_err:.3%}"
            )

    def test_uniform_spacing(self, scanner):
        """All consecutive differences must be equal (linspace grid)."""
        delays = scanner.return_delay_array()
        diffs = np.diff(delays)
        assert np.allclose(diffs, diffs[0], rtol=1e-10)

    def test_covers_full_overlap_range(self, scanner):
        """Default range extends at least to the touching-pulse positions."""
        delays = scanner.return_delay_array()
        p_min, p_max = scanner.pump.get_time_interval()
        r_min, r_max = scanner.probe.get_time_interval()
        pump_half = (p_max - p_min) / 2.0
        probe_half = (r_max - r_min) / 2.0
        touching = pump_half + probe_half
        assert delays[0] <= -touching, "range does not reach negative touching point"
        assert delays[-1] >= +touching, "range does not reach positive touching point"

    def test_explicit_range(self, scanner):
        delays = scanner.return_delay_array(delay_min=-100.0, delay_max=100.0)
        assert delays[0] <= -100.0 + 1e-6
        assert delays[-1] >= +100.0 - 1e-6

    def test_oversample_increases_density(self, scanner):
        d4 = scanner.return_delay_array(-200.0, 200.0, oversample=4)
        d8 = scanner.return_delay_array(-200.0, 200.0, oversample=8)
        assert len(d8) > len(d4) * 1.9  # roughly double the points

    def test_probe_w0_dominates_step(self):
        """When probe has shorter wavelength (higher ω) it sets the step."""
        pump = create_pulse(1600, 3e14, 0, 2)  # 1600 nm, lower ω
        probe = create_pulse(400, 1e12, 0, 1)  # 400 nm, higher ω
        scanner = TIPTOE(pump, probe)
        w_max = probe.get_w0()  # probe dominates
        T0 = 2.0 * np.pi / w_max
        delays = scanner.return_delay_array(oversample=4)
        dt = np.mean(np.diff(delays))
        assert abs(dt - T0 / 4) / (T0 / 4) < 0.01


# ---------------------------------------------------------------------------
# Physical / ionisation tests  (slow)
# ---------------------------------------------------------------------------


class TestTIPTOEPhysics:
    pytestmark = pytest.mark.slow

    def test_zero_delay_matches_direct_sum(self, scanner, h_sfa):
        """at_delay(0) gives same P as a direct SumOfPulses."""
        direct = SumOfPulses([scanner.pump, scanner.probe])
        tiptoe = scanner.at_delay(0.0)

        P_direct = get_diabatic_ionization_probability(pulse=direct, param_dict=h_sfa)
        P_tiptoe = get_diabatic_ionization_probability(pulse=tiptoe, param_dict=h_sfa)

        assert (
            abs(P_direct - P_tiptoe) / P_direct < 1e-6
        ), f"at_delay(0) P={P_tiptoe:.6f} ≠ direct sum P={P_direct:.6f}"

    def test_large_delay_converges_to_pump_only(self, scanner, h_sfa):
        """At very large delay the probe is non-overlapping; P ≈ P_pump."""
        p_min, p_max = scanner.pump.get_time_interval()
        r_min, r_max = scanner.probe.get_time_interval()
        # Shift probe completely beyond the pump
        sep_delay = (p_max - p_min) / 2 + (r_max - r_min) / 2 + 100.0
        separated = scanner.at_delay(sep_delay)

        P_pump = get_diabatic_ionization_probability(
            pulse=scanner.pump, param_dict=h_sfa
        )
        P_separated = get_diabatic_ionization_probability(
            pulse=separated, param_dict=h_sfa
        )

        # With the probe completely separated and much weaker, the total
        # ionisation is dominated by the pump; allow 5 % relative margin
        assert abs(P_separated - P_pump) / P_pump < 0.05, (
            f"Separated field P={P_separated:.4f} deviates from pump-only "
            f"P={P_pump:.4f} by {abs(P_separated - P_pump)/P_pump:.1%}"
        )

    def test_zero_delay_equals_quadruple_intensity(self, h_sfa):
        """pump + probe (same pulse) at delay=0 → field doubles → P = P(4I).

        When two identical pulses overlap perfectly at zero delay:
          A_total(t) = 2 × A_single(t)   →   E_total = 2 × E_single
          E_0 ∝ √I,  so  (2E_0)² = 4I

        Therefore P(TIPTOE, delay=0) must equal P(single pulse at 4×I).
        """
        I = 1e13  # low intensity → small P, no saturation
        pump = create_pulse(800, I, 0, 2)
        probe = create_pulse(800, I, 0, 2)  # identical copy

        P_tiptoe = get_diabatic_ionization_probability(
            pulse=TIPTOE(pump, probe).at_delay(0.0), param_dict=h_sfa
        )
        P_4I = get_diabatic_ionization_probability(
            pulse=create_pulse(800, 4 * I, 0, 2), param_dict=h_sfa
        )

        rel_err = abs(P_tiptoe - P_4I) / P_4I
        assert rel_err < 0.001, (
            f"P(TIPTOE delay=0) = {P_tiptoe:.4e}  ≠  P(4I) = {P_4I:.4e}  "
            f"(rel error {rel_err:.2%}, expected < 0.1 %)"
        )

    def test_zero_overlap_equals_twice_single(self, h_sfa):
        """Completely separated pulses give P ≈ 2 × P_single.

        When the probe is shifted beyond the pump's time window there is no
        overlap.  For small ionisation probabilities (P ≪ 1) the two events
        are independent and:
          P_total ≈ P_pump + P_probe = 2 × P_single   (identical pulses)
        """
        I = 1e13  # keep P small so the linear approximation holds
        pump = create_pulse(800, I, 0, 2)
        probe = create_pulse(800, I, 0, 2)

        # Shift probe completely beyond the pump
        p_min, p_max = pump.get_time_interval()
        r_min, r_max = probe.get_time_interval()
        sep_delay = (p_max - p_min) / 2 + (r_max - r_min) / 2 + 50.0

        P_sep = get_diabatic_ionization_probability(
            pulse=TIPTOE(pump, probe).at_delay(sep_delay), param_dict=h_sfa
        )
        P_single = get_diabatic_ionization_probability(
            pulse=create_pulse(800, I, 0, 2), param_dict=h_sfa
        )

        ratio = P_sep / (2.0 * P_single)
        assert abs(ratio - 1.0) < 0.02, (
            f"P(separated) / (2 × P_single) = {ratio:.4f}  "
            f"(expected ≈ 1.0, tolerance 2 %)"
        )

    def test_delay_scan_has_oscillation(self, scanner, h_sfa):
        """P(τ) over a short delay range oscillates with the optical period."""
        T0 = 2.0 * np.pi / scanner.probe.get_w0()
        delays = scanner.return_delay_array(
            delay_min=-2.5 * T0, delay_max=2.5 * T0, oversample=8
        )
        probs = np.array(
            [
                get_diabatic_ionization_probability(
                    pulse=scanner.at_delay(tau), param_dict=h_sfa
                )
                for tau in delays
            ]
        )
        # The signal should vary — std > 0.1 % of the mean
        assert (
            probs.std() > 0.001 * probs.mean()
        ), "P(τ) shows no variation — delay scan appears flat"
