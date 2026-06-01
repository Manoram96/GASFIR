"""Integration tests for GASFIR package.

These tests verify that different components work together correctly
and that the complete workflow functions as expected.

All standard pulses use hydrogen (Ip = 0.5 a.u.) as the reference:
  - 10-photon wavelength  (ω = Ip/10 → λ ≈ 911 nm)
  - Intensities indexed by Keldysh parameter (γ = 0.25, 1.0, 4.0)
  - 6 optical cycles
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
    CosNPulse,
    Pulse,
    create_pulse,
    get_diabatic_ionization_probability,
    get_diabatic_ionization_rate,
    get_parameters,
    get_probability_quasi_static_limit,
    get_rate_quasi_static_limit,
)


class TestCompleteWorkflow:
    """Test complete workflow from pulse creation to ionization calculation."""

    def test_basic_workflow(self):
        """Test the complete basic workflow at the γ=1 border."""
        # 1. Create laser pulse: 10-photon wavelength, γ=1, 6 cycles
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        assert isinstance(laser, Pulse)

        # 2. Get parameters
        params = get_parameters("Hydrogen_SFA")
        assert isinstance(params, dict)

        # 3. Calculate ionization probability
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)
        assert 0 <= prob <= 1

        # 4. Calculate ionization rate
        t_grid = laser.get_tgrid(dt=1)
        rates = get_diabatic_ionization_rate(
            t_grid=t_grid, pulse=laser, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        assert np.all(rates >= -1e-6)

        # 5. Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)
        assert isinstance(qs_prob, float)
        assert 0 <= qs_prob <= 1

        # 6. Calculate quasi-static rate
        qs_rates = get_rate_quasi_static_limit(
            t_grid=t_grid, pulse=laser, param_dict=params
        )
        assert isinstance(qs_rates, np.ndarray)
        assert len(qs_rates) == len(t_grid)
        assert np.all(qs_rates >= -1e-6)

    def test_multi_pulse_workflow(self):
        """Test workflow with two pulses in different Keldysh regimes."""
        # 1. Create two pulses: tunnel (γ=0.25) and multiphoton (γ=4)
        laser1 = create_pulse(WL_10PH_NM, I_TUNNEL_Wcm2, 0, N_CYCLES)
        laser2 = create_pulse(WL_10PH_NM, I_MULTI_Wcm2, np.pi / 2, N_CYCLES)

        # 2. Get parameters
        params = get_parameters("Hydrogen_SFA")

        # 3. Calculate ionization probability for each pulse
        prob1 = get_diabatic_ionization_probability(pulse=laser1, param_dict=params)
        prob2 = get_diabatic_ionization_probability(pulse=laser2, param_dict=params)

        assert isinstance(prob1, float)
        assert isinstance(prob2, float)
        assert 0 <= prob1 <= 1
        assert 0 <= prob2 <= 1

        # 4. Calculate ionization rate for each pulse
        t_grid1 = laser1.get_tgrid(dt=1)
        t_grid2 = laser2.get_tgrid(dt=1)

        rates1 = get_diabatic_ionization_rate(
            t_grid=t_grid1, pulse=laser1, param_dict=params
        )
        rates2 = get_diabatic_ionization_rate(
            t_grid=t_grid2, pulse=laser2, param_dict=params
        )

        assert isinstance(rates1, np.ndarray)
        assert isinstance(rates2, np.ndarray)
        assert len(rates1) == len(t_grid1)
        assert len(rates2) == len(t_grid2)

    @pytest.mark.parametrize(
        "medium_name",
        [
            "N2_Hacc5_QS",
            "H2_Hacc5_QS",
            "Cs_QS",
            "Fr_QS",
            "Rb_QS",
            "H_SFA",
            "H_diabatic",
            "H_QS",
            "Ne_Hacc4_QS",
            "Hydrogen_SFA",
            "Hydrogen_diabatic",
            "Hydrogen_QS",
            "Hydrogen",
        ],
    )
    def test_different_parameter_sets(self, medium_name):
        """Test workflow with different parameter sets."""
        # Use a moderate intensity so parameter sets with low IP (e.g. alkali metals)
        # don't overflow the kernel.
        laser = create_pulse(800, 1e13, 0, 1)

        params = get_parameters(medium_name)
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)
        assert np.isfinite(prob)

    def test_parameter_modification_workflow(self):
        """Test workflow with modified parameters."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA").copy()

        # Modify parameters
        params["E_g"] = 0.8  # Different ionization potential
        params["a1"] = 1.5  # Different time constant

        # Calculate with modified parameters
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)
        assert 0 <= prob <= 1

    def test_quasi_static_workflow(self):
        """Test quasi-static calculation workflow at the γ=1 border."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA")

        # 2. Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)
        assert isinstance(qs_prob, float)
        assert 0 <= qs_prob <= 1

        # 3. Calculate quasi-static rate
        t_grid = laser.get_tgrid(dt=1)
        qs_rates = get_rate_quasi_static_limit(
            t_grid=t_grid, pulse=laser, param_dict=params
        )
        assert isinstance(qs_rates, np.ndarray)
        assert len(qs_rates) == len(t_grid)
        assert np.all(qs_rates >= 0)

    def test_parameter_consistency(self):
        """Test that different parameter sets give consistent results."""
        laser_field = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)

        # Test with different parameter sets that actually exist
        parameter_sets = ["H_SFA", "H_diabatic", "H_QS"]

        results = []
        for param_name in parameter_sets:
            params = get_parameters(param_name).copy()
            prob = get_diabatic_ionization_probability(
                pulse=laser_field, param_dict=params
            )
            results.append(prob)

        # All results should be valid probabilities
        for result in results:
            assert isinstance(result, float)
            assert 0 <= result <= 1
            assert not np.isnan(result)
            assert not np.isinf(result)


class TestConsistencyChecks:
    """Test consistency between different calculation methods."""

    def test_probability_rate_consistency(self):
        """Test that probability and rate calculations are consistent."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA")

        # Calculate probability
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)

        # Calculate rate and integrate
        t_grid = laser.get_tgrid(dt=0.1)
        rates = get_diabatic_ionization_rate(
            t_grid=t_grid, pulse=laser, param_dict=params
        )

        # Integrate rate to get probability
        integrated_prob = np.trapezoid(rates, t_grid)

        # The integrated rate should be close to the direct probability calculation
        # Allow for some numerical differences
        assert abs(prob - integrated_prob) < 0.1

    def test_kernel_consistency(self):
        """Test consistency between different kernel types."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA")

        # Calculate with GASFIR kernel
        prob_gasfir = get_diabatic_ionization_probability(
            pulse=laser, param_dict=params, kernel_type="GASFIR"
        )

        # Calculate with exact SFA kernel
        params["div_p"] = 1
        params["div_theta"] = 1
        prob_exact = get_diabatic_ionization_probability(
            pulse=laser, param_dict=params, kernel_type="exact_SFA"
        )

        # Both should be valid probabilities
        assert 0 <= prob_gasfir <= 1
        assert 0 <= prob_exact <= 1

        # They should be different (different methods)
        assert prob_gasfir != prob_exact

    def test_quasi_static_consistency(self):
        """Test consistency of quasi-static calculations."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA")

        # Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)

        # Calculate quasi-static rate and integrate
        t_grid = laser.get_tgrid(dt=0.1)
        qs_rates = get_rate_quasi_static_limit(
            t_grid=t_grid, pulse=laser, param_dict=params
        )

        # Integrate rate
        integrated_qs_prob = np.trapezoid(qs_rates, t_grid)

        # Should be consistent
        assert abs(qs_prob - integrated_qs_prob) < 0.1


class TestPerformanceIntegration:
    """Test performance of complete workflows."""

    def test_large_scale_calculation(self):
        """Test performance with large-scale calculations."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        params = get_parameters("Hydrogen_SFA")

        # Large time grid
        t_grid = np.linspace(-1000, 1000, 5000)

        # Should complete without errors
        rates = get_diabatic_ionization_rate(
            t_grid=t_grid, pulse=laser, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)

        # Calculate probability
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)

    def test_multiple_parameter_sets_performance(self):
        """Test performance with multiple parameter sets."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)

        # Test multiple parameter sets
        for i in range(10):
            params = get_parameters("Hydrogen_SFA").copy()
            # Modify parameters slightly
            params["E_g"] = 0.5 + i * 0.1
            params["a1"] = 1.0 + i * 0.05

            prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
            assert isinstance(prob, float)
            assert 0 <= prob <= 1


class TestErrorHandlingIntegration:
    """Test error handling in complete workflows."""

    def test_invalid_parameter_workflow(self):
        """Test error handling with invalid parameters in workflow."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)

        # Invalid parameter set
        with pytest.raises(ValueError):
            params = get_parameters("invalid_set")
            get_diabatic_ionization_probability(pulse=laser, param_dict=params)

    def test_invalid_laser_workflow(self):
        """Test error handling with invalid laser in workflow."""
        params = get_parameters("Hydrogen_SFA")

        # Invalid laser field
        with pytest.raises(AttributeError):
            get_diabatic_ionization_probability(pulse=None, param_dict=params)

    def test_missing_parameters_workflow(self):
        """Test error handling with missing parameters in workflow."""
        laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        incomplete_params = {"E_g": 0.5}  # Missing other required parameters

        with pytest.raises((SystemError, TypeError, KeyError)):
            get_diabatic_ionization_probability(
                pulse=laser, param_dict=incomplete_params
            )


class TestRealWorldScenarios:
    """Test realistic usage scenarios."""

    def test_typical_laser_parameters(self):
        """Test with physically motivated parameters covering both regimes."""
        params = get_parameters("Hydrogen_SFA")

        # Tunnel regime (γ=0.25): deep above-barrier ionization
        laser_tunnel = create_pulse(WL_10PH_NM, I_TUNNEL_Wcm2, 0, N_CYCLES)
        prob_tunnel = get_diabatic_ionization_probability(
            pulse=laser_tunnel, param_dict=params
        )
        assert isinstance(prob_tunnel, float)
        assert 0 <= prob_tunnel <= 1

        # Multiphoton regime (γ=4): weak-field perturbative
        laser_multi = create_pulse(WL_10PH_NM, I_MULTI_Wcm2, np.pi / 4, N_CYCLES)
        prob_multi = get_diabatic_ionization_probability(
            pulse=laser_multi, param_dict=params
        )
        assert isinstance(prob_multi, float)
        assert 0 <= prob_multi <= 1

    def test_multi_wavelength_comparison(self):
        """Test comparison across different wavelengths."""
        params = get_parameters("Hydrogen_SFA")
        wavelengths = [400, 800, 1600, 3200]  # UV to mid-IR

        results = []
        for wl in wavelengths:
            laser = create_pulse(wl, 1e14, 0, 3)
            prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
            results.append(prob)
            assert isinstance(prob, float)
            assert 0 <= prob <= 1

        # All results should be different (different wavelengths)
        assert len(set(results)) == len(results)

    def test_intensity_dependence(self):
        """Test that ionization probability increases with intensity (γ=4→1→0.25)."""
        params = get_parameters("Hydrogen_SFA")
        # Ordered from weakest (multiphoton) to strongest (deep tunnel)
        intensities = [I_MULTI_Wcm2, I_BORDER_Wcm2, I_TUNNEL_Wcm2]
        labels = ["γ=4 multiphoton", "γ=1 border", "γ=0.25 tunnel"]

        results = []
        for I, label in zip(intensities, labels):
            laser = create_pulse(WL_10PH_NM, I, 0, N_CYCLES)
            prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
            results.append(prob)
            assert isinstance(prob, float), f"Expected float at {label}"
            assert 0 <= prob <= 1, f"Probability out of range at {label}"

        # Probability must increase monotonically with intensity
        assert (
            results[0] < results[1] < results[2]
        ), f"Expected P(γ=4) < P(γ=1) < P(γ=0.25), got {results}"
