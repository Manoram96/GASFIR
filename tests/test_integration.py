"""Integration tests for GASFIR package.

These tests verify that different components work together correctly
and that the complete workflow functions as expected.
"""

import pytest
import numpy as np
from gasfir import (
    get_diabatic_ionization_probability,
    get_diabatic_ionization_rate,
    get_probability_quasi_static_limit,
    get_rate_quasi_static_limit,
    create_pulse,
    get_parameters,
    Pulse,
    CosNPulse
)

class TestCompleteWorkflow:
    """Test complete workflow from pulse creation to ionization calculation."""
    
    def test_basic_workflow(self):
        """Test the complete basic workflow."""
        # 1. Create laser pulse
        laser = create_pulse(800, 1e14, 0, 3)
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
        rates = get_diabatic_ionization_rate(t_grid=t_grid, pulse=laser, param_dict=params)
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        assert np.all(rates >= -1e-6)  # Allow small negative values due to numerical precision
        
        # 5. Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)
        assert isinstance(qs_prob, float)
        assert 0 <= qs_prob <= 1
        
        # 6. Calculate quasi-static rate
        qs_rates = get_rate_quasi_static_limit(t_grid=t_grid, pulse=laser, param_dict=params)
        assert isinstance(qs_rates, np.ndarray)
        assert len(qs_rates) == len(t_grid)
        assert np.all(qs_rates >= -1e-6)  # Allow small negative values due to numerical precision

    def test_multi_pulse_workflow(self):
        """Test workflow with multiple pulses."""
        # 1. Create multiple laser pulses
        laser1 = create_pulse(800, 1e14, 0, 3)
        laser2 = create_pulse(400, 5e13, np.pi/2, 2)
        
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
        
        rates1 = get_diabatic_ionization_rate(t_grid=t_grid1, pulse=laser1, param_dict=params)
        rates2 = get_diabatic_ionization_rate(t_grid=t_grid2, pulse=laser2, param_dict=params)
        
        assert isinstance(rates1, np.ndarray)
        assert isinstance(rates2, np.ndarray)
        assert len(rates1) == len(t_grid1)
        assert len(rates2) == len(t_grid2)

    @pytest.mark.parametrize("medium_name", ['N2_Hacc5_QS', 'H2_Hacc5_QS', 'Cs_QS', 'Fr_QS', 'Rb_QS', 'H_SFA', 'H_diabatic', 'H_QS', 'Ne_Hacc4_QS', 'Hydrogen_SFA', 'Hydrogen_diabatic', 'Hydrogen_QS', 'Hydrogen'])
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
        laser = create_pulse(800, 1e14, 0, 3)
        params = get_parameters("Hydrogen_SFA").copy()
        
        # Modify parameters
        params['E_g'] = 0.8  # Different ionization potential
        params['a1'] = 1.5   # Different time constant
        
        # Calculate with modified parameters
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)
        assert 0 <= prob <= 1

    def test_quasi_static_workflow(self):
        """Test quasi-static calculation workflow."""
        # 1. Create laser pulse
        laser = create_pulse(800, 1e14, 0, 30)
        params = get_parameters("Hydrogen_SFA")

        # 2. Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)
        assert isinstance(qs_prob, float)
        assert 0 <= qs_prob <= 1

        # 3. Calculate quasi-static rate
        t_grid = laser.get_tgrid(dt=1)
        qs_rates = get_rate_quasi_static_limit(t_grid=t_grid, pulse=laser, param_dict=params)
        assert isinstance(qs_rates, np.ndarray)
        assert len(qs_rates) == len(t_grid)
        assert np.all(qs_rates >= 0)

    def test_parameter_consistency(self):
        """Test that different parameter sets give consistent results."""
        laser_field = create_pulse(800, 1e14, 0, 3)
        
        # Test with different parameter sets that actually exist
        parameter_sets = ["H_SFA", "H_diabatic", "H_QS"]
        
        results = []
        for param_name in parameter_sets:
            params = get_parameters(param_name).copy()
            prob = get_diabatic_ionization_probability(pulse=laser_field, param_dict=params)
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
        laser = create_pulse(800, 1e14, 0, 3)
        params = get_parameters("Hydrogen_SFA")
        
        # Calculate probability
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        
        # Calculate rate and integrate
        t_grid = laser.get_tgrid(dt=0.1)
        rates = get_diabatic_ionization_rate(t_grid=t_grid, pulse=laser, param_dict=params)
        
        # Integrate rate to get probability
        integrated_prob = np.trapezoid(rates, t_grid)
        
        # The integrated rate should be close to the direct probability calculation
        # Allow for some numerical differences
        assert abs(prob - integrated_prob) < 0.1

    def test_kernel_consistency(self):
        """Test consistency between different kernel types."""
        laser = create_pulse(800, 1e14, 0, 3)
        params = get_parameters("Hydrogen_SFA")
        
        # Calculate with GASFIR kernel
        prob_gasfir = get_diabatic_ionization_probability(
            pulse=laser, param_dict=params, kernel_type="GASFIR"
        )
        
        # Calculate with exact SFA kernel
        params['div_p'] = 1
        params['div_theta'] = 1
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
        laser = create_pulse(800, 1e14, 0, 3)
        params = get_parameters("Hydrogen_SFA")
        
        # Calculate quasi-static probability
        qs_prob = get_probability_quasi_static_limit(pulse=laser, param_dict=params)
        
        # Calculate quasi-static rate and integrate
        t_grid = laser.get_tgrid(dt=0.1)
        qs_rates = get_rate_quasi_static_limit(t_grid=t_grid, pulse=laser, param_dict=params)
        
        # Integrate rate
        integrated_qs_prob = np.trapezoid(qs_rates, t_grid)
        
        # Should be consistent
        assert abs(qs_prob - integrated_qs_prob) < 0.1

class TestPerformanceIntegration:
    """Test performance of complete workflows."""
    
    def test_large_scale_calculation(self):
        """Test performance with large-scale calculations."""
        laser = create_pulse(800, 1e14, 0, 3)
        params = get_parameters("Hydrogen_SFA")
        
        # Large time grid
        t_grid = np.linspace(-1000, 1000, 5000)
        
        # Should complete without errors
        rates = get_diabatic_ionization_rate(t_grid=t_grid, pulse=laser, param_dict=params)
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        
        # Calculate probability
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)

    def test_multiple_parameter_sets_performance(self):
        """Test performance with multiple parameter sets."""
        laser = create_pulse(800, 1e14, 0, 3)
        
        # Test multiple parameter sets
        for i in range(10):
            params = get_parameters("Hydrogen_SFA").copy()
            # Modify parameters slightly
            params['E_g'] = 0.5 + i * 0.1
            params['a1'] = 1.0 + i * 0.05
            
            prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
            assert isinstance(prob, float)
            assert 0 <= prob <= 1

class TestErrorHandlingIntegration:
    """Test error handling in complete workflows."""
    
    def test_invalid_parameter_workflow(self):
        """Test error handling with invalid parameters in workflow."""
        laser = create_pulse(800, 1e14, 0, 3)
        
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
        laser = create_pulse(800, 1e14, 0, 3)
        incomplete_params = {"E_g": 0.5}  # Missing other required parameters
        
        with pytest.raises((SystemError, TypeError, KeyError)):
            get_diabatic_ionization_probability(pulse=laser, param_dict=incomplete_params)

class TestRealWorldScenarios:
    """Test realistic usage scenarios."""
    
    def test_typical_laser_parameters(self):
        """Test with typical laser parameters used in experiments."""
        # Typical Ti:Sapphire laser
        laser = create_pulse(800, 1e14, 0, 3)  # 800nm, 1e14 W/cm2, 30fs
        params = get_parameters("Hydrogen_SFA")
        
        prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(prob, float)
        assert 0 <= prob <= 1
        
        # Typical mid-IR laser
        laser_midir = create_pulse(1000, 5e13, np.pi/4, 5)  # 3.2μm, 5e13 W/cm2, 50fs
        prob_midir = get_diabatic_ionization_probability(pulse=laser_midir, param_dict=params)
        assert isinstance(prob_midir, float)
        assert 0 <= prob_midir <= 1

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
        """Test intensity dependence of ionization."""
        params = get_parameters("Hydrogen_SFA")
        intensities = [1e13, 1e14, 1e15, 1e16]  # Different intensities
        
        results = []
        for intensity in intensities:
            laser = create_pulse(800, intensity, 0, 30)
            prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
            results.append(prob)
            assert isinstance(prob, float)
            assert 0 <= prob <= 1
        
        # Higher intensities should generally give higher probabilities
        # (though this is not always true due to saturation effects)
        assert len(set(results)) == len(results) 