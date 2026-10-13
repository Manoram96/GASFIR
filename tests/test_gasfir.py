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
    AtomicUnits,
    CosNPulse,
    OptCyc_au,
    Pulse,
    create_pulse,
    get_diabatic_ionization_probability,
    get_diabatic_ionization_rate,
    get_parameters,
    get_probability_quasi_static_limit,
    get_quasi_static_rate_for_field,
    get_rate_quasi_static_limit,
)


@pytest.fixture
def setup_laser_and_params():
    """Pulse at γ=1 (10-photon wavelength, 6 cycles) with fitted H_SFA params."""
    laser_field = create_pulse(
        wavel=WL_10PH_NM,
        intens=I_BORDER_Wcm2,
        fwhmCyc=N_CYCLES,
        cep=0,
    )
    params = get_parameters("H_SFA")
    params["div_p"] = 1
    params["div_theta"] = 1
    return laser_field, params


class TestIonizationProbability:
    """Test class for ionization probability calculations."""

    def test_basic_ionization_probability(self, setup_laser_and_params):
        """Test basic ionization probability calculation."""
        laser_field, params = setup_laser_and_params
        result = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params
        )
        assert isinstance(result, float)
        assert 0 <= result <= 1
        assert not np.isnan(result)
        assert not np.isinf(result)

    def test_ionization_probability_with_options(self, setup_laser_and_params):
        """Test ionization probability with different options."""
        laser_field, params = setup_laser_and_params

        # Test with different dt and dT values
        result1 = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params, dt=1.0, dT=0.125
        )
        result2 = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params, dt=2.0, dT=0.25
        )
        assert isinstance(result1, float)
        assert isinstance(result2, float)
        assert 0 <= result1 <= 1
        assert 0 <= result2 <= 1

        # Test with filter threshold
        result3 = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params, filterTreshold=0.01
        )
        assert isinstance(result3, float)
        assert 0 <= result3 <= 1

        # Test with return rates
        prob, t_grid, rates = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params, ret_Rate=True
        )
        assert isinstance(prob, float)
        assert isinstance(t_grid, np.ndarray)
        assert isinstance(rates, np.ndarray)
        assert len(t_grid) == len(rates)
        # assert np.all(rates >= 0)

    @pytest.mark.parametrize("kernel_type", ["GASFIR", "exact_SFA"])
    def test_different_kernel_types(self, setup_laser_and_params, kernel_type):
        """Test different kernel types."""
        laser_field, params = setup_laser_and_params
        result = get_diabatic_ionization_probability(
            pulse=laser_field, param_dict=params, kernel_type=kernel_type
        )
        assert isinstance(result, float)
        assert 0 <= result <= 1

    def test_edge_cases(self, setup_laser_and_params):
        """Test edge cases and potential error conditions."""
        _, params = setup_laser_and_params

        # Zero intensity → probability must be exactly 0
        zero_laser = create_pulse(WL_10PH_NM, 0, 0, N_CYCLES)
        result = get_diabatic_ionization_probability(
            pulse=zero_laser, param_dict=params
        )
        assert result == 0

        # Sub-cycle pulse
        short_laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, 0.1)
        result = get_diabatic_ionization_probability(
            pulse=short_laser, param_dict=params
        )
        assert isinstance(result, float)
        assert 0 <= result <= 1

        # Multi-cycle pulse (6 cycles)
        long_laser = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        result = get_diabatic_ionization_probability(
            pulse=long_laser, param_dict=params
        )
        assert isinstance(result, float)
        assert 0 <= result <= 1

    @pytest.mark.parametrize("wavelength", [200, 400, 800, 1600])
    def test_different_wavelengths(self, setup_laser_and_params, wavelength):
        """Test calculations with different wavelengths."""
        _, params = setup_laser_and_params
        laser = create_pulse(wavelength, 1e14, 0, 1)
        result = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(result, float)
        assert 0 <= result <= 1

    @pytest.mark.parametrize(
        "intensity,label",
        [
            (I_MULTI_Wcm2, "multiphoton γ=4"),
            (I_BORDER_Wcm2, "border γ=1"),
            (I_TUNNEL_Wcm2, "tunnel γ=0.25"),
        ],
    )
    def test_different_intensities(self, setup_laser_and_params, intensity, label):
        """Test calculations across tunnel, border, and multiphoton regimes."""
        _, params = setup_laser_and_params
        laser = create_pulse(WL_10PH_NM, intensity, 0, N_CYCLES)
        result = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
        assert isinstance(result, float), f"Expected float for {label}"
        assert 0 <= result <= 1, f"Probability out of range for {label}"

    def test_invalid_parameters(self, setup_laser_and_params):
        """Test error handling for invalid parameters."""
        laser_field, params = setup_laser_and_params

        # Test with invalid kernel type
        with pytest.raises(NotImplementedError):
            get_diabatic_ionization_probability(
                pulse=laser_field, param_dict=params, kernel_type="invalid"
            )


class TestIonizationRate:
    """Test class for ionization rate calculations."""

    def test_basic_ionization_rate(self, setup_laser_and_params):
        """Test basic ionization rate calculation."""
        laser_field, params = setup_laser_and_params
        t_grid = laser_field.get_tgrid(dt=1)
        rates = get_diabatic_ionization_rate(
            t_grid=t_grid, pulse=laser_field, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        # assert np.all(rates >= 0)

    def test_ionization_rate_no_tgrid(self, setup_laser_and_params):
        """Test ionization rate without providing t_grid."""
        laser_field, params = setup_laser_and_params
        t_grid, rates = get_diabatic_ionization_rate(
            t_grid=None, pulse=laser_field, param_dict=params
        )
        assert isinstance(t_grid, np.ndarray)
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        # assert np.all(rates >= 0)

    def test_ionization_rate_irregular_grid(self, setup_laser_and_params):
        """Test ionization rate with irregular time grid."""
        laser_field, params = setup_laser_and_params
        t_grid = np.array([-10, -5.5, 0, 3.7, 8.2, 15])
        rates = get_diabatic_ionization_rate(
            t_grid=t_grid, pulse=laser_field, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        # assert np.all(rates >= 0)


class TestQuasiStaticCalculations:
    """Test class for quasi-static calculations."""

    def test_basic_quasi_static_probability(self, setup_laser_and_params):
        """Test basic quasi-static probability calculation."""
        laser_field, params = setup_laser_and_params
        result = get_probability_quasi_static_limit(
            pulse=laser_field, param_dict=params
        )
        assert isinstance(result, float)
        assert 0 <= result <= 1

    def test_basic_quasi_static_rate(self, setup_laser_and_params):
        """Test basic quasi-static rate calculation."""
        laser_field, params = setup_laser_and_params
        t_grid = laser_field.get_tgrid(dt=1)
        rates = get_rate_quasi_static_limit(
            t_grid=t_grid, pulse=laser_field, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(t_grid)
        assert np.all(rates >= 0)

    def test_quasi_static_rate_for_field(self, setup_laser_and_params):
        """Test quasi-static rate calculation for specific field values."""
        _, params = setup_laser_and_params
        field_values = np.array([0.1, 0.5, 1.0, 2.0])
        rates = get_quasi_static_rate_for_field(field_values, param_dict=params)
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(field_values)
        assert np.all(rates >= 0)


class TestPulseCreation:
    """Test class for pulse creation and manipulation."""

    def test_create_pulse(self):
        """Test pulse creation with different parameters."""
        pulse = create_pulse(800, 1e14, 0, 3)
        assert isinstance(pulse, Pulse)

        # Test with different parameters
        pulse2 = create_pulse(400, 5e13, np.pi / 2, 5)
        assert isinstance(pulse2, Pulse)

    def test_cosn_pulse(self):
        """Test CosNPulse creation."""
        # CosNPulse requires FWHM in atomic units, not optical cycles
        # For 800nm, 3 optical cycles ≈ 72 atomic units
        fwhm_au = 72.0  # FWHM in atomic units
        pulse = CosNPulse(800, 1e14, 0, fwhm_au, envelope_N=8)
        assert isinstance(pulse, CosNPulse)

    def test_fwhm_conversion(self):
        """Test FWHM conversion functions."""
        fwhm_oc = 3.0
        fwhm_au = OptCyc_au(fwhm_oc, 800)
        assert isinstance(fwhm_au, float)
        assert fwhm_au > 0

    def test_pulse_operations(self):
        """Test Pulse operations."""
        pulse = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)

        t_grid = pulse.get_tgrid(dt=1)
        assert isinstance(t_grid, np.ndarray)
        assert len(t_grid) > 0


class TestParameterStore:
    """Test class for parameter store functionality."""

    def test_sio2_tbmbj_crystal_set(self):
        """SiO2_TBmBJ: crystal set, a0 per bohr^3 (lattice constant 1)."""
        p = get_parameters("SiO2_TBmBJ")
        for key in ("E_g", "a1", "a2", "a3", "m_eff", "a0_per_au3"):
            assert key in p
        assert p["lattice_constant_au"] == 1.0
        # 60 excited electrons per 18-atom TDDFT cell of 1525.2 bohr^3
        assert p["a0_per_au3"] * 1525.2 == pytest.approx(60.0, rel=1e-3)

    def test_get_parameters_list(self):
        """Test parameter retrieval when no medium is specified."""
        params_list = get_parameters()
        assert isinstance(params_list, list)
        assert len(params_list) > 0
        # Check that some expected media are present
        expected_media = [
            "H_SFA",
            "H_diabatic",
            "H_QS",
            "N2_Hacc5_QS",
            "He_Hacc5_QS",
            "SiO2_Ulmic",
            "SiO2_TBmBJ",
        ]
        for medium in expected_media:
            assert medium in params_list

    def test_get_parameters_specific_medium(self):
        """Test parameter retrieval for specific media."""
        # Test Hydrogen SFA parameters
        params = get_parameters("H_SFA")
        assert isinstance(params, dict)
        required_keys = ["E_g", "a1", "a2", "a3", "a0", "a4"]
        for key in required_keys:
            assert key in params
            assert isinstance(params[key], (int, float))

        # Test Hydrogen QS parameters
        params = get_parameters("H_QS")
        assert isinstance(params, dict)
        required_keys = ["E_g", "a1", "a2", "a0", "a4"]
        for key in required_keys:
            assert key in params
            assert isinstance(params[key], (int, float))

    def test_get_parameters_case_insensitive(self):
        """Test that parameter retrieval is case insensitive."""
        params1 = get_parameters("H_SFA")
        params2 = get_parameters("h_sfa")
        params3 = get_parameters("H_sfa")

        assert params1 == params2
        assert params1 == params3

    def test_get_parameters_aliases(self):
        """Test that parameter aliases work correctly."""
        # Test that Hydrogen_SFA returns the same as H_SFA
        params1 = get_parameters("H_SFA")
        params2 = get_parameters("Hydrogen_SFA")
        assert params1 == params2

        # Test that Hydrogen_diabatic returns the same as H_diabatic
        params1 = get_parameters("H_diabatic")
        params2 = get_parameters("Hydrogen_diabatic")
        assert params1 == params2

    def test_invalid_parameter_name(self):
        """Test error handling with invalid parameter name."""
        with pytest.raises(ValueError):
            get_parameters("invalid_parameter")

    def test_parameter_structure_validation(self):
        """Test that parameters have the expected structure."""
        # Test SFA parameters (should have diabatic parameters)
        params = get_parameters("H_SFA")
        assert "E_g" in params
        assert "a1" in params
        assert "a2" in params
        assert "a3" in params  # diabatic parameter
        assert "a0" in params
        assert "a4" in params

        # Test QS parameters (may not have diabatic parameters)
        params = get_parameters("H_QS")
        assert "E_g" in params
        assert "a1" in params
        assert "a2" in params
        assert "a0" in params
        assert "a4" in params
        # QS parameters may not have a3 and a5

    def test_parameter_values(self):
        """Test that parameter values are reasonable."""
        params = get_parameters("H_SFA")

        # Check that E_g (ionization potential) is positive
        assert params["E_g"] > 0

        # Check that a1 (time constant) is positive
        assert params["a1"] > 0

        # Check that a2 (exponential decay) is positive
        assert params["a2"] > 0


# class TestAtomicUnits:
#     """Test class for atomic units functionality."""

#     def test_atomic_units(self):
#         """Test atomic units constants."""
#         assert hasattr(AtomicUnits, 'hbar')
#         assert hasattr(AtomicUnits, 'm_e')
#         assert hasattr(AtomicUnits, 'e')
#         assert hasattr(AtomicUnits, 'a_0')

#         # Test that constants are positive
#         assert AtomicUnits.hbar > 0
#         assert AtomicUnits.m_e > 0
#         assert AtomicUnits.e > 0
#         assert AtomicUnits.a_0 > 0


class TestErrorHandling:
    """Test class for error handling."""

    def test_invalid_laser_field(self):
        """Test error handling with invalid laser field."""
        params = get_parameters("Hydrogen_SFA")

        with pytest.raises(TypeError):
            get_diabatic_ionization_probability(laser_field=None, param_dict=params)

    def test_invalid_param_dict(self):
        """Test error handling with invalid parameter dictionary."""
        laser_field = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)

        with pytest.raises(TypeError):
            get_diabatic_ionization_probability(
                laser_field=laser_field, param_dict=None
            )

    def test_missing_required_parameters(self):
        """Test error handling with missing required parameters."""
        laser_field = create_pulse(WL_10PH_NM, I_BORDER_Wcm2, 0, N_CYCLES)
        incomplete_params = {"E_g": IP_H_AU}  # missing a0, a1, a2

        with pytest.raises((SystemError, TypeError, KeyError)):
            get_diabatic_ionization_probability(
                pulse=laser_field, param_dict=incomplete_params
            )


class TestPerformance:
    """Test class for performance-related tests."""

    def test_large_time_grid(self, setup_laser_and_params):
        """Test performance with large time grid."""
        laser_field, params = setup_laser_and_params
        large_t_grid = np.linspace(-1000, 1000, 10000)

        # This should complete without errors
        rates = get_diabatic_ionization_rate(
            t_grid=large_t_grid, pulse=laser_field, param_dict=params
        )
        assert isinstance(rates, np.ndarray)
        assert len(rates) == len(large_t_grid)

    def test_multiple_calculations(self, setup_laser_and_params):
        """Test multiple calculations in sequence."""
        laser_field, params = setup_laser_and_params

        # Perform multiple calculations
        for i in range(5):
            result = get_diabatic_ionization_probability(
                pulse=laser_field, param_dict=params
            )
            assert isinstance(result, float)
            assert 0 <= result <= 1
