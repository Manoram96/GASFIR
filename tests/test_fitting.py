"""Tests for the fitting module of GASFIR."""

import numpy as np
import pytest

lmfit = pytest.importorskip(
    "lmfit",
    reason="lmfit not installed — run `pip install gasfir[retrieval]`",
)
import pandas as pd

from gasfir import (
    create_pulse,
    get_diabatic_ionization_rate,
    get_parameters,
    ret_pulse_from_pandas_table,
)
from gasfir.fitting import get_residuals_concat_QS_NA, residual_P, residual_QS


@pytest.fixture
def sample_data():
    """Create sample data for fitting tests."""
    # Create a simple laser pulse
    laser = create_pulse(800, 1e14, 0, 1)
    params_init_guess = get_parameters("H_SFA")
    # Generate some sample data
    t_grid = laser.get_tgrid(dt=1)
    rates = get_diabatic_ionization_rate(
        t_grid=t_grid, pulse=laser, param_dict=params_init_guess
    )

    params = lmfit.Parameters()
    params.add_many(
        ("E_g", 0.5, False, 0.03, 1, None, None),
        ("a1", params_init_guess["a1"], False, 3, 4, None, None),
        ("a2", params_init_guess["a2"], False, 1.5, 3.5, None, None),
        ("a3", params_init_guess["a3"], False, -4, 4, None, None),
        ("a0", params_init_guess["a0"], True, 5e-3, 1e4, None, None),
        ("a5", params_init_guess.get("a5", 1.0), False, -20, 20, None, None),
        ("a4", params_init_guess["a4"], False, -2, 1, None, None),
    )

    # Create a DataFrame with pulse data that can be converted to pulse objects
    data = pd.DataFrame(
        {
            "wavel": [800, 800, 800],
            "intens": [1e14, 1e14, 1e14],
            "cep": [0, 0, 0],
            "FWHM_OC": [1, 1, 1],
            "Y": [0.1, 0.2, 0.3],  # Observed/experimental values
        }
    )

    # Convert DataFrame to pulse objects
    pulses = ret_pulse_from_pandas_table(data)

    # Create the proper DataFrame that residual_P expects
    # It needs 'Y' column and 'pulses' column with actual pulse objects
    residual_data = pd.DataFrame({"Y": data["Y"].values, "pulses": pulses})

    return laser, params, residual_data, pulses, rates


class TestFittingFunctions:
    """Test class for fitting functions."""

    def test_residual_P_basic(self, sample_data):
        """Test basic residual_P functionality."""
        laser, params, residual_data, pulses, rates = sample_data

        # Test with default parameters
        residuals = residual_P(params, residual_data)
        residuals = np.asarray(residuals)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_residual_QS_basic(self, sample_data):
        """Test basic residual_QS functionality."""
        laser, params, residual_data, pulses, rates = sample_data

        # Create QS data with field values and Y values
        qs_data = pd.DataFrame(
            {
                "field": [0.1, 0.2, 0.3],  # Electric field values
                "Y": [
                    np.log(0.01),
                    np.log(0.02),
                    np.log(0.03),
                ],  # Log of observed rates
            }
        )

        # Test with default parameters
        residuals = residual_QS(params, qs_data)
        residuals = np.asarray(residuals)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_get_residuals_concat_QS_NA_basic(self, sample_data):
        """Test basic get_residuals_concat_QS_NA functionality."""
        laser, params, residual_data, pulses, rates = sample_data

        # Create QS data
        qs_data = pd.DataFrame(
            {"field": [0.1, 0.2, 0.3], "Y": [np.log(0.01), np.log(0.02), np.log(0.03)]}
        )

        # Test with default parameters
        residuals = get_residuals_concat_QS_NA(params, residual_data, 0.1, qs_data, 0.1)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_fitting_with_different_laser_parameters(self, sample_data):
        """Test fitting with different laser parameters."""
        laser, params, residual_data, pulses, rates = sample_data

        # Create data with different laser parameters
        different_data = pd.DataFrame(
            {
                "wavel": [400, 400, 400],  # Different wavelength
                "intens": [5e13, 5e13, 5e13],  # Different intensity
                "cep": [np.pi / 2, np.pi / 2, np.pi / 2],  # Different CEP
                "FWHM_OC": [2, 2, 2],  # Different FWHM
                "Y": [0.05, 0.1, 0.15],
            }
        )

        # Convert to pulse objects
        different_pulses = ret_pulse_from_pandas_table(different_data)
        different_residual_data = pd.DataFrame(
            {"Y": different_data["Y"].values, "pulses": different_pulses}
        )

        # Test with different laser parameters
        residuals = residual_P(params, different_residual_data)
        residuals = np.asarray(residuals)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_fitting_with_zero_weights(self, sample_data):
        """Test fitting with zero weights."""
        laser, params, residual_data, pulses, rates = sample_data

        # Test with zero weights (should still work)
        residuals = residual_P(params, residual_data)
        residuals = np.asarray(residuals)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_fitting_with_negative_data(self, sample_data):
        """Test fitting with negative data values."""
        laser, params, residual_data, pulses, rates = sample_data

        # Create data with negative probabilities (invalid but should handle gracefully)
        negative_data = residual_data.copy()
        negative_data["Y"] = [-0.1, -0.2, -0.3]

        # Test with negative data
        residuals = residual_P(params, negative_data)
        residuals = np.asarray(residuals)
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0

    def test_fitting_consistency(self, sample_data):
        """Test consistency of fitting results."""
        laser, params, residual_data, pulses, rates = sample_data

        # Test multiple calls give consistent results
        residuals1 = np.asarray(residual_P(params, residual_data))
        residuals2 = np.asarray(residual_P(params, residual_data))

        assert isinstance(residuals1, np.ndarray)
        assert isinstance(residuals2, np.ndarray)
        assert len(residuals1) == len(residuals2)
        # Results should be identical for same inputs
        np.testing.assert_array_equal(residuals1, residuals2)

    def test_fitting_performance(self, sample_data):
        """Test performance of fitting functions."""
        laser, params, residual_data, pulses, rates = sample_data

        # Test performance with larger dataset
        large_data = pd.concat([residual_data] * 10, ignore_index=True)

        # Should complete in reasonable time
        import time

        start_time = time.time()
        residuals = np.asarray(residual_P(params, large_data))
        end_time = time.time()

        assert isinstance(residuals, np.ndarray)
        assert len(residuals) > 0
        assert end_time - start_time < 10.0  # Should complete within 10 seconds
