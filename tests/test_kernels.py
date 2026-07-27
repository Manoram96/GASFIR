"""Tests for kernel functions.

This module tests the kernel functions in the gasfir.kernels module.
"""

import unittest

import numpy as np

from gasfir.kernels import (
    Kernel_f_term,
    Kernel_phase_term,
    get_diabatic_ionization_probability,
    get_diabatic_ionization_rate,
    get_probability_quasi_static_limit,
    get_rate_quasi_static_limit,
)
from gasfir.pulse import create_pulse

from .test_utils import TestCategory, TimedTestRunner


@TestCategory("Ionization Rates")
class TestIonizationRates(unittest.TestCase):
    """Tests for ionization rate calculations."""

    def setUp(self):
        """Set up test fixtures."""
        self.laser = create_pulse(800, 1e14, 0, 3)
        self.params = {
            "E_g": 0.5,
            "αPol": 0.0,
            "a1": 1.0,
            "a2": 1.0,
            "a3": 0.0,
            "a0": 1.0,
            "a5": 1.0,
            "a6": 1.0,
            "a4": 1.0,
            "t4": 1.0,
            "t5": 1.0,
            "div_p": 0.25,
            "div_theta": 0.25,
        }

    def test_ion_rate_gasfir(self):
        """Test GASFIR ionization rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = get_diabatic_ionization_rate(
            t_grid, self.laser, self.params, kernel_type="GASFIR"
        )
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))

    def test_ion_rate_sfa(self):
        """Test SFA ionization rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = get_diabatic_ionization_rate(
            t_grid, self.laser, self.params, kernel_type="exact_SFA"
        )
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))

    def test_qs_rate(self):
        """Test quasi-static rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = get_rate_quasi_static_limit(t_grid, self.laser, self.params)
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))


@TestCategory("Ionization Probabilities")
class TestIonizationProbabilities(unittest.TestCase):
    """Tests for ionization probability calculations."""

    def setUp(self):
        """Set up test fixtures."""
        self.laser = create_pulse(800, 1e14, 0, 3)
        self.params = {
            "E_g": 0.5,
            "αPol": 0.0,
            "a1": 1.0,
            "a2": 1.0,
            "a3": 0.0,
            "a0": 1.0,
            "a5": 1.0,
            "a6": 1.0,
            "a4": 1.0,
            "t4": 1.0,
            "t5": 1.0,
            "div_p": 0.25,
            "div_theta": 0.25,
        }

    def test_ion_prob_gasfir(self):
        """Test GASFIR ionization probability calculation."""
        prob = get_diabatic_ionization_probability(
            self.laser, self.params, kernel_type="GASFIR"
        )
        self.assertTrue(0 <= prob <= 1)

    def test_ion_prob_sfa(self):
        """Test SFA ionization probability calculation."""
        prob = get_diabatic_ionization_probability(
            self.laser, self.params, kernel_type="exact_SFA"
        )
        self.assertTrue(0 <= prob <= 1)

    def test_qs_prob(self):
        """Test quasi-static probability calculation."""
        prob = get_probability_quasi_static_limit(self.laser, self.params)
        self.assertTrue(0 <= prob <= 1)

    def test_prob_with_rates(self):
        """Test probability calculation with rate return."""
        prob, t_grid, rates = get_diabatic_ionization_probability(
            self.laser, self.params, ret_Rate=True
        )
        # self.assertTrue(0 <= prob <= 1)
        self.assertEqual(len(rates), len(t_grid))
        # self.assertTrue(np.all(rates >= 0))


if __name__ == "__main__":
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
