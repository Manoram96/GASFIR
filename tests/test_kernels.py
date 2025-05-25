"""Tests for kernel functions.

This module tests the kernel functions in the gasfir.kernels module.
"""

import unittest
import numpy as np
from gasfir.kernels import (
    IonRate, IonProb, QSRate, QSProb,
    Kernel_f_term, Kernel_phase_term
)
from gasfir.field_functions import create_pulse
from gasfir.test_utils import TestCategory, TimedTestRunner

@TestCategory("Kernel Components")
class TestKernelComponents(unittest.TestCase):
    """Tests for individual kernel components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.params = {
            'E_g': 0.5,  # Ionization potential
            'αPol': 0.0,  # Polarizability
            'tau': 1.0,  # Time constant
            'e1': 1.0,  # Exponential decay factor 1
            'e2': 0.0,  # Exponential decay factor 2
            't0': 1.0,  # Normalization factor
            't1': 1.0,  # Multiplier 1
            't2': 1.0,  # Multiplier 2
            't3': 1.0,  # Power of denominator
            't4': 1.0,  # Power of xi1 term
            't5': 1.0,  # Power of xi2 term
        }
        
    def test_kernel_f_term(self):
        """Test pre-exponential factor calculation."""
        EFp = 1.0
        EFm = 1.0
        term0 = 1j/(1.0 + 1j*self.params['tau'])
        term1 = 0.5
        term2 = 0.25
        Ti = 1.0
        
        result = Kernel_f_term(EFp, EFm, term0, term1, term2, Ti, self.params)
        self.assertTrue(isinstance(result, complex))
        self.assertTrue(np.isfinite(result))
        
    def test_kernel_phase_term(self):
        """Test phase term calculation."""
        term0 = 1j/(1.0 + 1j*self.params['tau'])
        term1 = 0.5
        term2 = 0.25
        DelAbar = 0.1
        DelA2bar = 0.2
        E2diff = 0.3
        Ti = 1.0
        
        result = Kernel_phase_term(term0, term1, term2, DelAbar, DelA2bar, E2diff, Ti, self.params)
        self.assertTrue(isinstance(result, complex))
        self.assertTrue(np.isfinite(result))

@TestCategory("Ionization Rates")
class TestIonizationRates(unittest.TestCase):
    """Tests for ionization rate calculations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.laser = create_pulse(800, 1e14, 0, 3)
        self.params = {
            'E_g': 0.5,
            'αPol': 0.0,
            'tau': 1.0,
            'e1': 1.0,
            'e2': 0.0,
            't0': 1.0,
            't1': 1.0,
            't2': 1.0,
            't3': 1.0,
            't4': 1.0,
            't5': 1.0,
            'div_p': 0.25,
            'div_theta': 0.25
        }
        
    def test_ion_rate_gasfir(self):
        """Test GASFIR ionization rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = IonRate(t_grid, self.laser, self.params, kernel_type="GASFIR")
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))
        
    def test_ion_rate_sfa(self):
        """Test SFA ionization rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = IonRate(t_grid, self.laser, self.params, kernel_type="exact_SFA")
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))
        
    def test_qs_rate(self):
        """Test quasi-static rate calculation."""
        t_grid = np.linspace(-10, 10, 21)
        rates = QSRate(t_grid, self.laser, self.params)
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))

@TestCategory("Ionization Probabilities")
class TestIonizationProbabilities(unittest.TestCase):
    """Tests for ionization probability calculations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.laser = create_pulse(800, 1e14, 0, 3)
        self.params = {
            'E_g': 0.5,
            'αPol': 0.0,
            'tau': 1.0,
            'e1': 1.0,
            'e2': 0.0,
            't0': 1.0,
            't1': 1.0,
            't2': 1.0,
            't3': 1.0,
            't4': 1.0,
            't5': 1.0,
            'div_p': 0.25,
            'div_theta': 0.25
        }
        
    def test_ion_prob_gasfir(self):
        """Test GASFIR ionization probability calculation."""
        prob = IonProb(self.laser, self.params, kernel_type="GASFIR")
        self.assertTrue(0 <= prob <= 1)
        
    def test_ion_prob_sfa(self):
        """Test SFA ionization probability calculation."""
        prob = IonProb(self.laser, self.params, kernel_type="exact_SFA")
        self.assertTrue(0 <= prob <= 1)
        
    def test_qs_prob(self):
        """Test quasi-static probability calculation."""
        prob = QSProb(self.laser, self.params)
        self.assertTrue(0 <= prob <= 1)
        
    def test_prob_with_rates(self):
        """Test probability calculation with rate return."""
        prob, (t_grid, rates) = IonProb(self.laser, self.params, ret_Rate=True)
        self.assertTrue(0 <= prob <= 1)
        self.assertEqual(len(rates), len(t_grid))
        self.assertTrue(np.all(rates >= 0))

if __name__ == '__main__':
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner) 