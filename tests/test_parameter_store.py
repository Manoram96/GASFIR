"""Tests for parameter store functions.

This module tests the parameter store functionality in the gasfir._parameter_store module.
"""

import unittest
import numpy as np
from gasfir._parameter_store import get_parameters, _write_parameters
from .test_utils import TestCategory, TimedTestRunner

@TestCategory("Parameter Store")
class TestParameterStore(unittest.TestCase):
    """Tests for parameter store functionality."""
    
    def test_get_parameters_basic(self):
        """Test basic parameter retrieval."""
        # Test getting parameters for known gases
        params = get_parameters("Hydrogen")
        self.assertIsInstance(params, dict)
        self.assertIn('E_g', params)
        self.assertIn('αPol', params)
        self.assertIn('a1', params)
        
    def test_get_parameters_case_insensitive(self):
        """Test case-insensitive parameter retrieval."""
        params1 = get_parameters("Hydrogen")
        params2 = get_parameters("hydrogen_SFA")
        params3 = get_parameters("HYDROGEN")
        
        # two cases give same value. They will difffer for SFA
        for key in params1:
            # self.assertNotEqual(params1[key], params2[key])
            self.assertEqual(params1[key], params3[key])
            
    def test_get_parameters_invalid(self):
        """Test parameter retrieval with invalid gas name."""
        with self.assertRaises(ValueError):
            get_parameters("InvalidGas")
            
    def test_parameter_values(self):
        """Test specific parameter values."""
        params = get_parameters("Hydrogen")
        
        # Check parameter ranges
        self.assertTrue(params['E_g'] > 0)  # Ionization potential should be positive
        self.assertTrue(params['a1'] > 0)  # Time constant should be positive
        self.assertTrue(params['αPol'] >= 0)  # Polarizability should be non-negative
        
    def test_parameter_types(self):
        """Test parameter value types."""
        params = get_parameters("Hydrogen")
        
        # Check parameter types
        for key, value in params.items():
            self.assertIsInstance(value, (int, float, complex))
            self.assertTrue(np.isfinite(value))
            
    def test_write_parameters(self):
        """Test parameter writing functionality."""
        test_params = {
            'E_g': 0.5,
            'αPol': 0.0,
            'a1': 1.0,
            'a2': 1.0,
            'a3': 0.0,
            'a0': 1.0,
            'a5': 1.0,
            'a6': 1.0,
            'a4': 1.0,
            't4': 1.0,
            't5': 1.0
        }
        
        # Write test parameters
        _write_parameters({"TestGas": test_params})
        
        # Read back and verify
        read_params = get_parameters("TestGas")
        for key in test_params:
            self.assertEqual(test_params[key], read_params[key])
            
    def test_parameter_consistency(self):
        """Test consistency of parameters across different gases."""
        gases = ["Hydrogen", "Helium", 'SiO2_ulmic', 'Si_ulmic', 'diamond_xc_PZ', 'diamond_xc_TBmBJ']
        required_params = {'E_g', 'αPol', 'a1', 'a2', 'a3', 'a0', 'a5', 'a6', 'a4', 't4', 't5'}
        
        for gas in gases:
            params = get_parameters(gas)
            # Check that all required parameters are present
            self.assertTrue(required_params.issubset(set(params.keys())))

if __name__ == '__main__':
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner) 