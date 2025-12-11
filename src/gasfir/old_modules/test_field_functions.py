"""Tests for field functions module.

This module demonstrates how to use the test utilities to run tests
with timing information and categorization.
"""

import unittest
import numpy as np
from gasfir.old_modules.field_functions import LaserField, create_pulse, fwhmOC_to_fwhmAU
from .test_utils import TestCategory, TimedTestRunner

@TestCategory("LaserField Basic")
class TestLaserFieldBasic(unittest.TestCase):
    """Basic tests for LaserField class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.laser = LaserField()
        
    def test_empty_field(self):
        """Test empty laser field behavior."""
        t = np.linspace(-10, 10, 100)
        self.assertTrue(np.allclose(self.laser.Electric_Field(t), 0))
        self.assertTrue(np.allclose(self.laser.Vector_potential(t), 0))
        
    def test_add_single_pulse(self):
        """Test adding a single pulse."""
        self.laser.add_pulse(800, 1e14, 0, 30)
        self.assertEqual(len(self.laser._pulses), 1)

@TestCategory("LaserField Computations")
class TestLaserFieldComputations(unittest.TestCase):
    """Tests for LaserField computational methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.laser = create_pulse(800, 1e14, 0.0, 3.0)
        self.t = np.linspace(-100, 100, 1000)
        
    def test_electric_field(self):
        """Test electric field calculation."""
        E = self.laser.Electric_Field(self.t)
        self.assertEqual(E.shape, self.t.shape)
        self.assertTrue(np.isfinite(E).all())
        
    def test_vector_potential(self):
        """Test vector potential calculation."""
        A = self.laser.Vector_potential(self.t)
        self.assertEqual(A.shape, self.t.shape)
        self.assertTrue(np.isfinite(A).all())
        
    def test_field_integrals(self):
        """Test field integral calculations."""
        intA = self.laser.int_A(self.t)
        intA2 = self.laser.int_A2(self.t)
        intE2 = self.laser.int_E2(self.t)
        
        self.assertTrue(np.isfinite(intA).all())
        self.assertTrue(np.isfinite(intA2).all())
        self.assertTrue(np.isfinite(intE2).all())

@TestCategory("Unit Conversions")
class TestUnitConversions(unittest.TestCase):
    """Tests for unit conversion functions."""
    
    def test_fwhm_conversion(self):
        """Test FWHM conversion from optical cycles to atomic units."""
        wavelength = 800
        fwhm_oc = 3.0
        fwhm_au = fwhmOC_to_fwhmAU(fwhm_oc, wavelength)
        self.assertTrue(np.isfinite(fwhm_au))
        self.assertGreater(fwhm_au, 0)

if __name__ == '__main__':
    # Run tests with timing information
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner) 