"""Tests for utility functions.

This module tests the utility functions in the gasfir.utils module.
"""

import unittest
import numpy as np
from gasfir.utils import (
    soft_window, find_zero_crossings, find_extrema_positions,
    meshgrid, get_momentum_grid
)
from gasfir.field_functions import create_pulse
from gasfir.test_utils import TestCategory, TimedTestRunner

@TestCategory("Window Functions")
class TestWindowFunctions(unittest.TestCase):
    """Tests for window function calculations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.x = np.linspace(-10, 10, 1000)
        
    def test_soft_window_basic(self):
        """Test basic soft window behavior."""
        window = soft_window(self.x, -5, 5)
        self.assertEqual(window.shape, self.x.shape)
        self.assertTrue(np.all(window >= 0))
        self.assertTrue(np.all(window <= 1))
        
    def test_soft_window_reversed(self):
        """Test soft window with reversed boundaries."""
        window = soft_window(self.x, 5, -5)
        self.assertEqual(window.shape, self.x.shape)
        self.assertTrue(np.all(window >= 0))
        self.assertTrue(np.all(window <= 1))
        
    def test_soft_window_edges(self):
        """Test soft window edge behavior."""
        window = soft_window(self.x, -5, 5)
        self.assertTrue(np.allclose(window[self.x < -5], 1))
        self.assertTrue(np.allclose(window[self.x > 5], 0))

@TestCategory("Signal Analysis")
class TestSignalAnalysis(unittest.TestCase):
    """Tests for signal analysis functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.x = np.linspace(-10, 10, 1000)
        
    def test_find_zero_crossings_sine(self):
        """Test zero crossing detection for sine wave."""
        y = np.sin(self.x)
        zeros = find_zero_crossings(self.x, y)
        expected = np.array([x for x in self.x if abs(np.sin(x)) < 1e-10])
        self.assertTrue(np.allclose(zeros, expected, atol=1e-3))
        
    def test_find_extrema_sine(self):
        """Test extrema detection for sine wave."""
        y = np.sin(self.x)
        extrema = find_extrema_positions(self.x, y)
        # Extrema of sin(x) occur at x = pi/2 + n*pi
        expected = np.array([x for x in self.x if abs(abs(x % np.pi) - np.pi/2) < 1e-1])
        self.assertTrue(np.allclose(extrema, expected, atol=1e-1))
        
    def test_find_zero_crossings_constant(self):
        """Test zero crossing detection for constant function."""
        y = np.ones_like(self.x)
        zeros = find_zero_crossings(self.x, y)
        self.assertEqual(len(zeros), 0)

@TestCategory("Grid Generation")
class TestGridGeneration(unittest.TestCase):
    """Tests for grid generation functions."""
    
    def test_meshgrid_basic(self):
        """Test basic meshgrid generation."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        xx, yy = meshgrid(x, y)
        self.assertEqual(xx.shape, (3, 3))
        self.assertEqual(yy.shape, (3, 3))
        self.assertTrue(np.all(xx[0] == x))
        self.assertTrue(np.all(yy[:, 0] == y))
        
    def test_momentum_grid(self):
        """Test momentum grid generation."""
        laser = create_pulse(800, 1e14, 3.0, 0)
        p_grid, theta_grid, window = get_momentum_grid(0.25, 0.25, laser, 0.5)
        
        # Check shapes and ranges
        self.assertTrue(len(p_grid.shape) == 1)
        self.assertTrue(len(theta_grid.shape) == 1)
        self.assertEqual(window.shape, p_grid.shape)
        
        # Check physical constraints
        self.assertTrue(np.all(p_grid >= 0))
        self.assertTrue(np.all(theta_grid >= 0))
        self.assertTrue(np.all(theta_grid <= np.pi))
        self.assertTrue(np.all(window >= 0))
        self.assertTrue(np.all(window <= 1))

if __name__ == '__main__':
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner) 