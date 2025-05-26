"""Test utilities for GASFIR package.

This module provides utilities for running tests with timing information
and generating summary reports.
"""

import unittest
import time
from typing import Dict, List, Optional, Tuple
from tabulate import tabulate
import sys
from datetime import datetime
import numpy as np

class TimedTestResult(unittest.TestResult):
    """Custom test result class that tracks timing information."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_timings: Dict[str, float] = {}
        self.test_categories: Dict[str, str] = {}
        self.start_time: float = 0.0
        self.current_category: str = "Uncategorized"
        
    def startTest(self, test):
        """Start timing a test."""
        self.start_time = time.time()
        super().startTest(test)
        
    def stopTest(self, test):
        """Stop timing a test and record the duration."""
        elapsed = time.time() - self.start_time
        self.test_timings[test.id()] = elapsed
        self.test_categories[test.id()] = getattr(test, '_category', self.current_category)
        super().stopTest(test)
        
    def generate_report(self):
        """Generate a summary report of test results."""
        total_time = sum(self.test_timings.values())
        passed = len([t for t in self.test_timings.keys() if t not in self.failures and t not in self.errors])
        failed = len(self.failures) + len(self.errors)
        
        # Group tests by category
        categories = {}
        for test_id, category in self.test_categories.items():
            if category not in categories:
                categories[category] = {
                    'passed': 0,
                    'failed': 0,
                    'time': 0.0,
                    'tests': []
                }
            categories[category]['time'] += self.test_timings[test_id]
            if test_id in self.failures or test_id in self.errors:
                categories[category]['failed'] += 1
            else:
                categories[category]['passed'] += 1
            categories[category]['tests'].append(test_id)
            
        # Generate report table
        table_data = []
        for category, stats in categories.items():
            table_data.append([
                category,
                stats['passed'],
                stats['failed'],
                f"{stats['time']:.3f}s",
                f"{(stats['time']/total_time)*100:.1f}%"
            ])
            
        print("\nTest Summary Report")
        print("==================")
        print(f"Total time: {total_time:.3f}s")
        print(f"Tests run: {passed + failed}")
        print(f"Tests passed: {passed}")
        print(f"Tests failed: {failed}")
        print("\nResults by Category:")
        print(tabulate(
            table_data,
            headers=['Category', 'Passed', 'Failed', 'Time', '% of Total'],
            tablefmt='grid'
        ))

class TimedTestRunner(unittest.TextTestRunner):
    """Custom test runner that uses TimedTestResult."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, resultclass=TimedTestResult, **kwargs)
        
    def run(self, test):
        """Run the tests and generate timing report."""
        result = super().run(test)
        result.generate_report()
        return result

def TestCategory(category_name):
    """Decorator to assign a category to test classes."""
    def decorator(cls):
        for name in dir(cls):
            if name.startswith('test_'):
                setattr(getattr(cls, name), '_category', category_name)
        return cls
    return decorator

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