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
        self.start_time = time.perf_counter()
        super().startTest(test)
        
    def stopTest(self, test):
        """Stop timing a test and record the duration."""
        elapsed = time.perf_counter() - self.start_time
        test_name = self.getDescription(test)
        self.test_timings[test_name] = elapsed
        self.test_categories[test_name] = self.current_category
        super().stopTest(test)
        
    def getDescription(self, test) -> str:
        """Get a description of the test."""
        return f"{test.__class__.__name__}.{test._testMethodName}"

class TimedTestRunner(unittest.TextTestRunner):
    """Custom test runner that uses TimedTestResult."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resultclass = TimedTestResult
        
    def run(self, test):
        """Run the tests and print timing information."""
        result = super().run(test)
        self._print_summary(result)
        return result
    
    def _print_summary(self, result: TimedTestResult):
        """Print a summary table of test results with timing information."""
        print("\nTest Summary Report")
        print("==================")
        print(f"Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Tests run: {result.testsRun}")
        print(f"Failures: {len(result.failures)}")
        print(f"Errors: {len(result.errors)}")
        print(f"Skipped: {len(result.skipped)}")
        
        # Organize tests by category
        categories = {}
        for test_name, category in result.test_categories.items():
            if category not in categories:
                categories[category] = {
                    'passed': [],
                    'failed': [],
                    'error': [],
                    'skipped': []
                }
            
            # Determine test status
            status = 'passed'
            for failure in result.failures:
                if test_name == self.resultclass.getDescription(result, failure[0]):
                    status = 'failed'
                    break
            for error in result.errors:
                if test_name == self.resultclass.getDescription(result, error[0]):
                    status = 'error'
                    break
            for skip in result.skipped:
                if test_name == self.resultclass.getDescription(result, skip[0]):
                    status = 'skipped'
                    break
                    
            categories[category][status].append({
                'name': test_name,
                'time': result.test_timings[test_name]
            })
        
        # Print category-wise summary tables
        for category, tests in categories.items():
            print(f"\n{category}")
            print("=" * len(category))
            
            table_data = []
            for status in ['passed', 'failed', 'error', 'skipped']:
                for test in tests[status]:
                    table_data.append([
                        test['name'],
                        status.upper(),
                        f"{test['time']:.3f}s"
                    ])
            
            if table_data:
                print(tabulate(
                    table_data,
                    headers=['Test', 'Status', 'Time'],
                    tablefmt='grid'
                ))
                
                # Print timing statistics
                times = [test['time'] for status in tests.values() for test in status]
                if times:
                    print(f"\nTiming Statistics:")
                    print(f"  Mean: {np.mean(times):.3f}s")
                    print(f"  Std Dev: {np.std(times):.3f}s")
                    print(f"  Min: {np.min(times):.3f}s")
                    print(f"  Max: {np.max(times):.3f}s")

class TestCategory:
    """Decorator to categorize tests."""
    
    def __init__(self, category: str):
        self.category = category
        
    def __call__(self, test_item):
        if isinstance(test_item, type):
            # Class decorator
            original_setup = getattr(test_item, 'setUp', None)
            def new_setup(self):
                self._outcome.result.current_category = self.category
                if original_setup:
                    original_setup(self)
            test_item.setUp = new_setup
            test_item.category = self.category
        else:
            # Method decorator
            def wrapped(*args, **kwargs):
                instance = args[0]
                instance._outcome.result.current_category = self.category
                return test_item(*args, **kwargs)
            wrapped.__name__ = test_item.__name__
            return wrapped
        return test_item 