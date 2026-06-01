"""Test utilities for GASFIR package.

This module provides utilities for running tests with timing information
and generating summary reports.
"""

import sys
import time
import unittest
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from tabulate import tabulate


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
        self.test_categories[test.id()] = getattr(
            test, "_category", self.current_category
        )
        super().stopTest(test)

    def generate_report(self):
        """Generate a summary report of test results."""
        total_time = sum(self.test_timings.values())
        passed = len(
            [
                t
                for t in self.test_timings.keys()
                if t not in self.failures and t not in self.errors
            ]
        )
        failed = len(self.failures) + len(self.errors)

        # Group tests by category
        categories = {}
        for test_id, category in self.test_categories.items():
            if category not in categories:
                categories[category] = {
                    "passed": 0,
                    "failed": 0,
                    "time": 0.0,
                    "tests": [],
                }
            categories[category]["time"] += self.test_timings[test_id]
            if test_id in self.failures or test_id in self.errors:
                categories[category]["failed"] += 1
            else:
                categories[category]["passed"] += 1
            categories[category]["tests"].append(test_id)

        # Generate report table
        table_data = []
        for category, stats in categories.items():
            table_data.append(
                [
                    category,
                    stats["passed"],
                    stats["failed"],
                    f"{stats['time']:.3f}s",
                    f"{(stats['time']/total_time)*100:.1f}%",
                ]
            )

        print("\nTest Summary Report")
        print("==================")
        print(f"Total time: {total_time:.3f}s")
        print(f"Tests run: {passed + failed}")
        print(f"Tests passed: {passed}")
        print(f"Tests failed: {failed}")
        print("\nResults by Category:")
        print(
            tabulate(
                table_data,
                headers=["Category", "Passed", "Failed", "Time", "% of Total"],
                tablefmt="grid",
            )
        )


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
            if name.startswith("test_"):
                setattr(getattr(cls, name), "_category", category_name)
        return cls

    return decorator


if __name__ == "__main__":
    runner = TimedTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
