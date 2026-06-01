#!/usr/bin/env python3
"""
Development setup script for GASFIR.

This script helps new contributors set up their development environment.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, check=True):
    """Run a shell command."""
    try:
        subprocess.run(cmd, check=check, shell=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        print(f"Error: {e}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("Error: Python 3.8 or higher is required.")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install development dependencies."""
    print("Installing development dependencies...")
    
    # Upgrade pip
    run_command("pip install --upgrade pip")
    
    # Install the package in development mode
    if not run_command("pip install -e '.[dev,docs]'"):
        print("Error: Failed to install development dependencies")
        return False
    
    print("✓ Development dependencies installed")
    return True

def run_tests():
    """Run the test suite."""
    print("Running tests...")
    if not run_command("python -m pytest tests/ -v"):
        print("Error: Tests failed")
        return False
    
    print("✓ Tests passed")
    return True

def check_code_quality():
    """Run code quality checks."""
    print("Running code quality checks...")
    
    # Check if black is available
    if run_command("black --version", check=False):
        print("Running black...")
        run_command("black --check --diff src/ tests/")
    
    # Check if isort is available
    if run_command("isort --version", check=False):
        print("Running isort...")
        run_command("isort --check-only --diff src/ tests/")
    
    # Check if flake8 is available
    if run_command("flake8 --version", check=False):
        print("Running flake8...")
        run_command("flake8 src/ tests/")
    
    print("✓ Code quality checks completed")
    return True

def setup_git_hooks():
    """Set up git hooks for pre-commit checks."""
    print("Setting up git hooks...")
    
    hooks_dir = Path(".git/hooks")
    if not hooks_dir.exists():
        print("Warning: .git directory not found. Skipping git hooks setup.")
        return True
    
    # Create pre-commit hook
    pre_commit_hook = hooks_dir / "pre-commit"
    hook_content = """#!/bin/bash
# Pre-commit hook for GASFIR

echo "Running pre-commit checks..."

# Run tests
python -m pytest tests/ -q
if [ $? -ne 0 ]; then
    echo "Tests failed. Commit aborted."
    exit 1
fi

# Run code formatting
black --check src/ tests/
if [ $? -ne 0 ]; then
    echo "Code formatting check failed. Run 'black src/ tests/' to fix."
    exit 1
fi

# Run import sorting check
isort --check-only src/ tests/
if [ $? -ne 0 ]; then
    echo "Import sorting check failed. Run 'isort src/ tests/' to fix."
    exit 1
fi

echo "Pre-commit checks passed!"
"""
    
    with open(pre_commit_hook, 'w') as f:
        f.write(hook_content)
    
    # Make hook executable
    os.chmod(pre_commit_hook, 0o755)
    
    print("✓ Git hooks set up")
    return True

def generate_documentation():
    """Generate initial documentation."""
    print("Generating documentation...")
    
    if run_command("python scripts/generate_docs.py"):
        print("✓ Documentation generated")
        return True
    else:
        print("Warning: Failed to generate documentation")
        return False

def main():
    """Main setup function."""
    print("Setting up GASFIR development environment...")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        sys.exit(1)
    
    # Check code quality
    check_code_quality()
    
    # Set up git hooks
    setup_git_hooks()
    
    # Generate documentation
    generate_documentation()
    
    print("\n" + "=" * 50)
    print("✓ Development environment setup complete!")
    print("\nNext steps:")
    print("1. Read the documentation: https://gasfir.readthedocs.io")
    print("2. Check out the contributing guide: docs/development/contributing.rst")
    print("3. Start coding! 🚀")
    print("\nUseful commands:")
    print("- Run tests: pytest tests/")
    print("- Format code: black src/ tests/")
    print("- Sort imports: isort src/ tests/")
    print("- Build docs: cd docs && make html")
    print("- Create release: python scripts/release.py patch")

if __name__ == "__main__":
    main() 