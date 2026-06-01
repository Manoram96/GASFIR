#!/usr/bin/env python3
"""
Script to install the latest development version of GASFIR from TestPyPI.

This script helps users install the most recent development version
for testing and feedback purposes.
"""

import subprocess
import sys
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

def install_from_testpypi():
    """Install the latest version from TestPyPI."""
    print("Installing latest development version from TestPyPI...")
    
    # Install from TestPyPI
    cmd = "pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ gasfir"
    
    if run_command(cmd):
        print("✓ Successfully installed from TestPyPI")
        return True
    else:
        print("✗ Failed to install from TestPyPI")
        return False

def install_with_deps():
    """Install with development dependencies from TestPyPI."""
    print("Installing latest development version with dependencies from TestPyPI...")
    
    # Install from TestPyPI with dev dependencies
    cmd = "pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ gasfir[dev,docs]"
    
    if run_command(cmd):
        print("✓ Successfully installed with dependencies from TestPyPI")
        return True
    else:
        print("✗ Failed to install with dependencies from TestPyPI")
        return False

def verify_installation():
    """Verify the installation."""
    print("Verifying installation...")
    
    try:
        import gasfir
        print(f"✓ GASFIR version {gasfir.__version__} installed successfully")
        
        # Test basic functionality
        from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability
        
        laser = create_pulse(800, 1e14, 0, 30)
        params = get_parameters("Hydrogen_SFA")
        prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
        
        print(f"✓ Basic functionality test passed: ionization probability = {prob:.6f}")
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False

def main():
    """Main function."""
    print("GASFIR Development Version Installer")
    print("=" * 40)
    print("This script installs the latest development version from TestPyPI.")
    print("Use this for testing new features and providing feedback.")
    print()
    
    # Check if user wants dev dependencies
    response = input("Install with development dependencies? (y/N): ")
    install_dev = response.lower() == 'y'
    
    # Install
    if install_dev:
        success = install_with_deps()
    else:
        success = install_from_testpypi()
    
    if success:
        # Verify installation
        if verify_installation():
            print("\n" + "=" * 40)
            print("✓ Installation completed successfully!")
            print("\nYou can now use the latest development version of GASFIR.")
            print("For production use, install from PyPI: pip install gasfir")
            print("\nTo report issues or provide feedback:")
            print("- Create an issue on GitLab: https://gitlab.mpcdf.mpg.de/gaf/gasfir/issues")
            print("- Email: manoram.agarwal@mpq.mpg.de")
        else:
            print("\n✗ Installation verification failed.")
            sys.exit(1)
    else:
        print("\n✗ Installation failed.")
        sys.exit(1)

if __name__ == "__main__":
    main() 