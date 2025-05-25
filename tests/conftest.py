"""Shared fixtures for GASFIR tests."""

import pytest
import numpy as np
from gasfir import LaserField, create_pulse

@pytest.fixture(scope="session")
def standard_laser():
    """Create a standard laser field for testing."""
    return create_pulse(
        wavel=800,  # 800 nm
        intens=1e14,  # 1e14 W/cm^2
        fwhmCyc=3,  # Full-width at half-maximum in optical cycles
        cep=0  # Carrier-envelope phase
    )

@pytest.fixture(scope="session")
def standard_params():
    """Create standard parameters for testing."""
    return {
        'E_g': 0.5,      # Ionization potential
        'αPol': 0.0,     # Polarizability
        'tau': 1.0,      # Time constant
        'e1': 1.0,       # Exponential decay factor 1
        'e2': 0.0,       # Exponential decay factor 2
        't0': 1.0,       # Normalization factor
        't1': 1.0,       # Multiplier of xi1
        't2': 1.0,       # Multiplier of xi2
        't3': 1.0,       # Power of denominator
        't4': 1.0,       # Power of xi1 term
        't5': 1.0,       # Power of xi2 term
        'div_p': 2**-4,  # Momentum grid division
        'div_theta': 1   # Angle grid division
    }

@pytest.fixture(scope="session")
def time_grid():
    """Create a standard time grid for testing."""
    return np.linspace(-100, 100, 1000)

@pytest.fixture(scope="session")
def multi_pulse_laser():
    """Create a laser field with multiple pulses for testing."""
    laser = LaserField()
    laser.add_pulse(800, 1e14, 0, 30)
    laser.add_pulse(400, 5e13, np.pi/2, 20)
    return laser

@pytest.fixture(scope="session")
def zero_laser():
    """Create a laser field with zero intensity for testing edge cases."""
    return create_pulse(800, 0, 0, 3)

@pytest.fixture(scope="session")
def short_laser():
    """Create a very short laser pulse for testing edge cases."""
    return create_pulse(800, 1e14, 0, 0.1)

@pytest.fixture(scope="session")
def long_laser():
    """Create a very long laser pulse for testing edge cases."""
    return create_pulse(800, 1e14, 0, 100) 