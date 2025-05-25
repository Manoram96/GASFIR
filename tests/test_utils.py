import pytest
import numpy as np
from gasfir.field_functions import (
    soft_window,
    find_zero_crossings,
    find_extrema_positions,
    fwhmOC_to_fwhmAU,
    get_momentum_grid,
    meshgrid
)
from gasfir import create_pulse

def test_soft_window():
    """Test soft window function."""
    x = np.linspace(-10, 10, 1000)
    window = soft_window(x, -5, 5)
    assert len(window) == len(x)
    assert np.all(window >= 0)
    assert np.all(window <= 1)
    # Test window values at boundaries
    assert np.allclose(window[x < -5], 1)
    assert np.allclose(window[x > 5], 0)

def test_find_zero_crossings():
    """Test finding zero crossings."""
    x = np.linspace(-10, 10, 1000)
    y = np.sin(x)
    zeros = find_zero_crossings(x, y)
    # Sin function should have zeros at multiples of pi
    expected_zeros = np.array([k * np.pi for k in range(-3, 4)])
    assert np.allclose(zeros, expected_zeros, rtol=1e-2)

def test_find_extrema_positions():
    """Test finding extrema positions."""
    x = np.linspace(-10, 10, 1000)
    y = np.sin(x)
    extrema = find_extrema_positions(x, y)
    # Sin function should have extrema at pi/2 + k*pi
    expected_extrema = np.array([-2.5, -0.5, 1.5]) * np.pi
    assert np.allclose(extrema, expected_extrema, rtol=1e-2)

def test_fwhmOC_to_fwhmAU():
    """Test conversion from optical cycles to atomic units."""
    # Test with different wavelengths
    assert fwhmOC_to_fwhmAU(1, 800) > 0
    assert fwhmOC_to_fwhmAU(2, 400) > 0
    # Test proportionality
    ratio = fwhmOC_to_fwhmAU(2, 800) / fwhmOC_to_fwhmAU(1, 800)
    assert np.isclose(ratio, 2)

def test_get_momentum_grid():
    """Test momentum grid generation."""
    laser = create_pulse(800, 1e14, 0, 3)
    p_grid, theta_grid, window = get_momentum_grid(2**-4, 1, laser, Ip=0.5)
    
    assert isinstance(p_grid, np.ndarray)
    assert isinstance(theta_grid, np.ndarray)
    assert isinstance(window, np.ndarray)
    assert len(window) == len(p_grid)
    assert np.all(theta_grid >= 0)
    assert np.all(theta_grid <= np.pi)
    assert np.all(p_grid >= 0)
    assert np.all(window >= 0)
    assert np.all(window <= 1)

def test_meshgrid():
    """Test meshgrid function."""
    x = np.array([1, 2, 3])
    y = np.array([4, 5, 6, 7])
    xx, yy = meshgrid(x, y)
    
    assert xx.shape == (3, 4)
    assert yy.shape == (3, 4)
    assert np.all(xx[0, :] == x[0])
    assert np.all(yy[:, 0] == y[0])

@pytest.mark.parametrize("x_begin,x_end", [
    (-5, 5),
    (5, -5),
    (0, 1),
    (-1, 0)
])
def test_soft_window_different_ranges(x_begin, x_end):
    """Test soft window function with different ranges."""
    x = np.linspace(-10, 10, 1000)
    window = soft_window(x, x_begin, x_end)
    assert len(window) == len(x)
    assert np.all(window >= 0)
    assert np.all(window <= 1)

def test_momentum_grid_edge_cases():
    """Test momentum grid generation with edge cases."""
    laser = create_pulse(800, 1e14, 0, 3)
    
    # Test with very small div_p
    p_grid1, _, _ = get_momentum_grid(2**-8, 1, laser, Ip=0.5)
    
    # Test with very large div_p
    p_grid2, _, _ = get_momentum_grid(2**-2, 1, laser, Ip=0.5)
    
    assert len(p_grid1) > len(p_grid2)  # Finer grid should have more points

def test_zero_crossings_edge_cases():
    """Test zero crossings function with edge cases."""
    x = np.array([0, 1, 2, 3, 4])
    
    # Test with all zeros
    y1 = np.zeros_like(x)
    zeros1 = find_zero_crossings(x, y1)
    assert len(zeros1) > 0
    
    # Test with no zero crossings
    y2 = np.ones_like(x)
    zeros2 = find_zero_crossings(x, y2)
    assert len(zeros2) == 0
    
    # Test with single zero crossing
    y3 = np.array([-1, -0.5, 0, 0.5, 1])
    zeros3 = find_zero_crossings(x, y3)
    assert len(zeros3) == 1 