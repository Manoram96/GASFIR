import pytest
import numpy as np
from gasfir import (
    IonProb, IonRate, QSProb, QSRate, 
    create_pulse, get_parameters, LaserField
)

@pytest.fixture
def setup_laser_and_params():
    """
    Fixture to create a laser pulse and parameters for the tests.
    """
    laser_field = create_pulse(
        wavel=600,  # 600 nm
        intens=1e14,  # 1e14 W/cm^2
        fwhmCyc=2,  # Full-width at half-maximum in optical cycles
        cep=0  # Carrier-envelope phase
    )
    
    # Example parameters for testing
    params = {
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
    return laser_field, params

def test_ion_prob_basic(setup_laser_and_params):
    """Test basic ionization probability calculation."""
    laser_field, params = setup_laser_and_params
    result = IonProb(laser_field=laser_field, param_dict=params)
    assert isinstance(result, float)
    assert 0 <= result <= 1

def test_ion_prob_with_options(setup_laser_and_params):
    """Test ionization probability with different options."""
    laser_field, params = setup_laser_and_params
    # Test with different dt and dT values
    result1 = IonProb(laser_field=laser_field, param_dict=params, dt=1.0, dT=0.200)
    result2 = IonProb(laser_field=laser_field, param_dict=params, dt=2.0, dT=0.25)
    assert isinstance(result1, float)
    assert isinstance(result2, float)
    
    
    # Test with filter threshold
    result3 = IonProb(laser_field=laser_field, param_dict=params, filterTreshold=0.01)
    assert isinstance(result3, float)
    
    # Test with return rates
    prob, (t_grid, rates) = IonProb(laser_field=laser_field, param_dict=params, ret_Rate=True)
    assert isinstance(prob, float)
    assert isinstance(t_grid, np.ndarray)
    assert isinstance(rates, np.ndarray)

def test_ion_rate_basic(setup_laser_and_params):
    """Test basic ionization rate calculation."""
    laser_field, params = setup_laser_and_params
    t_grid = laser_field.get_tGrid_dt(dt=1)
    rates = IonRate(t_grid=t_grid, laser_field=laser_field, param_dict=params)
    assert isinstance(rates, np.ndarray), "Rates should be a numpy array"
    assert len(rates) == len(t_grid), "Rates length should match t_grid length"

def test_ion_rate_no_tgrid(setup_laser_and_params):
    """Test ionization rate without providing t_grid."""
    laser_field, params = setup_laser_and_params
    t_grid, rates = IonRate(t_grid=None, laser_field=laser_field, param_dict=params)
    assert isinstance(t_grid, np.ndarray)
    assert isinstance(rates, np.ndarray)
    assert len(rates) == len(t_grid)

def test_ion_rate_irregular_grid(setup_laser_and_params):
    """Test ionization rate with irregular time grid."""
    laser_field, params = setup_laser_and_params
    t_grid = np.array([-10, -5.5, 0, 3.7, 8.2, 15])
    rates = IonRate(t_grid=t_grid, laser_field=laser_field, param_dict=params)
    assert isinstance(rates, np.ndarray)
    assert len(rates) == len(t_grid)

def test_qs_prob_basic(setup_laser_and_params):
    """Test basic quasi-static probability calculation."""
    laser_field, params = setup_laser_and_params
    result = QSProb(laser_field=laser_field, param_dict=params)
    assert isinstance(result, float)
    assert 0 <= result <= 1

def test_qs_rate_basic(setup_laser_and_params):
    """Test basic quasi-static rate calculation."""
    laser_field, params = setup_laser_and_params
    t_grid = laser_field.get_tGrid_dt(dt=1)
    rates = QSRate(t_grid, laser_field=laser_field, param_dict=params)
    assert isinstance(rates, np.ndarray)
    assert len(rates) == len(t_grid)
    assert np.all(rates >= 0)  # Rates should be non-negative

def test_different_kernel_types(setup_laser_and_params):
    """Test different kernel types."""
    laser_field, params = setup_laser_and_params
    
    # Test GASFIR kernel
    result1 = IonProb(laser_field=laser_field, param_dict=params, kernel_type="GASFIR")
    assert isinstance(result1, float)
    
    # Test exact SFA kernel
    result2 = IonProb(laser_field=laser_field, param_dict=params, kernel_type="exact_SFA")
    assert isinstance(result2, float)

def test_edge_cases(setup_laser_and_params):
    """Test edge cases and potential error conditions."""
    laser_field, params = setup_laser_and_params
    
    # Test with zero intensity pulse
    zero_laser = create_pulse(600, 0, 0, 2)
    result = IonProb(laser_field=zero_laser, param_dict=params)
    assert result == 0
    
    # Test with very short pulse
    short_laser = create_pulse(600, 1e14, 0, 0.1)
    result = IonProb(laser_field=short_laser, param_dict=params)
    assert isinstance(result, float)
    
    # Test with very long pulse
    long_laser = create_pulse(600, 1e14, 0, 10)
    result = IonProb(laser_field=long_laser, param_dict=params)
    assert isinstance(result, float)

@pytest.mark.parametrize("wavelength", [200, 400, 800, 1600])
def test_different_wavelengths(setup_laser_and_params, wavelength):
    """Test calculations with different wavelengths."""
    _, params = setup_laser_and_params
    laser = create_pulse(wavelength, 1e14, 0, 2)
    result = IonProb(laser_field=laser, param_dict=params)
    assert isinstance(result, float)
    assert 0 <= result <= 1

@pytest.mark.parametrize("intensity", [1e13, 1e14, 1e15])
def test_different_intensities(setup_laser_and_params, intensity):
    """Test calculations with different intensities."""
    _, params = setup_laser_and_params
    laser = create_pulse(600, intensity, 0, 2)
    result = IonProb(laser_field=laser, param_dict=params)
    assert isinstance(result, float)
    assert 0 <= result <= 1