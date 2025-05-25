import pytest
import numpy as np
from gasfir import LaserField, AtomicUnits, create_pulse

@pytest.fixture
def basic_laser():
    """Create a basic laser field for testing."""
    laser = LaserField()
    laser.add_pulse(
        central_wavelength=800,  # 800 nm
        peak_intensity=1e14,     # W/cm^2
        CEP=0,                   # radians
        FWHM=30                  # fs
    )
    return laser

def test_laser_field_initialization():
    """Test LaserField initialization."""
    laser = LaserField()
    assert laser._pulses == []
    assert laser.cache_results == True
    assert laser._cached_t_for_A is None

def test_add_pulse():
    """Test adding a pulse to LaserField."""
    laser = LaserField()
    laser.add_pulse(800, 1e14, 0, 30)
    assert len(laser._pulses) == 1
    pulse = laser._pulses[0]
    assert len(pulse) == 6  # (w0, A0, CEP, tau, N, t0)

def test_get_central_wavelength(basic_laser):
    """Test getting central wavelength."""
    wavelengths = basic_laser.get_central_wavelength()
    assert len(wavelengths) == 1
    assert abs(wavelengths[0] - 800) < 1e-10

def test_vector_potential(basic_laser):
    """Test vector potential calculation."""
    t = np.linspace(-100, 100, 1000)
    A = basic_laser.Vector_potential(t)
    assert len(A) == len(t)
    assert isinstance(A, np.ndarray)
    assert A.dtype == np.float64

def test_electric_field(basic_laser):
    """Test electric field calculation."""
    t = np.linspace(-100, 100, 1000)
    E = basic_laser.Electric_Field(t)
    assert len(E) == len(t)
    assert isinstance(E, np.ndarray)
    assert E.dtype == np.float64

def test_get_time_interval(basic_laser):
    """Test getting time interval."""
    t_min, t_max = basic_laser.get_time_interval()
    assert t_min < t_max
    assert isinstance(t_min, float)
    assert isinstance(t_max, float)

def test_get_tgrid(basic_laser):
    """Test getting time grid."""
    grid = basic_laser.get_tgrid(npoint=1000)
    assert len(grid) == 1000
    assert isinstance(grid, np.ndarray)
    assert grid[0] < grid[-1]

def test_reset():
    """Test reset functionality."""
    laser = LaserField()
    laser.add_pulse(800, 1e14, 0, 30)
    laser.reset()
    assert laser._pulses == []
    assert laser._cached_t_for_A is None

def test_multiple_pulses():
    """Test adding multiple pulses."""
    laser = LaserField()
    laser.add_pulse(800, 1e14, 0, 30)
    laser.add_pulse(400, 1e13, np.pi/2, 20)
    assert len(laser._pulses) == 2

def test_caching(basic_laser):
    """Test caching functionality."""
    t = np.linspace(-100, 100, 1000)
    # First call should cache
    A1 = basic_laser.Vector_potential(t)
    assert basic_laser._cached_t_for_A is not None
    # Second call should use cache
    A2 = basic_laser.Vector_potential(t)
    assert np.array_equal(A1, A2)

def test_create_pulse_function():
    """Test the create_pulse helper function."""
    laser = create_pulse(600, 1e14, 0, 3)
    assert isinstance(laser, LaserField)
    assert len(laser._pulses) == 1

def test_atomic_units():
    """Test AtomicUnits class."""
    au = AtomicUnits()
    assert hasattr(au, 'meter')
    assert hasattr(au, 'second')
    assert hasattr(au, 'speed_of_light') 