import pytest
from gasfir import IonProb, IonRate, QSProb, QSRate, create_pulse, get_medium_parameters

@pytest.fixture
def setup_laser_and_gas():
    """
    Fixture to create a laser pulse and gas name for the tests.
    """
    laser_field = create_pulse(
        wavel=600,  # 600 nm in meters
        intens=1e14,  # 1e14 W/cm^2
        fwhmCyc=2,  # Full-width at half-maximum in optical cycles
        cep=0  # Carrier-envelope phase
    )
    medium_name = "hydrogen_SFA"  # Hydrogen gas
    return laser_field, medium_name


def test_ion_prob(setup_laser_and_gas):
    """
    Test the ionization probability.
    """
    laser_field, medium_name = setup_laser_and_gas
    result = IonProb(medium_name, laser_field)
    assert isinstance(result, float), "IonProb should return a float"
    assert result >= 0, "IonProb should be non-negative"
    assert result <= 1, "IonProb should not exceed 1"


def test_ion_rate(setup_laser_and_gas):
    """
    Test the ionization rate.
    """
    laser_field, medium_name = setup_laser_and_gas
    t_grid= laser_field.get_tGrid_dt(dt=1)
    result = IonRate(t_grid=t_grid, laser_field=laser_field, medium_name=medium_name, dT=0.25)

def test_ion_rate_no_tGrid(setup_laser_and_gas):
    """
    Test the ionization rate.
    """
    laser_field, medium_name = setup_laser_and_gas
    t_grid= laser_field.get_tGrid_dt(dt=1)
    result = IonRate(t_grid=t_grid, laser_field=laser_field, medium_name=medium_name, dT=0.25)

def test_ion_rate_no_jagged_tGrid(setup_laser_and_gas):
    """
    Test the ionization rate.
    """
    laser_field, medium_name = setup_laser_and_gas
    t_grid= laser_field.get_tGrid_dt(dt=1.015)
    result = IonRate(t_grid=t_grid, laser_field=laser_field, medium_name=medium_name, dT=0.25)


def test_qs_prob(setup_laser_and_gas):
    """
    Test the quasi-static ionization probability.
    """
    laser_field, medium_name = setup_laser_and_gas
    result = QSProb(medium_name, laser_field)
    assert isinstance(result, float), "QSProb should return a float"
    assert result >= 0, "QSProb should be non-negative"
    assert result <= 1, "QSProb should not exceed 1"