"""Atomic-unit conversions.

Every function here is used somewhere a wrong factor would be silently absorbed
into a fitted parameter, which is the worst place for one.  So each is checked
two ways: against a published physical value, and as a round trip.  A round trip
alone would pass a pair of mutually consistent errors.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir.atomic_data import (
    IONIZATION_POTENTIALS_EV,
    get_ionization_potential,
    get_polarizability,
    list_elements,
)
from gasfir.units import AtomicUnits as AU
from gasfir.units import OptCyc_au, optical_cycles_to_au

# --- round trips -----------------------------------------------------------


@pytest.mark.parametrize(
    "fwd,back,value",
    [
        (AU.au_to_nm, AU.nm_to_au, 1.0),
        (AU.nm_to_au, AU.au_to_nm, 800.0),
        (AU.au_to_m, AU.m_to_au, 1.0),
        (AU.m_to_au, AU.au_to_m, 1e-9),
        (AU.au_to_angstrom, AU.angstrom_to_au, 1.0),
        (AU.angstrom_to_au, AU.au_to_angstrom, 5.43),
        (AU.au_to_fs, AU.fs_to_au, 41.34),
        (AU.fs_to_au, AU.au_to_fs, 2.5),
        (AU.au_to_s, AU.s_to_au, 100.0),
        (AU.s_to_au, AU.au_to_s, 1e-15),
        (AU.au_to_eV, AU.eV_to_au, 0.5),
        (AU.eV_to_au, AU.au_to_eV, 27.211),
        (AU.au_to_joule, AU.joule_to_au, 1.0),
        (AU.joule_to_au, AU.au_to_joule, 1e-18),
        (AU.au_to_Vm, AU.Vm_to_au, 0.05),
        (AU.Vm_to_au, AU.au_to_Vm, 1e10),
        (AU.au_to_VA, AU.VA_to_au, 0.05),
        (AU.VA_to_au, AU.au_to_VA, 2.5),
        (AU.wavelength_nm_to_omega_au, AU.omega_au_to_wavelength_nm, 800.0),
        (AU.omega_au_to_wavelength_nm, AU.wavelength_nm_to_omega_au, 0.057),
        (AU.photon_energy_eV_to_omega_au, AU.omega_au_to_photon_energy_eV, 1.55),
        (AU.intensity_Wcm2_to_field_au, AU.field_au_to_intensity_Wcm2, 1e14),
        (AU.field_au_to_intensity_Wcm2, AU.intensity_Wcm2_to_field_au, 0.0534),
        (AU.intensity_Wcm2_to_au, AU.au_to_intensity_Wcm2, 1e14),
        (AU.au_to_intensity_Wcm2, AU.intensity_Wcm2_to_au, 0.00285),
    ],
)
def test_round_trip(fwd, back, value):
    assert float(back(fwd(value))) == pytest.approx(value, rel=1e-12)


# --- against published values ---------------------------------------------


def test_hartree_in_eV():
    """1 Hartree = 27.211 eV."""
    assert float(AU.au_to_eV(1.0)) == pytest.approx(27.211386, rel=1e-6)


def test_bohr_radius_in_nm():
    """a0 = 0.0529177 nm."""
    assert float(AU.au_to_nm(1.0)) == pytest.approx(0.0529177, rel=1e-5)


def test_atomic_time_unit_in_fs():
    """1 a.u. of time = 24.19 as."""
    assert float(AU.au_to_fs(1.0)) == pytest.approx(0.02418884, rel=1e-6)


def test_800nm_photon_energy():
    """800 nm is 1.55 eV, the number every ultrafast paper quotes."""
    omega = AU.wavelength_nm_to_omega_au(800.0)
    assert float(AU.omega_au_to_photon_energy_eV(omega)) == pytest.approx(
        1.5498, rel=1e-3
    )
    assert float(omega) == pytest.approx(0.05695, rel=1e-3)


def test_1e14_field_amplitude():
    """1e14 W/cm2 is 0.0534 a.u. = 2.745 V/Angstrom.

    Independently: E = sqrt(2I / (c eps0)) at 1e18 W/m^2 gives 2.745e10 V/m.
    """
    E0 = AU.intensity_Wcm2_to_field_au(1e14)
    assert float(E0) == pytest.approx(0.05338, rel=1e-3)
    assert float(AU.au_to_VA(E0)) == pytest.approx(2.745, rel=1e-3)


def test_field_scales_as_sqrt_intensity():
    a = AU.intensity_Wcm2_to_field_au(1e14)
    b = AU.intensity_Wcm2_to_field_au(4e14)
    assert float(b / a) == pytest.approx(2.0, rel=1e-12)


def test_omega_scales_inversely_with_wavelength():
    a = AU.wavelength_nm_to_omega_au(400.0)
    b = AU.wavelength_nm_to_omega_au(800.0)
    assert float(a / b) == pytest.approx(2.0, rel=1e-12)


# --- Keldysh helpers -------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 10.0])
def test_intensity_for_keldysh_inverts_the_definition(gamma):
    """gamma = omega sqrt(2 Ip) / E0, so the intensity it returns must give it
    back."""
    lam, Ip = 800.0, 0.5
    I = AU.intensity_for_keldysh(gamma, lam, Ip)
    omega = AU.wavelength_nm_to_omega_au(lam)
    E0 = AU.intensity_Wcm2_to_field_au(I)
    assert float(omega * np.sqrt(2 * Ip) / E0) == pytest.approx(gamma, rel=1e-10)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 3.0])
def test_wavelength_for_keldysh_inverts_the_definition(gamma):
    I, Ip = 1e14, 0.5
    lam = AU.wavelength_for_keldysh(gamma, I, Ip)
    omega = AU.wavelength_nm_to_omega_au(lam)
    E0 = AU.intensity_Wcm2_to_field_au(I)
    assert float(omega * np.sqrt(2 * Ip) / E0) == pytest.approx(gamma, rel=1e-10)


def test_hydrogen_at_800nm_1e14_is_near_gamma_one():
    """The canonical strong-field working point sits just above gamma = 1."""
    omega = AU.wavelength_nm_to_omega_au(800.0)
    E0 = AU.intensity_Wcm2_to_field_au(1e14)
    gamma = float(omega * np.sqrt(2 * 0.5) / E0)
    assert 1.0 < gamma < 1.15, gamma


# --- durations -------------------------------------------------------------


def test_optical_cycles_to_au_matches_the_period():
    """N cycles at wavelength L is N * 2pi/omega in atomic units."""
    lam, n = 800.0, 2.0
    omega = float(AU.wavelength_nm_to_omega_au(lam))
    assert float(optical_cycles_to_au(n, lam)) == pytest.approx(
        n * 2 * np.pi / omega, rel=1e-12
    )


def test_one_cycle_at_800nm_is_2p67_fs():
    """800 nm has a 2.67 fs period."""
    t = float(optical_cycles_to_au(1.0, 800.0))
    assert float(AU.au_to_fs(t)) == pytest.approx(2.6685, rel=1e-3)


def test_duration_scales_linearly_in_cycles_and_wavelength():
    assert float(optical_cycles_to_au(4.0, 800.0)) == pytest.approx(
        2.0 * float(optical_cycles_to_au(2.0, 800.0)), rel=1e-12
    )
    assert float(optical_cycles_to_au(2.0, 1600.0)) == pytest.approx(
        2.0 * float(optical_cycles_to_au(2.0, 800.0)), rel=1e-12
    )


# --- vectorisation ---------------------------------------------------------


def test_conversions_accept_arrays():
    """They are called on whole table columns, not just scalars."""
    lam = np.array([200.0, 800.0, 1200.0])
    omega = np.asarray(AU.wavelength_nm_to_omega_au(lam))
    assert omega.shape == (3,)
    assert np.all(np.diff(omega) < 0)  # shorter wavelength, higher omega
    back = np.asarray(AU.omega_au_to_wavelength_nm(omega))
    assert np.allclose(back, lam, rtol=1e-12)


# --- atomic ionization potential database ----------------------------------


def test_opt_cyc_au_alias():
    assert float(OptCyc_au(2.0, 800.0)) == float(optical_cycles_to_au(2.0, 800.0))


def test_list_elements_covers_all_118_elements():
    elems = list_elements()
    assert len(elems) == 118
    assert elems[0] == "H"
    assert elems[-1] == "Og"


@pytest.mark.parametrize(
    "query,expected_au",
    [
        ("H", 13.5984 / AU.eV),
        ("hydrogen", 13.5984 / AU.eV),
        ("Ar", 15.7596 / AU.eV),
        ("argon", 15.7596 / AU.eV),
        ("He", 24.5874 / AU.eV),
        ("helium", 24.5874 / AU.eV),
        ("SiO2_Ulmic", 0.347),
        ("SiO2", 8.960 / AU.eV),
        ("H_TDSE_diabatic", 0.5),
        ("Hydrogen", 0.5),  # alias -> H_diabatic
        ("H2_Hacc5", 15.439 / AU.eV),
    ],
)
def test_get_ionization_potential_resolves_symbols_names_and_parameter_sets(
    query, expected_au
):
    got = get_ionization_potential(query, unit="au")
    assert got is not None
    assert got == pytest.approx(expected_au, rel=1e-6)
    got_ev = get_ionization_potential(query, unit="eV")
    assert got_ev == pytest.approx(expected_au * AU.eV, rel=1e-6)


def test_get_ionization_potential_unknown_returns_none():
    assert get_ionization_potential("Unobtainium") is None
    assert get_ionization_potential("") is None


def test_every_nist_element_resolves():
    for sym, ev in IONIZATION_POTENTIALS_EV.items():
        assert get_ionization_potential(sym) == pytest.approx(ev / AU.eV, rel=1e-12)


def test_get_polarizability():
    assert get_polarizability("Ar") == pytest.approx(11.1)
    assert get_polarizability("argon") == pytest.approx(11.1)
    assert get_polarizability("Unknown") is None
