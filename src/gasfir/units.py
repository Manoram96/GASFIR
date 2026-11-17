"""Atomic-unit constants and conversions.

Ported unchanged (values and semantics) from the v1 ``gasfir.utils``.  The
functions are plain arithmetic and work on Python floats, NumPy arrays and JAX
tracers (the placeholders JAX uses while compiling) alike, so they are safe
inside ``jit``.
"""

from __future__ import annotations

import jax.numpy as jnp


class AtomicUnits:
    """One atomic unit of a quantity, expressed in practical/SI units."""

    meter: float = 5.2917720859e-11  # 1 a.u. length -> m (Bohr radius)
    nm: float = 5.2917721e-2  # 1 a.u. length -> nm
    angstrom: float = 5.2917721e-1  # 1 a.u. length -> A
    second: float = 2.418884328e-17  # 1 a.u. time   -> s
    fs: float = 2.418884328e-2  # 1 a.u. time   -> fs
    Joule: float = 4.359743935e-18  # 1 a.u. energy -> J (Hartree)
    eV: float = 27.21138383  # 1 a.u. energy -> eV
    Volts_per_meter: float = 5.142206313e11
    Volts_per_Angstrom: float = 51.42206313
    speed_of_light: float = 137.035999  # c in a.u. (= 1/alpha)
    Coulomb: float = 1.60217646e-19
    PW_per_cm2_au: float = 0.02849451308  # 1 PW/cm^2 in a.u. of intensity

    # --- length ---
    @staticmethod
    def au_to_nm(x):
        """Convert length from atomic units to nanometres."""
        return x * AtomicUnits.nm

    @staticmethod
    def nm_to_au(x):
        """Convert length from nanometres to atomic units."""
        return x / AtomicUnits.nm

    @staticmethod
    def au_to_m(x):
        """Convert length from atomic units to metres."""
        return x * AtomicUnits.meter

    @staticmethod
    def m_to_au(x):
        """Convert length from metres to atomic units."""
        return x / AtomicUnits.meter

    @staticmethod
    def au_to_angstrom(x):
        """Convert length from atomic units to angstroms."""
        return x * AtomicUnits.angstrom

    @staticmethod
    def angstrom_to_au(x):
        """Convert length from angstroms to atomic units."""
        return x / AtomicUnits.angstrom

    # --- time ---
    @staticmethod
    def au_to_fs(x):
        """Convert time from atomic units to femtoseconds."""
        return x * AtomicUnits.fs

    @staticmethod
    def fs_to_au(x):
        """Convert time from femtoseconds to atomic units."""
        return x / AtomicUnits.fs

    @staticmethod
    def au_to_s(x):
        """Convert time from atomic units to seconds."""
        return x * AtomicUnits.second

    @staticmethod
    def s_to_au(x):
        """Convert time from seconds to atomic units."""
        return x / AtomicUnits.second

    # --- energy ---
    @staticmethod
    def au_to_eV(x):
        """Convert energy from atomic units (Hartree) to electronvolts."""
        return x * AtomicUnits.eV

    @staticmethod
    def eV_to_au(x):
        """Convert energy from electronvolts to atomic units (Hartree)."""
        return x / AtomicUnits.eV

    @staticmethod
    def au_to_joule(x):
        """Convert energy from atomic units (Hartree) to joules."""
        return x * AtomicUnits.Joule

    @staticmethod
    def joule_to_au(x):
        """Convert energy from joules to atomic units (Hartree)."""
        return x / AtomicUnits.Joule

    # --- field ---
    @staticmethod
    def au_to_Vm(x):
        """Convert electric field from atomic units to V/m."""
        return x * AtomicUnits.Volts_per_meter

    @staticmethod
    def Vm_to_au(x):
        """Convert electric field from V/m to atomic units."""
        return x / AtomicUnits.Volts_per_meter

    @staticmethod
    def au_to_VA(x):
        """Convert electric field from atomic units to V/angstrom."""
        return x * AtomicUnits.Volts_per_Angstrom

    @staticmethod
    def VA_to_au(x):
        """Convert electric field from V/angstrom to atomic units."""
        return x / AtomicUnits.Volts_per_Angstrom

    # --- frequency / wavelength ---
    @staticmethod
    def wavelength_nm_to_omega_au(wavelength_nm):
        """Angular frequency (a.u.) of light with the given vacuum wavelength."""
        return (
            2.0 * jnp.pi * AtomicUnits.speed_of_light / (wavelength_nm / AtomicUnits.nm)
        )

    @staticmethod
    def omega_au_to_wavelength_nm(omega_au):
        return 2.0 * jnp.pi * AtomicUnits.speed_of_light * AtomicUnits.nm / omega_au

    @staticmethod
    def photon_energy_eV_to_omega_au(x):
        return x / AtomicUnits.eV

    @staticmethod
    def omega_au_to_photon_energy_eV(x):
        return x * AtomicUnits.eV

    # --- intensity <-> field amplitude ---
    @staticmethod
    def intensity_Wcm2_to_field_au(intensity_Wcm2):
        """Peak field amplitude (a.u.) for a given peak intensity in W/cm^2."""
        return jnp.sqrt(intensity_Wcm2 * AtomicUnits.PW_per_cm2_au * 1e-15)

    @staticmethod
    def field_au_to_intensity_Wcm2(field_au):
        """Peak laser intensity (W/cm^2) for a given peak field amplitude (a.u.)."""
        return field_au**2 / (AtomicUnits.PW_per_cm2_au * 1e-15)

    @staticmethod
    def intensity_Wcm2_to_au(intensity_Wcm2):
        """Convert laser intensity from W/cm^2 to atomic units of intensity."""
        return intensity_Wcm2 * AtomicUnits.PW_per_cm2_au * 1e-15

    @staticmethod
    def au_to_intensity_Wcm2(intensity_au):
        """Convert laser intensity from atomic units of intensity to W/cm^2."""
        return intensity_au / (AtomicUnits.PW_per_cm2_au * 1e-15)

    # --- Keldysh helpers ---
    @staticmethod
    def intensity_for_keldysh(gamma, wavelength_nm, Ip_au):
        """Peak intensity (W/cm^2) giving the requested Keldysh parameter."""
        omega = AtomicUnits.wavelength_nm_to_omega_au(wavelength_nm)
        E0 = omega * jnp.sqrt(2.0 * Ip_au) / gamma
        return AtomicUnits.field_au_to_intensity_Wcm2(E0)

    @staticmethod
    def wavelength_for_keldysh(gamma, intensity_Wcm2, Ip_au):
        E0 = AtomicUnits.intensity_Wcm2_to_field_au(intensity_Wcm2)
        omega = gamma * E0 / jnp.sqrt(2.0 * Ip_au)
        return AtomicUnits.omega_au_to_wavelength_nm(omega)


def optical_cycles_to_au(n_cycles: float, wavelength_nm: float):
    """Convert a duration in optical cycles to atomic units of time."""
    return (
        n_cycles * 2.0 * jnp.pi / AtomicUnits.wavelength_nm_to_omega_au(wavelength_nm)
    )


#: Alias retained for compatibility with GASFIR v1 scripts.
OptCyc_au = optical_cycles_to_au
