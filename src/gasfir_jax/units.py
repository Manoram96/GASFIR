"""Atomic-unit constants and conversions.

Ported unchanged (values and semantics) from the legacy ``gasfir.utils``.  The
functions are plain arithmetic and work on Python floats, NumPy arrays and JAX
tracers alike, so they are safe inside ``jit``.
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
        return x * AtomicUnits.nm

    @staticmethod
    def nm_to_au(x):
        return x / AtomicUnits.nm

    # --- time ---
    @staticmethod
    def au_to_fs(x):
        return x * AtomicUnits.fs

    @staticmethod
    def fs_to_au(x):
        return x / AtomicUnits.fs

    # --- energy ---
    @staticmethod
    def au_to_eV(x):
        return x * AtomicUnits.eV

    @staticmethod
    def eV_to_au(x):
        return x / AtomicUnits.eV

    # --- field ---
    @staticmethod
    def au_to_VA(x):
        return x * AtomicUnits.Volts_per_Angstrom

    @staticmethod
    def VA_to_au(x):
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
        return field_au**2 / (AtomicUnits.PW_per_cm2_au * 1e-15)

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
