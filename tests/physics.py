"""Physics constants shared across test files.

All standard test pulses are built around hydrogen (Ip = 0.5 a.u.):

    Wavelength  : 10-photon resonance  (ω = Ip/10 → λ ≈ 911 nm)
    Intensities : indexed by Keldysh parameter
        γ = 0.25  →  deep-tunnel regime  (~1.4e15 W/cm²)
        γ = 1.0   →  tunnel/multiphoton border (~8.8e13 W/cm²)
        γ = 4.0   →  multiphoton regime  (~5.5e12 W/cm²)
    Duration    : 6 optical cycles
"""

from gasfir_jax import AtomicUnits

IP_H_AU: float = 0.5
"""Hydrogen ionization potential in atomic units."""

WL_10PH_NM: float = AtomicUnits.omega_au_to_wavelength_nm(IP_H_AU / 10)
"""Laser wavelength (nm) for 10-photon ionization of hydrogen (ω = Ip/10)."""

I_TUNNEL_Wcm2: float = AtomicUnits.intensity_for_keldysh(0.25, WL_10PH_NM, IP_H_AU)
"""Peak intensity (W/cm²) giving γ = 0.25 (deep-tunnel regime)."""

I_BORDER_Wcm2: float = AtomicUnits.intensity_for_keldysh(1.0, WL_10PH_NM, IP_H_AU)
"""Peak intensity (W/cm²) giving γ = 1.0 (tunnel/multiphoton border)."""

I_MULTI_Wcm2: float = AtomicUnits.intensity_for_keldysh(4.0, WL_10PH_NM, IP_H_AU)
"""Peak intensity (W/cm²) giving γ = 4.0 (multiphoton regime)."""

N_CYCLES: int = 1
"""Standard pulse duration in optical cycles (kept short for test speed)."""
