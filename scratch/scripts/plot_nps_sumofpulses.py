"""Simulate NPS-like orthogonal pump-probe scan using SumOfPulses in SiO2.

Batches pump alone + 61 delay points of SumOfPulses into one precomputed batch,
comparing isotropic vs anisotropic mass tensors.
"""

import matplotlib.pyplot as plt
import numpy as np

from gasfir import (
    AtomicUnits,
    SumOfPulses,
    create_pulse,
    get_parameters,
    ionization_probability_batch,
    prepare_batch,
)

# 1. Experimental pulses in SiO2
# Strong ionizing pump along x [1, 0, 0]
pump = create_pulse(
    wavelength_nm=800.0,
    intensity_Wcm2=1.2e14,
    cep=0.0,
    fwhm_cycles=2.0,
    polarization=[1, 0, 0],
)
# Weak probe along y [0, 1, 0] (orthogonal polarization)
probe = create_pulse(
    wavelength_nm=800.0,
    intensity_Wcm2=2.0e12,
    cep=0.0,
    fwhm_cycles=2.0,
    polarization=[0, 1, 0],
)

# Delays spanning +/- 2.5 optical cycles (~ +/- 280 a.u. or +/- 6.7 fs)
delays_au = np.linspace(-220.0, 220.0, 61)
delays_fs = AtomicUnits.au_to_fs(delays_au)

# Batch: pump alone at index 0, followed by 61 delayed pump+probe combinations
pulses = [pump] + [SumOfPulses([pump, probe], delays=[0.0, tau]) for tau in delays_au]

# Parameters for SiO2
params = get_parameters("SiO2_TBmBJ").to_kernel_params()
m0 = params.m_eff  # 0.26 a.u.

# Define mass tensors:
# 1. Isotropic: mx = my = mz = 0.26
inv_m_iso = np.eye(3) / m0

# 2. Anisotropic: heavy transverse mass (my = 2*m0 = 0.52)
inv_m_heavy_y = np.diag([1.0 / m0, 1.0 / (2.0 * m0), 1.0 / m0])

# 3. Anisotropic: light transverse mass (my = 0.5*m0 = 0.13)
inv_m_light_y = np.diag([1.0 / m0, 2.0 / m0, 1.0 / m0])

print("Precomputing batch with isotropic mass...")
f_iso, g_iso = prepare_batch(pulses, dt=2.0, dT=0.25, inv_mass=inv_m_iso)
p_iso = ionization_probability_batch(f_iso, g_iso, params)
p_pump_iso = float(p_iso[0])
dp_iso = np.asarray(p_iso[1:]) - p_pump_iso

print("Precomputing batch with heavy transverse mass (my = 2 m0)...")
f_heavy, g_heavy = prepare_batch(pulses, dt=2.0, dT=0.25, inv_mass=inv_m_heavy_y)
p_heavy = ionization_probability_batch(f_heavy, g_heavy, params)
p_pump_heavy = float(p_heavy[0])
dp_heavy = np.asarray(p_heavy[1:]) - p_pump_heavy

print("Precomputing batch with light transverse mass (my = 0.5 m0)...")
f_light, g_light = prepare_batch(pulses, dt=2.0, dT=0.25, inv_mass=inv_m_light_y)
p_light = ionization_probability_batch(f_light, g_light, params)
p_pump_light = float(p_light[0])
dp_light = np.asarray(p_light[1:]) - p_pump_light

print(f"P(pump alone): {p_pump_iso:.6e}")
print(f"Max |Delta P| isotropic:       {np.max(np.abs(dp_iso)):.6e}")
print(f"Max |Delta P| heavy y (my=2m0): {np.max(np.abs(dp_heavy)):.6e}")
print(f"Max |Delta P| light y (my=m0/2): {np.max(np.abs(dp_light)):.6e}")

# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
plt.figure(figsize=(9, 5.5), dpi=150)

plt.plot(
    delays_fs,
    dp_iso * 1e3,
    "b-",
    linewidth=2.0,
    label=rf"Isotropic mass ($m_x = m_y = {m0:.2f}$)",
)
plt.plot(
    delays_fs,
    dp_heavy * 1e3,
    "r--",
    linewidth=2.0,
    label=rf"Heavy transverse ($m_y = 2m_x = {2*m0:.2f}$)",
)
plt.plot(
    delays_fs,
    dp_light * 1e3,
    "g-.",
    linewidth=2.0,
    label=rf"Light transverse ($m_y = m_x / 2 = {m0/2:.2f}$)",
)

plt.axhline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
plt.xlabel(r"Pump--probe delay $\tau$ [fs]", fontsize=12)
plt.ylabel(r"Differential ionization yield $\Delta P(\tau) \times 10^3$", fontsize=12)
plt.title(
    r"NPS-like Orthogonal Scan ($\mathbf{E}_{\mathrm{pump}} \parallel [1, 0, 0]$, "
    r"$\mathbf{E}_{\mathrm{probe}} \parallel [0, 1, 0]$) in $\mathrm{SiO}_2$",
    fontsize=13,
    pad=12,
)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(frameon=True, fontsize=10.5, loc="lower right")

plt.tight_layout()
out_path = "docs/_static/nps_sumofpulses_delta_p.png"
plt.savefig(out_path)
print(f"Saved figure to {out_path}")
