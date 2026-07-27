"""TIPTOE demo: can the delay-scan trace reconstruct the weak probe's E-field?

Strong 850 nm pump (1e14 W/cm^2) + weak 400 nm probe (1e9 W/cm^2), both
single-cycle.  We scan the pump-probe delay tau, compute the total ionization
probability at each delay with the H_diabatic kernel, and subtract the
pump-only yield:

    S(tau) = P(pump + probe@tau) - P(pump alone)

To first order in the weak probe this differential signal tracks the probe's
electric field sampled at the ionization gate, i.e. it should resemble
E_probe(tau) (possibly mirrored in tau and scaled).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters
from gasfir.pulse import TIPTOE

OUT = _REPO / "scratch" / "tiptoe_demo"
OUT.mkdir(parents=True, exist_ok=True)

params = get_parameters("H_diabatic")

# single-cycle pulses (fwhmCyc = 1)
pump = create_pulse(850, 1e14, 0, 1)   # strong pump
probe = create_pulse(400, 1e9, 0, 1)   # weak probe (field ~ sqrt(1e9/1e14) of pump)

scanner = TIPTOE(pump, probe)
delays = scanner.return_delay_array(oversample=8)
print(f"Scanning {len(delays)} delays from {delays.min():.1f} to {delays.max():.1f} a.u.", flush=True)

# pump-only reference yield
P_pump = get_diabatic_ionization_probability(pulse=pump, param_dict=params)
print(f"Pump-only P = {P_pump:.6e}", flush=True)

# delay scan
S = np.empty(len(delays))
for i, tau in enumerate(delays):
    P_tot = get_diabatic_ionization_probability(
        pulse=scanner.at_delay(tau), param_dict=params
    )
    S[i] = P_tot - P_pump
    if i % 20 == 0:
        print(f"  {i+1}/{len(delays)}  tau={tau:7.2f}  S={S[i]:+.3e}", flush=True)

# probe E-field sampled at the delay grid (and its mirror)
E_probe = probe.get_electric_field(delays)
E_probe_mirror = probe.get_electric_field(-delays)


def _norm(x):
    x = x - np.mean(x)
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


Sn = _norm(S)
corr = np.corrcoef(_norm(S), _norm(E_probe))[0, 1]
corr_mirror = np.corrcoef(_norm(S), _norm(E_probe_mirror))[0, 1]
print(f"\nPearson corr  S(tau) vs E_probe(tau)  = {corr:+.3f}")
print(f"Pearson corr  S(tau) vs E_probe(-tau) = {corr_mirror:+.3f}")
best = E_probe if abs(corr) >= abs(corr_mirror) else E_probe_mirror
best_lbl = "E_probe(tau)" if abs(corr) >= abs(corr_mirror) else "E_probe(-tau)"
best_corr = corr if abs(corr) >= abs(corr_mirror) else corr_mirror
# flip sign of overlay to match S for visual comparison
overlay = _norm(best) * np.sign(best_corr)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(delays, Sn, "o-", ms=3, lw=1, color="tab:blue",
        label="TIPTOE trace  S(τ) (normalised)")
ax.plot(delays, overlay, "-", lw=2, color="tab:red", alpha=0.7,
        label=f"{best_lbl}, sign-matched  (r={best_corr:+.2f})")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("pump–probe delay τ (a.u.)")
ax.set_ylabel("normalised signal")
ax.set_title("TIPTOE: differential ionization vs weak-probe E-field\n"
             "850 nm pump (1e14) + 400 nm probe (1e9), single-cycle, H_diabatic")
ax.legend()
fig.tight_layout()
png = OUT / "tiptoe_trace_vs_probe.png"
fig.savefig(png, dpi=130)
plt.close(fig)
print(f"\nSaved: {png}")
