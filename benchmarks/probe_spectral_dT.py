"""Set dT from the pulse spectrum rather than from its nominal wavelength.

Two things here.

1. **Correction.**  Earlier probes reported max|dphi/dT| of 1300-6900 rad/a.u.
   Those used ``kernel_matrices``' returned phase, where invalid (out-of-range)
   entries are ``jnp.where(valid, phase, 0.0)``.  Differencing across that mask
   boundary compares a large phase against a zero, which is not a phase step at
   all.  Recomputed over valid entries only below.

2. **The real question.**  The T dependence enters through ``E(t +- T)`` and
   ``A(t +- T)``, so as a function of T the integrand inherits the field's own
   time dependence.  The step therefore has to resolve the highest frequency
   actually present, ``omega_max``, not the nominal carrier ``omega_0``.  For a
   cos^N pulse the spectrum broadens as the cycle count drops, so short pulses
   should need a finer dT than ``lambda`` alone implies.  The action carries
   ``A^2``, which doubles the relevant bandwidth again.

    PYTHONPATH=src python benchmarks/probe_spectral_dT.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

from gasfir_jax.datasets import build_dataset, pulses_from_table  # noqa: E402
from gasfir_jax.kernel import KernelParams, kernel_matrices  # noqa: E402
from gasfir_jax.units import AtomicUnits  # noqa: E402

CASES = [(200.0, 2.0), (400.0, 2.0), (800.0, 2.0), (990.0, 2.0),
         (800.0, 1.0), (800.0, 3.0), (800.0, 6.0)]
THRESH = 1e-4


def row_for(wavel, cycles):
    return pd.DataFrame([{"wavel": wavel, "intens": 1.0e14, "cep": 0.0,
                          "FWHM_OC": cycles, "Y": 1.0e-3}])


def spectrum(wavel, cycles, oversample=64):
    """|E(omega)| from the analytic A(t), on a grid fine enough not to alias."""
    row = row_for(wavel, cycles)
    p = pulses_from_table(row)[0]
    t0, t1 = p.time_interval()
    w0 = AtomicUnits.wavelength_nm_to_omega_au(wavel)
    dt = (2.0 * np.pi / w0) / oversample
    n = int(np.ceil((float(t1) - float(t0)) / dt))
    n = 1 << int(np.ceil(np.log2(n * 4)))            # zero-pad for resolution
    t = float(t0) + np.arange(n) * dt
    A = np.asarray(jax.vmap(p.vector_potential)(t))[:, 0]
    w = 2.0 * np.pi * np.fft.rfftfreq(n, d=dt)
    Aw = np.fft.rfft(A)
    Ew = np.abs(w * Aw)                               # E = -dA/dt
    return w, Ew / Ew.max(), w0


def omega_max(w, Ew_norm, thresh):
    """Highest omega whose amplitude still exceeds ``thresh`` of the peak."""
    above = np.nonzero(Ew_norm >= thresh)[0]
    return float(w[above[-1]]) if above.size else float("nan")


def true_phase_rate(wavel, cycles, dT=0.125):
    """max |dphi/dT| over *valid* entries only."""
    row = row_for(wavel, cycles)
    ds = build_dataset(row, dt=2.0, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    f = jax.tree.map(lambda x: x[0], ds.fields)
    _f0, phase = kernel_matrices(f, ds.grid, KernelParams(**d))
    ph = np.imag(np.asarray(phase))
    tp, tm, valid = ds.grid.indices()
    both = valid[1:] & valid[:-1]                     # step needs both ends valid
    T = np.asarray(ds.grid.T_grid)
    rate = np.abs(np.diff(ph, axis=0)) / np.diff(T)[:, None]
    masked = np.abs(np.diff(ph, axis=0)) / np.diff(T)[:, None]
    return float(rate[both].max()), float(masked.max())


def main() -> None:
    print(f"spectral threshold {THRESH:g} of peak |E(omega)|\n")
    print(f"{'pulse':>14s} {'omega_0':>9s} {'omega_max':>10s} {'ratio':>7s} "
          f"{'dT ~ 1/(20*wmax)':>17s} {'dT ~ lambda rule':>17s} "
          f"{'phase rate':>11s} {'(masked)':>10s}")
    print("-" * 104)

    ref = None
    for wavel, cycles in CASES:
        w, Ew, w0 = spectrum(wavel, cycles)
        wmax = omega_max(w, Ew, THRESH)
        dT_spec = 2.0 * np.pi / (20.0 * wmax)
        dT_lam = 0.125 * (wavel / 800.0)
        rate, rate_masked = true_phase_rate(wavel, cycles)
        if ref is None:
            ref = dT_spec
        print(f"{wavel:8.0f}nm {cycles:.0f}cyc {w0:9.5f} {wmax:10.5f} "
              f"{wmax/w0:7.2f} {dT_spec:17.5f} {dT_lam:17.5f} "
              f"{rate:11.2f} {rate_masked:10.1f}")

    print("\nfixed 800 nm, varying cycles -- what lambda-scaling cannot see:")
    base = None
    for cycles in (1.0, 2.0, 3.0, 6.0):
        w, Ew, w0 = spectrum(800.0, cycles)
        wmax = omega_max(w, Ew, THRESH)
        if base is None:
            base = wmax
        print(f"  {cycles:.0f} cycles: omega_max/omega_0 = {wmax/w0:5.2f}   "
              f"dT relative to 1-cycle = {base/wmax:5.2f}")


if __name__ == "__main__":
    main()
