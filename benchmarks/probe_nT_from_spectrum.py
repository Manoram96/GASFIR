"""Specify n_T, derive dT -- and scale it by the spectral edge, not nominal lambda.

Proposal: ``dT = a1_injection / n_T`` with ``n_T`` chosen from ``sqrt(lambda_eff)``,
where ``lambda_eff = 2*pi*c/omega_max`` is the shortest wavelength still carrying
significant spectral weight.  n_T is then the integer under direct control and
dT is whatever it needs to be -- which ``exact_window=True`` now permits.

Two things must hold:

  1. exponent: dT_required ~ lambda^0.5.  Already measured at +0.409 over
     200-1200 nm (``probe_dT_wavelength_scaling.py``).
  2. variable: lambda_eff must beat nominal lambda.  These are proportional at
     fixed cycle count (omega_max/omega_0 = 1.53 for every 2-cycle pulse), so
     they differ *only* when the cycle count varies.  That is what this tests:
     at fixed 800 nm, does dT_required track 1/sqrt(omega_max)?

    PYTHONPATH=src python benchmarks/probe_nT_from_spectrum.py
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
from probe_spectral_dT import omega_max, spectrum  # noqa: E402

from gasfir_jax.datasets import build_dataset, pulses_from_table  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

LADDER = (0.5, 0.25, 0.125, 0.0625)
REF_DT = 0.03125
TARGET = 1e-3
THRESH = 1e-4
WAVEL = 800.0
CYCLE_SET = (1.0, 2.0, 3.0, 6.0)


def params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def row_for(wavel, cycles):
    return pd.DataFrame([{"wavel": wavel, "intens": 1.0e14, "cep": 0.0,
                          "FWHM_OC": cycles, "Y": 1.0e-3}])


def prob(row, dT):
    ds = build_dataset(row, dt=2.0, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    P = ionization_probability_batch(ds.fields, ds.grid, params(), chunk_size=1)
    return float(np.asarray(jax.block_until_ready(P))[0])


def required_dT(row):
    ref = prob(row, REF_DT)
    errs = [abs(prob(row, d) - ref) / abs(ref) for d in LADDER]
    p, logC = np.polyfit(np.log(LADDER), np.log(errs), 1)
    return p, float(np.exp((np.log(TARGET) - logC) / p))


def main() -> None:
    print(f"{WAVEL:.0f} nm, fixed intensity, varying cycle count")
    print("nominal lambda is identical for every row, so any trend in "
          "dT_required\nis something only the spectrum can see.\n")
    print(f"  {'cycles':>6s} {'a1':>8s} {'w_max/w_0':>10s} {'lam_eff':>8s} "
          f"{'order':>6s} {'dT req':>8s} {'pred 1/sqrt(w_max)':>19s} "
          f"{'pred const':>11s}")
    print("  " + "-" * 88)

    rows = []
    for c in CYCLE_SET:
        row = row_for(WAVEL, c)
        w, Ew, w0 = spectrum(WAVEL, c)
        wmax = omega_max(w, Ew, THRESH)
        p = pulses_from_table(row)[0]
        t0, t1 = p.time_interval()
        a1 = max(abs(float(t0)), abs(float(t1)))
        order, dreq = required_dT(row)
        rows.append((c, a1, wmax, w0, order, dreq))

    ref_c, _a, ref_wmax, _w0, _o, ref_d = rows[1]     # calibrate on 2-cycle
    for c, a1, wmax, w0, order, dreq in rows:
        pred_spec = ref_d * np.sqrt(ref_wmax / wmax)
        lam_eff = WAVEL * w0 / wmax
        print(f"  {c:6.0f} {a1:8.1f} {wmax/w0:10.2f} {lam_eff:8.1f} "
              f"{order:6.2f} {dreq:8.4f} {pred_spec:19.4f} {ref_d:11.4f}")

    d = np.array([r[5] for r in rows])
    wm = np.array([r[2] for r in rows])
    spec_err = np.abs(d - ref_d * np.sqrt(ref_wmax / wm)).max() / d.mean()
    const_err = np.abs(d - ref_d).max() / d.mean()
    print(f"\n  spread in dT_required over 1-6 cycles: "
          f"{d.min():.4f}-{d.max():.4f} ({d.max()/d.min():.2f}x)")
    print(f"  max deviation, spectral model : {spec_err*100:5.1f}%")
    print(f"  max deviation, constant model : {const_err*100:5.1f}%")
    print("\n  => " + ("spectral edge is the better variable"
                       if spec_err < const_err else
                       "nominal lambda (constant across cycles) is sufficient"))

    print(f"\n  implied n_T = a1/dT at the {TARGET:g} target:")
    for c, a1, wmax, w0, order, dreq in rows:
        print(f"    {c:.0f} cycles: dT {dreq:.4f} -> n_T {a1/dreq:7.0f}")


if __name__ == "__main__":
    main()
