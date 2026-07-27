"""Is dT ~ 0.125 a kernel constant, or does it scale with wavelength?

Earlier evidence for "constant" came from pulses sampled out of the Argon
table, whose intensities differ pulse to pulse -- so wavelength and intensity
were confounded.  This holds intensity, cycle count and CEP fixed and varies
only lambda, then measures the *required* dT for a fixed accuracy target
instead of eyeballing errors at one dT.

Method per wavelength: relative error vs a converged reference over a dT
ladder, fit ``err = C * dT^p``, and solve for the dT meeting the target.  If
dT_required is flat in lambda it is a kernel constant; if it tracks lambda (or
sqrt(lambda)) it is not.

Reported at fixed intensity (physical scan: gamma ~ 1/lambda, so longer waves
are deeper in tunnelling) and at fixed Keldysh gamma (intensity ~ 1/lambda^2),
which separates wavelength itself from the ionization regime.

    PYTHONPATH=src python benchmarks/probe_dT_wavelength_scaling.py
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

from gasfir_jax.datasets import build_dataset  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402
from gasfir_jax.units import AtomicUnits  # noqa: E402

WAVELS = (200.0, 300.0, 400.0, 600.0, 800.0, 1200.0)
LADDER = (0.5, 0.25, 0.125, 0.0625)
REF_DT = 0.03125
TARGET = 1e-3
CYCLES = 2.0
I_FIXED = 1.0e14
REF_WAVEL = 800.0


def params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def prob(wavel, intens, dT):
    row = pd.DataFrame([{"wavel": wavel, "intens": intens, "cep": 0.0,
                         "FWHM_OC": CYCLES, "Y": 1.0e-3}])
    ds = build_dataset(row, dt=2.0, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    P = ionization_probability_batch(ds.fields, ds.grid, params(), chunk_size=1)
    return float(np.asarray(jax.block_until_ready(P))[0])


def required_dT(errs, target):
    """Fit err = C*dT^p on the ladder, return (p, dT meeting target)."""
    x = np.log(np.array(LADDER))
    y = np.log(np.array(errs))
    p, logC = np.polyfit(x, y, 1)
    return p, float(np.exp((np.log(target) - logC) / p))


def scan(label, intens_of):
    print(f"\n{label}")
    print(f"  {'wavel':>7s} {'intens':>9s} " +
          " ".join(f"{'dT='+str(d):>10s}" for d in LADDER) +
          f" {'order p':>8s} {'dT for 1e-3':>12s}")
    print("  " + "-" * 88)
    out = []
    for w in WAVELS:
        I = intens_of(w)
        ref = prob(w, I, REF_DT)
        errs = [abs(prob(w, I, d) - ref) / abs(ref) for d in LADDER]
        p, dreq = required_dT(errs, TARGET)
        out.append((w, dreq))
        print(f"  {w:6.0f}n {I:9.2e} " +
              " ".join(f"{e:10.3e}" for e in errs) +
              f" {p:8.2f} {dreq:12.4f}")
    ws = np.array([o[0] for o in out])
    ds = np.array([o[1] for o in out])
    slope = np.polyfit(np.log(ws), np.log(ds), 1)[0]
    print(f"  spread {ds.min():.4f}-{ds.max():.4f} "
          f"({ds.max()/ds.min():.2f}x over {ws.max()/ws.min():.1f}x in lambda)")
    print(f"  d(log dT)/d(log lambda) = {slope:+.3f}   "
          f"(0 = kernel constant, 0.5 = sqrt, 1 = linear)")
    return slope


def main() -> None:
    # reference sanity: is REF_DT itself converged?
    a = prob(REF_WAVEL, I_FIXED, REF_DT)
    b = prob(REF_WAVEL, I_FIXED, REF_DT / 2)
    print(f"reference check at {REF_WAVEL:.0f} nm: "
          f"|P(dT={REF_DT}) - P(dT={REF_DT/2})|/P = {abs(a-b)/abs(b):.2e}")
    print(f"target {TARGET:g};  {CYCLES:.0f}-cycle, CEP 0")

    s1 = scan(f"A. fixed intensity {I_FIXED:.0e} W/cm2 (gamma ~ 1/lambda)",
              lambda w: I_FIXED)

    # fixed Keldysh gamma: gamma ~ omega*sqrt(2 Eg)/E, E ~ sqrt(I) -> I ~ 1/lambda^2
    s2 = scan("B. fixed Keldysh gamma (intensity ~ 1/lambda^2)",
              lambda w: I_FIXED * (REF_WAVEL / w) ** 2)

    print(f"\nverdict: slope {s1:+.3f} (fixed I), {s2:+.3f} (fixed gamma)")
    if abs(s1) < 0.15 and abs(s2) < 0.15:
        print("=> dT is a kernel constant; no wavelength scaling justified.")
    else:
        print("=> dT does scale with wavelength; the constant claim was wrong.")


if __name__ == "__main__":
    main()
