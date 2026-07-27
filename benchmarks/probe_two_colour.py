"""Does the p50 spectral estimator survive a bimodal spectrum?

p50 was calibrated on unimodal cos^N pulses.  For 800 + 400 nm at comparable
weight the median sits *between* the components, so it should under-resolve the
blue one -- the exact case the Fourier route exists to handle.  This measures
the required dT for the two-colour field directly and compares it against what
each estimator would have predicted.

Also round-trips the field through :class:`DataPulse` (sampled data, cubic
Hermite) to confirm the ported class reproduces the analytic one -- that is the
path a measured waveform would take.

    PYTHONPATH=src python benchmarks/probe_two_colour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402
from probe_spectral_estimator import omega_percentile, peak_and_centroid  # noqa: E402

from gasfir_jax.datasets import pulses_from_table  # noqa: E402
from gasfir_jax.grids import Grid  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability, prepare  # noqa: E402
from gasfir_jax.pulses import DataPulse, SumOfPulses  # noqa: E402
from gasfir_jax.units import AtomicUnits  # noqa: E402

LADDER = (0.5, 0.25, 0.125, 0.0625)
REF_DT = 0.03125
TARGET = 1e-3
# dT = K * lambda_eff**ALPHA, calibrated on 800 nm 2-cycle at TARGET
K, ALPHA = 0.0166, 0.41


def params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def one_colour(wavel, intens, cycles=2.0):
    row = pd.DataFrame([{"wavel": wavel, "intens": intens, "cep": 0.0,
                         "FWHM_OC": cycles, "Y": 1e-3}])
    return pulses_from_table(row)[0]


def prob(pulse, dT):
    lo, hi = pulse.time_interval()
    g = Grid.covering([(lo, hi)], dt=2.0, dT=dT)
    f = prepare(pulse, g, refine=cfg.REFINE)
    return float(jax.block_until_ready(ionization_probability(f, g, params())))


def required_dT(pulse):
    ref = prob(pulse, REF_DT)
    errs = [abs(prob(pulse, d) - ref) / abs(ref) for d in LADDER]
    p, logC = np.polyfit(np.log(LADDER), np.log(errs), 1)
    return p, float(np.exp((np.log(TARGET) - logC) / p)), errs


def spectrum_of(pulse, oversample=2048):
    lo, hi = pulse.time_interval()
    n = 1 << int(np.ceil(np.log2(oversample)))
    t = np.linspace(float(lo), float(hi), n)
    dt = t[1] - t[0]
    A = np.asarray(jax.vmap(pulse.vector_potential)(t))[:, 0]
    w = 2.0 * np.pi * np.fft.rfftfreq(n, d=dt)
    Ew = np.abs(w * np.fft.rfft(A))
    return w, Ew / Ew.max()


def report(name, pulse):
    w, Ew = spectrum_of(pulse)
    pk, ct = peak_and_centroid(w, Ew)
    p50 = omega_percentile(w, Ew, 50.0)
    p90 = omega_percentile(w, Ew, 90.0)
    order, dreq, errs = required_dT(pulse)
    c = AtomicUnits.wavelength_nm_to_omega_au(1.0)      # omega for lambda=1 nm
    lam = lambda om: c / om
    print(f"\n{name}")
    print(f"  order {order:.2f}   dT required {dreq:.4f}")
    for label, om in (("peak", pk), ("centroid", ct), ("p50", p50), ("p90", p90)):
        pred = K * lam(om) ** ALPHA
        print(f"    {label:9s} lambda_eff {lam(om):7.1f} nm -> dT {pred:.4f}"
              f"   ({'under-resolves' if pred > dreq else 'safe'}, "
              f"{pred/dreq:.2f}x)")
    return dreq


def main() -> None:
    p800 = one_colour(800.0, 1.0e14)
    p400 = one_colour(400.0, 1.0e14)
    report("800 nm alone", p800)
    d400 = report("400 nm alone", p400)

    two = SumOfPulses([p800, p400])
    d2c = report("800 + 400 nm, equal intensity", two)

    print(f"\n  two-colour needs dT {d2c:.4f}; 400 nm alone needs {d400:.4f}")
    print("  -> the blue component sets the requirement, as expected.")

    # ---- DataPulse round-trip: the path a measured waveform takes ----
    lo, hi = two.time_interval()
    n = 8192
    ts = np.linspace(float(lo), float(hi), n)
    A = np.asarray(jax.vmap(two.vector_potential)(ts))
    dp = DataPulse(ts, A=A)

    tq = np.linspace(float(lo) + 5.0, float(hi) - 5.0, 4001)
    a_ref = np.asarray(jax.vmap(two.vector_potential)(tq))[:, 0]
    a_dat = np.asarray(jax.vmap(dp.vector_potential)(tq))[:, 0]
    e_ref = -np.asarray(jax.vmap(jax.jacfwd(two.vector_potential))(tq))[:, 0]
    e_dat = -np.asarray(jax.vmap(jax.jacfwd(dp.vector_potential))(tq))[:, 0]

    print(f"\nDataPulse round-trip ({n} samples, cubic Hermite):")
    print(f"  max |dA| / max|A| = {np.abs(a_dat-a_ref).max()/np.abs(a_ref).max():.3e}")
    print(f"  max |dE| / max|E| = {np.abs(e_dat-e_ref).max()/np.abs(e_ref).max():.3e}")
    print(f"  P(analytic) {prob(two, 0.125):.10e}")
    print(f"  P(DataPulse) {prob(dp, 0.125):.10e}")
    pa, pd_ = prob(two, 0.125), prob(dp, 0.125)
    print(f"  relative difference in ionization probability: "
          f"{abs(pa-pd_)/abs(pa):.3e}")


if __name__ == "__main__":
    main()
