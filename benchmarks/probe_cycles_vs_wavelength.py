"""Is ``a1_injection`` the right thing to scale dT by?

``probe_fixed_topology`` sets ``dT = a1_injection / N_target``.  That works on a
fixed-cycle set, where a1_injection ~ lambda.  It should *fail* the moment
duration and carrier decouple, because the two quantities answer different
questions:

    resolution (dT, dt)  <- set by the optical period, i.e. lambda
    extent     (N, n_t)  <- set by the pulse window, i.e. a1_injection

Test: 800 nm at 2 and 3 cycles.  Same carrier, 1.5x the window.  If dT is
scaled by a1_injection the 3-cycle pulse gets a 1.5x coarser step at the same
wavelength, and (error ~ dT^2) should land ~2.25x worse.

    PYTHONPATH=src python benchmarks/probe_cycles_vs_wavelength.py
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
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

N_TARGET = 2720
N_RATIO = 16
CASES = [(800.0, 2.0), (800.0, 3.0), (400.0, 2.0), (400.0, 3.0)]


def make_params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def row_for(wavel, cycles):
    return pd.DataFrame([{"wavel": wavel, "intens": 1.0e14, "cep": 0.0,
                          "FWHM_OC": cycles, "Y": 1.0e-3}])


def prob(row, dt, dT, exact):
    ds = build_dataset(row, dt=dt, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA, exact_window=exact)
    P = float(np.asarray(jax.block_until_ready(
        ionization_probability_batch(ds.fields, ds.grid, make_params(),
                                     chunk_size=1)))[0])
    return P, ds.grid


def main() -> None:
    print(f"fixed-topology rule: dT = a1_injection / {N_TARGET}, dt = {N_RATIO}*dT\n")
    print(f"{'pulse':>14s} {'a1_exact':>9s} {'a1/lambda':>10s} "
          f"{'dT(rule)':>10s} {'N':>6s} {'n_t':>5s} "
          f"{'err(rule)':>11s} {'err(dT=.125)':>13s}")
    print("-" * 88)

    out = {}
    for wavel, cycles in CASES:
        row = row_for(wavel, cycles)
        p = pulses_from_table(row)[0]
        t0, t1 = p.time_interval()
        a1 = max(abs(float(t0)), abs(float(t1)))

        dT_rule = a1 / N_TARGET
        P_rule, g_rule = prob(row, N_RATIO * dT_rule, dT_rule, True)
        P_fix, _g = prob(row, 2.0, 0.125, False)
        P_ref, _g = prob(row, 1.0, 0.03125, False)

        e_rule = abs(P_rule - P_ref) / abs(P_ref)
        e_fix = abs(P_fix - P_ref) / abs(P_ref)
        out[(wavel, cycles)] = (a1, dT_rule, e_rule, e_fix)
        print(f"{wavel:8.0f}nm {cycles:.0f}cyc {a1:9.2f} {a1/wavel:10.4f} "
              f"{dT_rule:10.6f} {g_rule.N:6d} {g_rule.n_t:5d} "
              f"{e_rule:11.3e} {e_fix:13.3e}")

    print("\nsame carrier, different envelope:")
    for wavel in (800.0, 400.0):
        a2, dT2, e2, _ = out[(wavel, 2.0)]
        a3, dT3, e3, _ = out[(wavel, 3.0)]
        print(f"  {wavel:.0f} nm  a1 ratio {a3/a2:.3f}  ->  dT ratio "
              f"{dT3/dT2:.3f}  ->  error ratio {e3/e2:.2f}"
              f"   (dT^2 would predict {(dT3/dT2)**2:.2f})")

    print("\nIf a1_injection were the right scaling variable, the 2- and 3-cycle")
    print("errors at one wavelength would match.  They do not: the carrier sets")
    print("the step, the envelope only sets how many steps.")


if __name__ == "__main__":
    main()
