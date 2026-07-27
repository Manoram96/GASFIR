"""Does the *base* dT requirement relax for longer pulses?

The schedule's onset scales with pulse duration (``probe_coarsen_onset.py``:
T_a3 ~ 0.26 a1_injection).  The base step is a separate question: it is set by
how fast the phase turns near T = 0, not by where the tail dies.  If longer
wavelengths turn the phase more slowly, the base could scale too; if they turn
it faster (U_p ~ I*lambda^2 says they might), the base must *shrink*.

Measures both, per pulse: the phase rate near T = 0, and the actual accuracy of
each candidate base dT against a fine uniform reference.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/probe_base_dT.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.kernel import KernelParams, kernel_matrices  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

REF_DT = 0.03125
CANDIDATES = [0.5, 0.25, 0.125, 0.0625]
TARGET = 1e-3


def make_params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def prob(row, dT):
    ds = build_dataset(row, dt=cfg.DT, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    P = ionization_probability_batch(ds.fields, ds.grid, make_params(),
                                     chunk_size=1)
    return float(np.asarray(jax.block_until_ready(P))[0]), ds


def phase_rate(ds, T_lim):
    """max_t |dphi/dT| over T < T_lim -- the resolution driver near T=0."""
    f = jax.tree.map(lambda x: x[0], ds.fields)
    _f0, phase = kernel_matrices(f, ds.grid, make_params())
    ph = np.asarray(np.imag(np.asarray(phase)))
    T = np.asarray(ds.grid.T_grid)
    d = np.abs(np.diff(ph, axis=0)) / np.diff(T)[:, None]
    m = T[:-1] < T_lim
    return float(d[m].max()) if m.any() else float("nan")


def main() -> None:
    table = cfg.load_sample()
    idx = sorted({int((table.wavel - w).abs().idxmin())
                  for w in (200.0, 400.0, 700.0, 990.0)},
                 key=lambda j: table.wavel.iloc[j])

    print(f"reference: uniform dT = {REF_DT};  target rel err <= {TARGET:g}")
    print(f"intensities: {[f'{table.intens.iloc[j]:.1e}' for j in idx]}\n")
    hdr = f"{'pulse':>7s} {'FWHM':>7s} {'max|dphi/dT|':>13s} "
    hdr += " ".join(f"{'dT='+str(c):>11s}" for c in CANDIDATES)
    hdr += f" {'largest OK':>11s}"
    print(hdr)
    print("-" * len(hdr))

    for j in idx:
        row = table.iloc[[j]].reset_index(drop=True)
        ref, ds_ref = prob(row, REF_DT)
        rate = phase_rate(ds_ref, 0.26 * ds_ref.grid.a1_injection)

        errs, ok = [], None
        for c in CANDIDATES:
            p, _ = prob(row, c)
            e = abs(p - ref) / abs(ref)
            errs.append(e)
            if e <= TARGET and ok is None:
                ok = c
        line = (f"{table.wavel.iloc[j]:6.0f}n {fwhm_au_from_row(table.iloc[j]):7.1f} "
                f"{rate:13.1f} ")
        line += " ".join(f"{e:11.3e}" for e in errs)
        line += f" {str(ok):>11s}"
        print(line)

    print("\nIf 'largest OK' grows with wavelength, the base dT can scale;")
    print("if it shrinks or stays flat, it cannot.")


if __name__ == "__main__":
    main()
