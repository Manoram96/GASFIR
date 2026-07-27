"""Band dt and dT by central wavelength: does grid size really go flat?

Proposal: dT = 0.03125 up to 200 nm, doubling each octave (0.0625 to 400,
0.125 to 800, 0.25 to 1600), with dt scaled identically so dt/dT stays 16.

Two claims to check:
  1. grid size (n_T x n_t) becomes wavelength-independent -> pulses of any
     wavelength can share a vmap batch without padding waste;
  2. accuracy stays acceptable.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/probe_banded_grid.py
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

from gasfir_jax.datasets import build_dataset  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

#: (upper wavelength bound nm, dT).  dt = 16 * dT.
BANDS = ((200.0, 0.03125), (400.0, 0.0625), (800.0, 0.125), (1600.0, 0.25))
RATIO = 16

REF_DT, REF_DTT = 1.0, 0.0625


def band_for(wavel_nm):
    for hi, dT in BANDS:
        if wavel_nm <= hi:
            return dT * RATIO, dT
    return BANDS[-1][1] * RATIO, BANDS[-1][1]


def make_params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def evaluate(row, dt, dT):
    ds = build_dataset(row, dt=dt, dT=dT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    P = ionization_probability_batch(ds.fields, ds.grid, make_params(),
                                     chunk_size=1)
    return float(np.asarray(jax.block_until_ready(P))[0]), ds.grid


def main() -> None:
    table = cfg.load_sample()
    picks = [220.0, 250.0, 390.0, 420.0, 500.0, 700.0, 790.0, 850.0, 920.0]
    idx, seen = [], set()
    for w in picks:
        j = int((table.wavel - w).abs().idxmin())
        if j not in seen:
            seen.add(j)
            idx.append(j)
    idx.sort(key=lambda j: table.wavel.iloc[j])

    print("banded: dT = 0.03125 (<=200nm), doubling per octave;  dt = 16*dT")
    print(f"reference: dt={REF_DT}, dT={REF_DTT}\n")
    print(f"{'wavel':>7s} {'a1_inj':>7s} {'dt':>6s} {'dT':>8s} {'n_T':>6s} "
          f"{'n_t':>6s} {'grid/M':>8s} {'rel err':>10s}   "
          f"{'uniform .125: grid/M':>21s} {'rel err':>10s}")
    print("-" * 108)

    bs, us = [], []
    for j in idx:
        row = table.iloc[[j]].reset_index(drop=True)
        w = float(table.wavel.iloc[j])
        ref, _g = evaluate(row, REF_DT, REF_DTT)

        dt, dT = band_for(w)
        pb, gb = evaluate(row, dt, dT)
        eb = abs(pb - ref) / abs(ref)
        gsb = gb.n_T * gb.n_t / 1e6
        bs.append(gsb)

        pu, gu = evaluate(row, 2.0, 0.125)
        eu = abs(pu - ref) / abs(ref)
        gsu = gu.n_T * gu.n_t / 1e6
        us.append(gsu)

        print(f"{w:6.0f}n {gb.a1_injection:7d} {dt:6.2f} {dT:8.5f} "
              f"{gb.n_T:6d} {gb.n_t:6d} {gsb:8.3f} {eb:10.3e}   "
              f"{gsu:21.3f} {eu:10.3e}")

    print(f"\ngrid-size spread across 220-920 nm:")
    print(f"  banded        : {min(bs):.3f} - {max(bs):.3f} M  "
          f"({max(bs)/min(bs):.2f}x)")
    print(f"  uniform dT=.125: {min(us):.3f} - {max(us):.3f} M  "
          f"({max(us)/min(us):.2f}x)")
    print(f"\ntotal work for these {len(idx)} pulses:")
    print(f"  banded         : {sum(bs):7.2f} M")
    print(f"  uniform dT=.125: {sum(us):7.2f} M")


if __name__ == "__main__":
    main()
