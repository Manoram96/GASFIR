"""Find a sparse T-schedule that is genuinely cheaper *at equal accuracy*.

``diagnose_sparse_grid.py`` showed the failure mode: the phase turns at a
roughly constant ~86 rad/a.u., so coarsening dT multiplies the phase error
directly and is only safe once the amplitude |f0| has collapsed.  Measured
amplitude by T-band (400 nm pulse):

    0-5   7.7e-3    20-40  3.4e-4    160+  1.5e-9
    5-10  1.5e-3    40-80  3.6e-5
   10-20  5.7e-4    80-160 1.4e-6

So coarsening below T ~ 40 is what cost 13 %; beyond T ~ 80 it should be
nearly free.  This tests schedules built on that reading, with base dT=0.125
(not 0.0625 -- the finer base quadruples ``n_dense``, which is what made the
first attempt slow as well as wrong) and never coarser than ``dt`` = 2.0.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/tune_sparse_schedule.py
"""

from __future__ import annotations

import sys
import time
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


def make_params(theta) -> KernelParams:
    d = dict(cfg.FIXED)
    d.update({k: v for k, v in zip(cfg.VARY, theta)})
    return KernelParams(**d)


CANDIDATES = [
    # name,                      base dT, schedule
    ("uniform dT=0.5 (current prod)", 0.5, None),
    ("uniform dT=0.125", 0.125, None),
    ("old sparse (base .0625 ->8)", 0.0625, cfg.SPARSE_SCHEDULE),
    # base 0.125, capped at dt=2.0, coarsening at different onsets
    ("base .125, coarsen from 20", 0.125,
     ((20.0, 0.25), (40.0, 0.5), (80.0, 1.0), (160.0, 2.0))),
    ("base .125, coarsen from 40", 0.125,
     ((40.0, 0.25), (80.0, 0.5), (160.0, 1.0), (320.0, 2.0))),
    ("base .125, coarsen from 80", 0.125,
     ((80.0, 0.25), (160.0, 0.5), (320.0, 1.0))),
    ("base .125, aggressive from 5", 0.125,
     ((5.0, 0.25), (10.0, 0.5), (20.0, 1.0), (40.0, 2.0))),
]


def main() -> None:
    table = cfg.load_sample()
    targets = [table.wavel.min(), 400.0, 700.0, table.wavel.max()]
    idx = sorted({int((table.wavel - w).abs().idxmin()) for w in targets})
    rows = table.iloc[idx].reset_index(drop=True)
    theta0 = np.array([cfg.START[k] for k in cfg.VARY])
    print(f"pulses: {[f'{w:.0f}nm' for w in rows.wavel]}   dt={cfg.DT}\n")

    def run(dT, sched):
        ds = build_dataset(rows, dt=cfg.DT, dT=dT, refine=cfg.REFINE,
                           relative_sigma=cfg.RELATIVE_SIGMA,
                           sparse_schedule=sched)
        f = lambda: ionization_probability_batch(
            ds.fields, ds.grid, make_params(theta0), chunk_size=1)
        P = np.asarray(jax.block_until_ready(f()))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(f())
            ts.append(time.perf_counter() - t0)
        return P, ds.grid, float(np.median(ts))

    ref, _g, _t = run(0.0625, None)

    print(f"{'schedule':32s} {'n_T':>6s} {'n_dense':>8s} {'max rel err':>12s} "
          f"{'time':>9s} {'vs uniform .5':>14s}")
    print("-" * 88)
    base_t = None
    rowsout = []
    for name, dT, sched in CANDIDATES:
        P, g, t = run(dT, sched)
        rel = float((np.abs(P - ref) / np.abs(ref)).max())
        if base_t is None:
            base_t = t
        rowsout.append((name, g.n_T, g.n_dense, rel, t))
        print(f"{name:32s} {g.n_T:6d} {g.n_dense:8d} {rel:12.3e} "
              f"{t*1e3:8.1f}ms {base_t/t:13.2f}x")

    print("\nverdict (want: rel err <= uniform dT=0.5, and faster)")
    tgt = rowsout[0][3]
    ok = [r for r in rowsout[1:] if r[3] <= tgt and r[4] < rowsout[0][4]]
    if ok:
        best = min(ok, key=lambda r: r[4])
        print(f"  best: {best[0]} -- {rowsout[0][4]/best[4]:.2f}x faster, "
              f"rel err {best[3]:.2e} vs {tgt:.2e}")
    else:
        print("  none beat uniform dT=0.5 on both axes")


if __name__ == "__main__":
    main()
