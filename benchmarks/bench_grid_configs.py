"""Cost of each T-grid config at n=100, so cost can be read against accuracy.

Speed alone cannot answer "is the sparse grid a win?" -- ``check_grid_convergence``
supplies the accuracy axis, this supplies the cost axis, and only the pair is
meaningful.  Isolates the grid change: identical code, identical bucketing,
only ``dT``/``sparse_schedule`` differ.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/bench_grid_configs.py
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
from argon_step1_jax import make_params  # noqa: E402

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

CONFIGS = [
    ("uniform dT=0.5  (before)", 0.5, None),
    ("uniform dT=0.125", 0.125, None),
    ("base .125, coarsen from 40", 0.125,
     ((40.0, 0.25), (80.0, 0.5), (160.0, 1.0), (320.0, 2.0))),
    ("base .125, coarsen from 80", 0.125,
     ((80.0, 0.25), (160.0, 0.5), (320.0, 1.0))),
]


def build_buckets(table, n_buckets, dT, schedule):
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()], dtype=float)
    order = np.argsort(tau, kind="stable")
    out = []
    for idx in np.array_split(order, n_buckets):
        if not len(idx):
            continue
        out.append(build_dataset(
            table.iloc[idx].reset_index(drop=True), dt=cfg.DT, dT=dT,
            refine=cfg.REFINE, relative_sigma=cfg.RELATIVE_SIGMA,
            sparse_schedule=schedule,
        ))
    return out


def main() -> None:
    table = cfg.load_sample()
    theta0 = np.array([cfg.START[k] for k in cfg.VARY])
    print(f"n = {len(table)} pulses, 8 buckets, chunk 4, dt = {cfg.DT}\n")
    print(f"{'config':28s} {'n_T':>6s} {'n_dense':>8s} {'work/M':>8s} "
          f"{'precomp':>9s} {'compile':>9s} {'warm resid':>12s}")
    print("-" * 88)

    for name, dT, sched in CONFIGS:
        t0 = time.perf_counter()
        buckets = build_buckets(table, 8, dT, sched)
        t_pre = time.perf_counter() - t0

        fns = []
        for ds in buckets:
            @jax.jit
            def one(th, _f=ds.fields, _g=ds.grid, _t=ds.target, _s=ds.sigma):
                m = ionization_probability_batch(_f, _g, make_params(th),
                                                 chunk_size=4)
                return (m - _t) / _s
            fns.append(one)

        def residual(th):
            return [f(th) for f in fns]

        t0 = time.perf_counter()
        jax.block_until_ready(residual(theta0))
        t_compile = time.perf_counter() - t0

        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            jax.block_until_ready(residual(theta0))
            ts.append(time.perf_counter() - t0)
        t_warm = float(np.median(ts))

        work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets) / 1e6
        g = buckets[-1].grid
        print(f"{name:28s} {g.n_T:6d} {g.n_dense:8d} {work:8.1f} "
              f"{t_pre:8.2f}s {t_compile:8.2f}s {t_warm*1e3:10.1f} ms")


if __name__ == "__main__":
    main()
