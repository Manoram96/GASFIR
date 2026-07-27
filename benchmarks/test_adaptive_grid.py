"""Acceptance test for the adaptive per-bucket T grid.

The gate is **not** a probability error: ``coarsen-from-40`` had a 4.8x better
probability error than production and still pulled ``a3`` to 0.61.  The gate is
that the fit reproduces the converged reference:

    uniform dT=0.125, full CMA budget:
        red-chi2 560.7803   a0 13.26180   a2 2.96436   a3 0.000351

Checks, in order: per-bucket grid spec, a3 scan monotonicity (the cheap
early-warning), then the full fit.

    GASFIR_BENCH_N=20 PYTHONPATH=src python benchmarks/test_adaptive_grid.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402
from adaptive_grid import grid_spec_for_bucket  # noqa: E402
from argon_step1_jax import make_params  # noqa: E402

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

TRUTH = dict(chi2=560.7803, a0=13.26180, a2=2.96436, a3=0.000351)


def adaptive_buckets(table, n_buckets, verbose=True):
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    out = []
    if verbose:
        print(f"  {'bucket':>6s} {'n':>3s} {'wavel':>11s} {'a1_inj':>7s} "
              f"{'base dT':>8s} {'onset':>7s} {'n_T':>6s} {'work/M':>8s}")
    for gi, idx in enumerate(np.array_split(order, n_buckets)):
        if not len(idx):
            continue
        rows = table.iloc[idx].reset_index(drop=True)
        base, sched, a1 = grid_spec_for_bucket(rows, cfg.DT)
        ds = build_dataset(rows, dt=cfg.DT, dT=base, refine=cfg.REFINE,
                           relative_sigma=cfg.RELATIVE_SIGMA,
                           sparse_schedule=sched)
        out.append(ds)
        if verbose:
            print(f"  {gi:6d} {len(rows):3d} "
                  f"{rows.wavel.min():4.0f}-{rows.wavel.max():4.0f}nm {a1:7d} "
                  f"{base:8.4f} {sched[0][0]:7.1f} {ds.grid.n_T:6d} "
                  f"{len(rows)*ds.grid.n_T*ds.grid.n_t/1e6:8.2f}")
    return out


def residual_fn(buckets, chunk=4):
    fns = []
    for ds in buckets:
        @jax.jit
        def one(th, _f=ds.fields, _g=ds.grid, _t=ds.target, _s=ds.sigma):
            m = ionization_probability_batch(_f, _g, make_params(th),
                                             chunk_size=chunk)
            return (m - _t) / _s
        fns.append(one)
    return lambda th: jnp.concatenate(
        [f(jnp.asarray(th, dtype=jnp.float64)) for f in fns])


def main() -> None:
    cfg.PLATEAU_THR = -1.0            # full budget; the rule truncated a run before
    table = cfg.load_sample()
    print(f"adaptive grid, {len(table)} pulses, dt={cfg.DT}, refine={cfg.REFINE}\n")

    buckets = adaptive_buckets(table, 4)
    res = residual_fn(buckets)
    nd = 17

    t0 = time.perf_counter()
    jax.block_until_ready(res(np.array([13.0, 3.0, 0.0])))
    print(f"\n  compile {time.perf_counter()-t0:.1f}s")
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        jax.block_until_ready(res(np.array([13.0, 3.0, 0.0])))
        ts.append(time.perf_counter() - t0)
    print(f"  warm residual {np.median(ts)*1e3:.1f} ms")

    print(f"\n  a3 scan at the converged a0={TRUTH['a0']}, a2={TRUTH['a2']}")
    vals = []
    for a3 in (0.0, 0.2, 0.4, 0.6, 0.8):
        c = float(jnp.sum(res(np.array([TRUTH["a0"], TRUTH["a2"], a3])) ** 2)) / nd
        vals.append((a3, c))
        print(f"    a3={a3:.1f}  red-chi2 {c:.4f}")
    amin = min(vals, key=lambda v: v[1])[0]
    scan_ok = amin == 0.0
    print(f"    min at a3={amin}  ->  {'PASS' if scan_ok else 'FAIL'}")

    obj = lambda th: float(jnp.sum(res(th) ** 2))
    t0 = time.perf_counter()
    x, f, n, _ = cfg.run_cma(
        obj, np.array([cfg.START[k] for k in cfg.VARY]), n_data=nd, verbose=False)
    t_fit = time.perf_counter() - t0

    print(f"\n  FIT: {n} evals, {t_fit:.1f}s ({t_fit/n*1e3:.0f} ms/eval)")
    print(f"    got   red-chi2 {f/nd:9.4f}  a0 {x[0]:.5f}  a2 {x[1]:.5f}  "
          f"a3 {x[2]:.6f}")
    print(f"    truth red-chi2 {TRUTH['chi2']:9.4f}  a0 {TRUTH['a0']:.5f}  "
          f"a2 {TRUTH['a2']:.5f}  a3 {TRUTH['a3']:.6f}")

    da0 = abs(x[0] - TRUTH["a0"]) / TRUTH["a0"]
    da2 = abs(x[1] - TRUTH["a2"]) / TRUTH["a2"]
    fit_ok = da0 < 0.01 and da2 < 0.01 and abs(x[2]) < 0.05
    print(f"    |da0| {da0*100:.2f}%   |da2| {da2*100:.2f}%   a3 {x[2]:.2e}")
    print(f"\n  ACCEPTANCE: {'PASS' if (scan_ok and fit_ok) else 'FAIL'}")
    sys.exit(0 if (scan_ok and fit_ok) else 1)


if __name__ == "__main__":
    main()
