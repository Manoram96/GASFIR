"""Is the sparse T-grid *accurate*, or just fast?

``compare_grids.py`` times the grids but never compares their answers, so it
cannot distinguish "cheaper" from "wrong".  The sparse schedule changed the
fitted red-chi2 from 561 to 590.6 and moved ``a3`` off its bound, which is a
physics change and has to be adjudicated before any timing means anything.

Method: evaluate the ionization probability for a few pulses spanning the
wavelength range on a ladder of uniform grids plus the sparse schedule, and
compare everything against the finest uniform grid as reference.

    PYTHONPATH=src python benchmarks/check_grid_convergence.py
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

# The schedule currently configured in argon_config.
SPARSE = cfg.SPARSE_SCHEDULE


def make_params(theta) -> KernelParams:
    d = dict(cfg.FIXED)
    d.update({k: v for k, v in zip(cfg.VARY, theta)})
    return KernelParams(**d)


def evaluate(rows, dT, schedule=None, chunk=1):
    ds = build_dataset(
        rows, dt=cfg.DT, dT=dT, refine=cfg.REFINE,
        relative_sigma=cfg.RELATIVE_SIGMA,
        dT_sparse=None, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
        sparse_schedule=schedule,
    )
    theta0 = np.array([cfg.START[k] for k in cfg.VARY])
    t0 = time.perf_counter()
    P = jax.block_until_ready(
        ionization_probability_batch(ds.fields, ds.grid, make_params(theta0),
                                     chunk_size=chunk)
    )
    dt_s = time.perf_counter() - t0
    return np.asarray(P), ds.grid, dt_s


def main() -> None:
    table = cfg.load_sample()
    # Four pulses spanning the wavelength range, so a wavelength-dependent
    # resolution error cannot hide behind an average.
    targets = [table.wavel.min(), 400.0, 700.0, table.wavel.max()]
    idx = [int((table.wavel - w).abs().idxmin()) for w in targets]
    idx = sorted(set(idx))
    rows = table.iloc[idx].reset_index(drop=True)
    print("pulses:", [f"{w:.0f} nm" for w in rows.wavel])
    print(f"dt = {cfg.DT}, refine = {cfg.REFINE}\n")

    configs = [
        ("uniform dT=0.5   (legacy-matched, old)", 0.5, None),
        ("uniform dT=0.25", 0.25, None),
        ("uniform dT=0.125", 0.125, None),
        ("sparse schedule  (new config)", 0.0625, SPARSE),
        ("uniform dT=0.0625 (REFERENCE)", 0.0625, None),
    ]

    results = []
    for name, dT, sched in configs:
        P, grid, dt_s = evaluate(rows, dT, sched)
        results.append((name, P, grid, dt_s))
        print(f"{name:40s}  n_T={grid.n_T:6d}  n_dense={grid.n_dense:6d}  "
              f"{dt_s*1e3:8.1f} ms")

    ref = results[-1][1]
    print(f"\n{'config':40s} " + "  ".join(f"{w:>10.0f}nm" for w in rows.wavel)
          + f"  {'max |rel|':>10s}")
    print("-" * (40 + 13 * len(rows) + 12))
    for name, P, _g, _t in results:
        rel = np.abs(P - ref) / np.abs(ref)
        print(f"{name:40s} " + "  ".join(f"{r:12.3e}" for r in rel)
              + f"  {rel.max():10.3e}")

    print("\nabsolute probabilities")
    print(f"{'config':40s} " + "  ".join(f"{w:>12.0f}nm" for w in rows.wavel))
    for name, P, _g, _t in results:
        print(f"{name:40s} " + "  ".join(f"{p:14.8e}" for p in P))

    # Verdict
    sparse_rel = np.abs(results[3][1] - ref) / np.abs(ref)
    old_rel = np.abs(results[0][1] - ref) / np.abs(ref)
    print(f"\nsparse schedule vs reference : max rel {sparse_rel.max():.3e}")
    print(f"uniform dT=0.5  vs reference : max rel {old_rel.max():.3e}")
    if sparse_rel.max() < old_rel.max():
        print(f"\n=> sparse is MORE accurate than the old dT=0.5 grid, by "
              f"{old_rel.max()/max(sparse_rel.max(),1e-300):.0f}x, "
              f"at n_T {results[3][2].n_T} vs {results[0][2].n_T}.")
    else:
        print("\n=> sparse is NOT more accurate -- investigate before trusting it.")


if __name__ == "__main__":
    main()
