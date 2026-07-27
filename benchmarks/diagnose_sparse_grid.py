"""Why the sparse T-grid loses accuracy, and what schedule would not.

``integrate_oscillating`` is exact for an integrand whose amplitude and phase
are both *linear* across an interval.  Its error is therefore governed by the
phase curvature per interval -- roughly, by how many radians the phase turns
between consecutive T points.  Coarsening dT where the integrand still
oscillates violates that, no matter how small the amplitude is.

This prints the per-interval phase step under each candidate schedule, and the
resulting accuracy, so the trade-off is visible rather than guessed.

    PYTHONPATH=src python benchmarks/diagnose_sparse_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

from gasfir_jax.datasets import build_dataset  # noqa: E402
from gasfir_jax.kernel import KernelParams, kernel_matrices  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402


def make_params(theta) -> KernelParams:
    d = dict(cfg.FIXED)
    d.update({k: v for k, v in zip(cfg.VARY, theta)})
    return KernelParams(**d)


THETA0 = None


def build(rows, dT, schedule):
    return build_dataset(
        rows, dt=cfg.DT, dT=dT, refine=cfg.REFINE,
        relative_sigma=cfg.RELATIVE_SIGMA, sparse_schedule=schedule,
    )


def probs(ds):
    return np.asarray(jax.block_until_ready(
        ionization_probability_batch(ds.fields, ds.grid, make_params(THETA0),
                                     chunk_size=1)))


def phase_steps(ds):
    """Max over ionization moments of |d(phase)| between adjacent T points."""
    f0, phase = kernel_matrices(
        jax.tree.map(lambda x: x[0], ds.fields), ds.grid, make_params(THETA0)
    )
    ph = np.asarray(jnp.real(-1j * phase))      # the phase actually exponentiated
    amp = np.abs(np.asarray(f0))
    T = np.asarray(ds.grid.T_grid)
    dph = np.abs(np.diff(ph, axis=0))           # (n_T-1, n_t)
    return T, dph.max(axis=1), amp.max(axis=1)


def main() -> None:
    global THETA0
    THETA0 = np.array([cfg.START[k] for k in cfg.VARY])

    table = cfg.load_sample()
    # 400 nm was the worst case in check_grid_convergence.py
    i = int((table.wavel - 400.0).abs().idxmin())
    rows = table.iloc[[i]].reset_index(drop=True)
    print(f"diagnosing the {rows.wavel.iloc[0]:.0f} nm pulse "
          f"(worst case), dt={cfg.DT}, refine={cfg.REFINE}\n")

    ref = probs(build(rows, 0.0625, None))[0]

    CURRENT = cfg.SPARSE_SCHEDULE
    # Never coarser than the 0.5 that the uniform grid used, but much finer
    # near T=0 where the phase turns fastest.
    CAPPED_05 = ((5.0, 0.125), (10.0, 0.25), (20.0, 0.5))
    CAPPED_025 = ((5.0, 0.125), (20.0, 0.25))
    CAPPED_0125 = ((10.0, 0.125),)

    cands = [
        ("uniform dT=0.5 (old)", 0.5, None),
        ("uniform dT=0.0625 (ref)", 0.0625, None),
        ("current schedule ->8.0", 0.0625, CURRENT),
        ("capped at 0.5", 0.0625, CAPPED_05),
        ("capped at 0.25", 0.0625, CAPPED_025),
        ("capped at 0.125", 0.0625, CAPPED_0125),
    ]

    print(f"{'schedule':28s} {'n_T':>6s} {'rel err':>11s} "
          f"{'max dphi':>9s} {'T where dphi>1':>15s}")
    print("-" * 74)
    for name, dT, sched in cands:
        ds = build(rows, dT, sched)
        p = probs(ds)[0]
        rel = abs(p - ref) / abs(ref)
        T, dph, _amp = phase_steps(ds)
        bad = T[:-1][dph > 1.0]
        where = f"{bad.min():.1f}+" if bad.size else "never"
        print(f"{name:28s} {ds.grid.n_T:6d} {rel:11.3e} {dph.max():9.2f} "
              f"{where:>15s}")

    # Where does the current schedule's error actually come from?
    ds = build(rows, 0.0625, CURRENT)
    T, dph, amp = phase_steps(ds)
    print("\nper-interval phase step under the current schedule "
          "(needs to stay << 1 rad):")
    print(f"  {'T range':>16s} {'dT':>6s} {'max|dphi|':>10s} {'max|f0|':>11s}")
    edges = [0, 5, 10, 20, 40, 80, 160, 320, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (T[:-1] >= lo) & (T[:-1] < hi)
        if not m.any():
            continue
        seg_dT = np.diff(T)[m]
        print(f"  {lo:6.0f}-{hi if hi < 1e8 else T[-1]:7.0f} "
              f"{seg_dT.mean():6.3f} {dph[m].max():10.2f} {amp[:-1][m].max():11.3e}")


if __name__ == "__main__":
    main()
