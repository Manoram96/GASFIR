"""Fix the integer topology, derive dT per pulse from its own a1_injection.

Instead of choosing dT and letting the grid size fall out, choose the grid size
and let dT fall out::

    dT = a1_injection / N_target      dt = n * dT

Every pulse then has the *same* N, n, n_t, n_T and the same integer index
arrays -- only the floating-point scale differs.  That is stronger than
"similar grid sizes": the shapes are identical, so pulses of any wavelength can
share one ``vmap`` batch, and duration bucketing stops being necessary.

Keying off ``a1_injection`` rather than wavelength matters for pulse sets that
are not fixed-cycle: a1_injection tracks the actual pulse window, whereas
lambda only tracks it when the cycle count is held constant.

Needs ``exact_window=True`` -- the legacy int()-truncated window puts t_grid
off the dT lattice for a general dT.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/probe_fixed_topology.py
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

from gasfir_jax.datasets import build_dataset, pulses_from_table  # noqa: E402
from gasfir_jax.grids import Grid  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402

N_TARGET = 2720          # dense half-width in dT units
N_RATIO = 16             # dt / dT


def make_params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def spec_for(row):
    """(dt, dT) giving this pulse the target topology, from its own window."""
    p = pulses_from_table(row)[0]
    t_min, t_max = p.time_interval()
    a1 = max(abs(float(t_min)), abs(float(t_max)))
    dT = a1 / N_TARGET
    return N_RATIO * dT, dT


def main() -> None:
    table = cfg.load_sample()
    idx = sorted({int((table.wavel - w).abs().idxmin())
                  for w in (200.0, 400.0, 700.0, 990.0)},
                 key=lambda j: table.wavel.iloc[j])

    print(f"target topology: N = {N_TARGET}, dt/dT = {N_RATIO}\n")
    print(f"{'wavel':>7s} {'a1_exact':>9s} {'dT':>10s} {'dt':>8s} "
          f"{'N':>6s} {'n':>4s} {'n_t':>5s} {'n_T':>6s} {'grid/M':>8s} "
          f"{'rel err':>10s}")
    print("-" * 84)

    topo = set()
    for j in idx:
        row = table.iloc[[j]].reset_index(drop=True)
        dt, dT = spec_for(row)

        ds = build_dataset(row, dt=dt, dT=dT, refine=cfg.REFINE,
                           relative_sigma=cfg.RELATIVE_SIGMA,
                           exact_window=True)
        g = ds.grid
        P = float(np.asarray(jax.block_until_ready(
            ionization_probability_batch(ds.fields, g, make_params(),
                                         chunk_size=1)))[0])

        # reference: same pulse, very fine uniform legacy-style grid
        ref_ds = build_dataset(row, dt=1.0, dT=0.0625, refine=cfg.REFINE,
                               relative_sigma=cfg.RELATIVE_SIGMA)
        Pref = float(np.asarray(jax.block_until_ready(
            ionization_probability_batch(ref_ds.fields, ref_ds.grid,
                                         make_params(), chunk_size=1)))[0])

        topo.add((g.N, g.n, g.n_t, g.n_T, g.n_dense))
        print(f"{table.wavel.iloc[j]:6.0f}n {g.a1_injection:9.2f} {dT:10.6f} "
              f"{dt:8.4f} {g.N:6d} {g.n:4d} {g.n_t:5d} {g.n_T:6d} "
              f"{g.n_T*g.n_t/1e6:8.3f} {abs(P-Pref)/abs(Pref):10.3e}")

    print(f"\ndistinct (N, n, n_t, n_T, n_dense) topologies: {len(topo)}")
    for t in topo:
        print(f"  {t}")
    if len(topo) == 1:
        print("\n=> identical shapes across 200-990 nm: one compilation, "
              "one vmap batch, no bucketing.")
    else:
        print("\n=> topologies differ; batching would still need padding.")


if __name__ == "__main__":
    main()
