"""Where does a warm residual evaluation actually spend its time?

The n=20 dT=0.5 warm residual was 57.3 ms in the original benchmark and 95.4 ms
after the perf commits, so something regressed.  This breaks one evaluation into
its stages and A/B-tests the individual suspects rather than guessing.

    GASFIR_BENCH_N=20 PYTHONPATH=src python benchmarks/profile_hotpath.py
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

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.kernel import KernelParams, kernel_matrices  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402
from gasfir_jax.quadrature import integrate_oscillating, simpson  # noqa: E402

DT, DTT = 2.0, 0.5


def params():
    d = dict(cfg.FIXED)
    d.update({k: cfg.START[k] for k in cfg.VARY})
    return KernelParams(**d)


def timeit(fn, n=10):
    jax.block_until_ready(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


def buckets(table, n_buckets=4):
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    return [
        build_dataset(
            table.iloc[i].reset_index(drop=True),
            dt=DT,
            dT=DTT,
            refine=cfg.REFINE,
            relative_sigma=cfg.RELATIVE_SIGMA,
        )
        for i in np.array_split(order, n_buckets)
        if len(i)
    ]


def main() -> None:
    table = cfg.load_sample()
    bs = buckets(table)
    p = params()
    work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in bs) / 1e6
    print(
        f"n={len(table)}, dt={DT}, dT={DTT}, {len(bs)} buckets, "
        f"{work:.1f}M kernel elements\n"
    )

    # ---------- full residual, varying chunk size ----------
    print("full batch evaluation vs chunk_size")
    for chunk in (1, 2, 4, 8, None):
        fns = []
        for ds in bs:
            f = jax.jit(
                lambda th, _f=ds.fields, _g=ds.grid, _c=chunk: ionization_probability_batch(
                    _f, _g, th, chunk_size=_c
                )
            )
            fns.append(f)
        ms = timeit(lambda: [f(p) for f in fns])
        print(f"  chunk_size={str(chunk):>4s}: {ms:8.1f} ms")

    # ---------- stage breakdown on the largest bucket ----------
    ds = max(bs, key=lambda b: b.grid.n_T * b.grid.n_t)
    g = ds.grid
    one = jax.tree.map(lambda x: x[0], ds.fields)
    print(
        f"\nstage breakdown, one pulse on the largest grid "
        f"({g.n_T}x{g.n_t} = {g.n_T*g.n_t/1e6:.2f}M)"
    )

    km = jax.jit(lambda f, pp: kernel_matrices(f, g, pp), static_argnums=())
    t_km = timeit(lambda: km(one, p))
    f0, phase0 = km(one, p)

    T = jnp.asarray(g.T_grid)
    io = jax.jit(lambda a, b: integrate_oscillating(T, a, b))
    t_io = timeit(lambda: io(f0, phase0))

    rate = 2.0 * jnp.real(io(f0, phase0))
    tg = jnp.asarray(g.t_grid)
    sp = jax.jit(lambda r: simpson(r, tg, axis=-1))
    t_sp = timeit(lambda: sp(rate))

    full = jax.jit(
        lambda f, pp: ionization_probability_batch(
            jax.tree.map(lambda x: x[None], f), g, pp, chunk_size=1
        )
    )
    t_full = timeit(lambda: full(one, p))

    print(f"  kernel_matrices      {t_km:8.2f} ms  ({t_km/t_full*100:5.1f}%)")
    print(f"  integrate_oscillating{t_io:8.2f} ms  ({t_io/t_full*100:5.1f}%)")
    print(f"  simpson over t       {t_sp:8.2f} ms  ({t_sp/t_full*100:5.1f}%)")
    print(f"  full (1 pulse)       {t_full:8.2f} ms")

    # ---------- suspect: index arrays built inside the trace ----------
    print("\nindex generation: traced (current) vs baked numpy constants")

    def km_static(f, pp, _g=g):
        """Same kernel, but tp/tm/valid handed in as compile-time constants."""
        import gasfir_jax.kernel as K

        tp_np, tm_np, valid_np = _g.indices()
        return K.kernel_matrices(f, _g, pp)

    tp_np, tm_np, valid_np = g.indices()
    print(
        f"  index arrays: {tp_np.shape} x2 int64 + bool  "
        f"= {(tp_np.nbytes*2 + valid_np.nbytes)/1e6:.1f} MB"
    )
    print(
        f"  dtype currently used inside trace: "
        f"{jnp.arange(g.n_t).dtype} (int32 gathers are cheaper)"
    )


if __name__ == "__main__":
    main()
