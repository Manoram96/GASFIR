"""Step-1 (global search) timing for GASFIR-JAX on the Argon dataset.

Same pulses, same bounds and the same evaluation budget as
``argon_step1_legacy.py`` (everything comes from ``argon_config``), so the
comparison isolates model-evaluation cost.  Runs **both** DE and CMA-ES, plus
the JAX-native option -- multi-start Gauss-Newton with an exact ``jacfwd``
Jacobian -- which is what you would actually use once gradients exist.

    PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python \
      benchmarks/argon_step1_jax.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402


def make_params(theta) -> KernelParams:
    d = dict(cfg.FIXED)
    d.update({k: v for k, v in zip(cfg.VARY, theta)})
    return KernelParams(**d)


# ---------------------------------------------------------------------------
# Bucketing: one grid per duration group
# ---------------------------------------------------------------------------


def build_buckets(table, n_buckets: int, dt, dT, refine, progress=False):
    """Split rows into duration groups so short pulses get small grids.

    A single shared grid is required *within* a ``vmap``, but nothing forces one
    grid across the whole dataset.  The grid is sized by the longest pulse in
    its batch, so mixing a 200 nm pulse with a 990 nm one makes the short pulse
    several times more expensive than it needs to be.  Sorting by duration and
    cutting into contiguous groups puts pulses of similar length together, which
    recovers most of that -- and it is the right design, not a workaround for
    the memory ceiling.

    Returns:
        List of :class:`~gasfir_jax.datasets.Dataset`, and the row order used,
        so residuals can be mapped back to input rows.
    """
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()], dtype=float)
    order = np.argsort(tau, kind="stable")
    groups = [g for g in np.array_split(order, n_buckets) if len(g)]

    buckets, row_order = [], []
    for gi, idx in enumerate(groups):
        sub = table.iloc[idx].reset_index(drop=True)
        ds = build_dataset(
            sub, dt=dt, dT=dT, refine=refine,
            relative_sigma=cfg.RELATIVE_SIGMA, progress=False,
            dT_sparse=cfg.DTT_SPARSE, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
            sparse_schedule=getattr(cfg, "SPARSE_SCHEDULE", None)
        )
        row_order.extend(int(i) for i in idx)
        if progress:
            print(f"    bucket {gi}: {len(sub):2d} pulses  "
                  f"tau {tau[idx].min():6.0f}-{tau[idx].max():6.0f} au  "
                  f"wavel {sub.wavel.min():4.0f}-{sub.wavel.max():4.0f} nm  "
                  f"grid {ds.grid.n_T}x{ds.grid.n_t} = "
                  f"{ds.grid.n_T*ds.grid.n_t/1e6:5.2f}M elems/pulse", flush=True)
        buckets.append(ds)
    return buckets, np.array(row_order)


def make_residual_fn(buckets, chunk_size):
    """Return ``theta -> residual vector`` over all buckets, jitted per bucket."""
    fns = []
    for ds in buckets:
        @jax.jit
        def one(theta, _f=ds.fields, _g=ds.grid, _t=ds.target, _s=ds.sigma):
            model = ionization_probability_batch(
                _f, _g, make_params(theta), chunk_size=chunk_size
            )
            return (model - _t) / _s

        fns.append(one)

    def residual(theta):
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return jnp.concatenate([f(theta) for f in fns])

    return residual


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--skip-de", action="store_true")
    ap.add_argument("--skip-gn", action="store_true")
    args = ap.parse_args()

    jax.config.update("jax_enable_x64", True)

    sub = cfg.load_sample()
    print(f"Argon: {len(sub)} pulses  [{cfg.FILTER}]  seed {cfg.SEED}")
    print(f"  wavel  {sub.wavel.min():.0f}-{sub.wavel.max():.0f} nm")
    print(f"  intens {sub.intens.min():.2e}-{sub.intens.max():.2e} W/cm2")

    # ---- Layer 1+2: the once-only precompute, bucketed by pulse duration ----
    print(f"\nprecomputing into {args.buckets} duration buckets "
          f"(dt={cfg.DT}, dT={cfg.DTT}, refine={cfg.REFINE})")
    t0 = time.perf_counter()
    buckets, row_order = build_buckets(
        sub, args.buckets, cfg.DT, cfg.DTT, cfg.REFINE, progress=True
    )
    t_precompute = time.perf_counter() - t0
    work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets) / 1e6

    # What one shared grid would have cost, for the bucketing write-up.
    single = build_dataset(sub.iloc[:1], dt=cfg.DT, dT=cfg.DTT, refine=cfg.REFINE,
                           dT_sparse=cfg.DTT_SPARSE, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
                           sparse_schedule=getattr(cfg, "SPARSE_SCHEDULE", None))
    from gasfir_jax.grids import Grid
    from gasfir_jax.datasets import pulses_from_table
    all_grid = Grid.covering(
        [p.time_interval() for p in pulses_from_table(sub)], dt=cfg.DT, dT=cfg.DTT,
        dT_sparse=cfg.DTT_SPARSE, T_sparse_threshold=cfg.T_SPARSE_THRESHOLD,
        sparse_schedule=getattr(cfg, "SPARSE_SCHEDULE", None)
    )
    work_shared = len(sub) * all_grid.n_T * all_grid.n_t / 1e6
    del single

    print(f"precompute: {t_precompute:.2f} s   kernel work {work:.0f}M elements "
          f"(one shared grid would be {work_shared:.0f}M, "
          f"{work_shared/work:.2f}x)")

    residual = make_residual_fn(buckets, args.chunk)
    theta0 = np.array([cfg.START[k] for k in cfg.VARY])

    t0 = time.perf_counter()
    r = jax.block_until_ready(residual(theta0))
    t_first = time.perf_counter() - t0
    print(f"first residual (incl. XLA compile): {t_first:.2f} s")

    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = jax.block_until_ready(residual(theta0))
    t_resid = (time.perf_counter() - t0) / n_rep
    n_data = max(int(r.shape[0]) - len(cfg.VARY), 1)
    print(f"residual, warm:                     {t_resid*1e3:.1f} ms "
          f"({r.shape[0]} residuals)")
    chi2_0 = float(jnp.sum(r**2))
    print(f"chi2 at start: {chi2_0:.6e}  (red {chi2_0/n_data:.4g})")

    def objective(theta):
        return float(jnp.sum(residual(theta) ** 2))

    out = {
        "implementation": "gasfir-jax",
        "n_points": int(len(sub)),
        "seed": cfg.SEED,
        "filter": cfg.FILTER,
        "n_residuals": int(r.shape[0]),
        "n_data": n_data,
        "buckets": len(buckets),
        "bucket_sizes": [len(b) for b in buckets],
        "bucket_grids": [[b.grid.n_T, b.grid.n_t] for b in buckets],
        "chunk_size": args.chunk,
        "dt": cfg.DT, "dT": cfg.DTT, "refine": cfg.REFINE,
        "kernel_work_Melements": work,
        "kernel_work_shared_grid_Melements": work_shared,
        "t_precompute_s": t_precompute,
        "t_first_residual_s": t_first,
        "t_residual_warm_s": t_resid,
        "chi2_start": chi2_0,
    }

    # ---- step 1a: CMA-ES, same driver semantics and budget as legacy ----
    print(f"\nCMA-ES (maxfevals={cfg.CMA_MAXFEVALS}, sigma0={cfg.CMA_SIGMA0})")
    t0 = time.perf_counter()
    x_cma, f_cma, n_cma, trace_cma = cfg.run_cma(objective, theta0, n_data=n_data)
    t_cma = time.perf_counter() - t0
    print(f"CMA wall clock: {t_cma:.1f} s over {n_cma} evaluations "
          f"({t_cma/max(n_cma,1)*1e3:.0f} ms/eval)")
    print(f"best chi2: {f_cma:.6e}  (red {f_cma/n_data:.4g})  at "
          f"{dict(zip(cfg.VARY, np.round(x_cma, 5)))}")
    out.update(cma_n_eval=n_cma, t_cma_s=t_cma,
               t_per_eval_cma_s=t_cma / max(n_cma, 1),
               chi2_best_cma=f_cma,
               best_cma={k: float(v) for k, v in zip(cfg.VARY, x_cma)},
               trace_cma=[[int(e), float(t), float(c)] for e, t, c in trace_cma])

    # ---- step 1b: differential evolution, matched budget ----
    if not args.skip_de:
        print(f"\nDE (maxiter={cfg.DE_MAXITER}, popsize={cfg.DE_POPSIZE})")
        t0 = time.perf_counter()
        x_de, f_de, n_de, trace_de = cfg.run_de(objective)
        t_de = time.perf_counter() - t0
        print(f"DE wall clock: {t_de:.1f} s over {n_de} evaluations "
              f"({t_de/max(n_de,1)*1e3:.0f} ms/eval)")
        print(f"best chi2: {f_de:.6e}  (red {f_de/n_data:.4g})  at "
              f"{dict(zip(cfg.VARY, np.round(x_de, 5)))}")
        out.update(de_n_eval=n_de, t_de_s=t_de,
                   t_per_eval_de_s=t_de / max(n_de, 1),
                   chi2_best_de=f_de,
                   best_de={k: float(v) for k, v in zip(cfg.VARY, x_de)},
                   trace_de=[[int(e), float(t), float(c)]
                             for e, t, c in trace_de])

    # ---- step 1c: JAX-native, multi-start Gauss-Newton, exact Jacobian ----
    if not args.skip_gn:
        jac = jax.jit(jax.jacfwd(residual))
        t0 = time.perf_counter()
        J = jax.block_until_ready(jac(theta0))
        t_jac_first = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(3):
            J = jax.block_until_ready(jac(theta0))
        t_jac = (time.perf_counter() - t0) / 3
        print(f"\nexact Jacobian {tuple(J.shape)}: {t_jac*1e3:.0f} ms "
              f"({t_jac/t_resid:.1f}x residual; central FD would be "
              f"{2*len(cfg.VARY)*t_resid*1e3:.0f} ms)")

        lo = np.array([cfg.BOUNDS[k][0] for k in cfg.VARY])
        hi = np.array([cfg.BOUNDS[k][1] for k in cfg.VARY])
        from scipy.stats import qmc
        starts = lo + qmc.Sobol(len(cfg.VARY), scramble=True,
                                seed=cfg.SEED).random(8) * (hi - lo)

        n_eval_gn = [0]

        def chi2_gn(x):
            n_eval_gn[0] += 1
            return float(jnp.sum(residual(x) ** 2))

        def gauss_newton(x0, n_iter=12, lam=1e-3):
            x = np.asarray(x0, dtype=float)
            best_x, best_c = x.copy(), chi2_gn(x)
            for _ in range(n_iter):
                rr = np.asarray(residual(x))
                JJ = np.asarray(jac(x))
                A = JJ.T @ JJ + lam * np.eye(len(x)) * max(np.trace(JJ.T @ JJ), 1.0)
                try:
                    dx = np.linalg.solve(A, -JJ.T @ rr)
                except np.linalg.LinAlgError:
                    break
                step, improved = 1.0, False
                for _ in range(8):
                    xn = np.clip(x + step * dx, lo, hi)
                    cn = chi2_gn(xn)
                    if cn < best_c:
                        x, best_x, best_c, improved = xn, xn.copy(), cn, True
                        lam = max(lam * 0.5, 1e-8)
                        break
                    step *= 0.5
                if not improved:
                    lam = min(lam * 4.0, 1e4)
                    if lam >= 1e4:
                        break
            return best_x, best_c

        print("multi-start Gauss-Newton (exact Jacobian, 8 Sobol starts)")
        t0 = time.perf_counter()
        results = [gauss_newton(s) for s in starts]
        t_gn = time.perf_counter() - t0
        best_x, best_c = min(results, key=lambda z: z[1])
        print(f"GN wall clock: {t_gn:.1f} s over {len(starts)} starts, "
              f"{n_eval_gn[0]} residual evals")
        print(f"best chi2: {best_c:.6e}  (red {best_c/n_data:.4g})  at "
              f"{dict(zip(cfg.VARY, np.round(best_x, 5)))}")
        out.update(t_jacobian_s=t_jac, t_jacobian_first_s=t_jac_first,
                   t_gauss_newton_s=t_gn, gn_starts=len(starts),
                   gn_n_eval=n_eval_gn[0], chi2_best_gn=best_c,
                   best_gn={k: float(v) for k, v in zip(cfg.VARY, best_x)})

    out_path = cfg.results_path("jax")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
