"""Step-1 (global search) timing for GASFIR-JAX on the Argon dataset.

Same 100 pulses (same seed), same DE budget as ``argon_step1_legacy.py``, so
the comparison isolates the model-evaluation cost.  Also runs the JAX-native
alternative -- exact-Jacobian Gauss-Newton from multiple starts -- because that
is what you would actually use for step 1 once gradients are available.

    python benchmarks/argon_step1_jax.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import differential_evolution

from gasfir_jax.datasets import build_dataset, load_table, sample_rows
from gasfir_jax.grids import Grid
from gasfir_jax.kernel import KernelParams
from gasfir_jax.observables import ionization_probability_batch, prepare, stack_fields

HERE = Path(__file__).parent
ROOT = HERE.parent

N_POINTS = 100
SEED = 42
DE_MAXITER = 3
DE_POPSIZE = 15

VARY = ["a0", "a2", "a3"]
BOUNDS = {"a0": (1.0, 40.0), "a2": (0.0, 5.0), "a3": (0.0, 5.0)}
FIXED = dict(E_g=0.5791543, a1=4.4, a4=0.0, a5=1.0, a6=1.0)
START = {"a0": 16.4, "a2": 2.8, "a3": 2.6}


def make_params(theta) -> KernelParams:
    d = dict(FIXED)
    d.update({k: v for k, v in zip(VARY, theta)})
    return KernelParams(**d)


# ---------------------------------------------------------------------------
# Bucketing: one grid per duration group
# ---------------------------------------------------------------------------


def build_buckets(table, n_buckets: int, dt, dT, refine, progress=False):
    """Split rows into duration groups so short pulses get small grids.

    A single shared grid is required *within* a ``vmap``, but nothing forces one
    grid across the whole dataset.  Because the grid is sized by the longest
    pulse, mixing a 200 nm 1-cycle pulse with a 1190 nm 3-cycle one makes the
    short pulse ~50x more expensive than it needs to be.  Grouping by duration
    recovers most of that.
    """
    from gasfir_jax.datasets import fwhm_au_from_row

    tau_like = np.array(
        [fwhm_au_from_row(r) for _, r in table.iterrows()], dtype=float
    )
    order = np.argsort(tau_like)
    groups = np.array_split(order, n_buckets)

    buckets = []
    for gi, idx in enumerate(groups):
        if len(idx) == 0:
            continue
        sub = table.iloc[np.sort(idx)].reset_index(drop=True)
        ds = build_dataset(sub, dt=dt, dT=dT, refine=refine, progress=False)
        if progress:
            print(
                f"    bucket {gi}: {len(sub):3d} pulses, "
                f"grid {ds.grid.n_T}x{ds.grid.n_t} "
                f"= {ds.grid.n_T*ds.grid.n_t/1e6:5.2f}M elems/pulse",
                flush=True,
            )
        buckets.append(ds)
    return buckets


def make_residual_fn(buckets, chunk_size):
    """Return ``theta -> residual vector`` over all buckets, jitted per bucket."""
    fns = []
    for ds in buckets:
        grid = ds.grid

        @jax.jit
        def one(theta, _f=ds.fields, _g=grid, _t=ds.target, _s=ds.sigma):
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
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--dt", type=float, default=2.0)
    ap.add_argument("--dT", type=float, default=0.5)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--skip-de", action="store_true")
    args = ap.parse_args()

    table = load_table(ROOT / "Data/Unprocessed/Ar_SAE.csv")
    sub = sample_rows(table, N_POINTS, seed=SEED)
    print(f"Argon: {len(table)} rows -> {len(sub)} sampled (seed {SEED})")
    print(f"  wavel  {sub.wavel.min():.0f}-{sub.wavel.max():.0f} nm")

    # ---- Layer 1+2: the once-only precompute ----
    print(f"\nprecomputing into {args.buckets} duration buckets "
          f"(dt={args.dt}, dT={args.dT}, refine={args.refine})")
    t0 = time.perf_counter()
    buckets = build_buckets(sub, args.buckets, args.dt, args.dT, args.refine,
                            progress=True)
    t_precompute = time.perf_counter() - t0
    work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets) / 1e6
    print(f"precompute: {t_precompute:.2f} s   total kernel work {work:.0f}M elements")

    residual = make_residual_fn(buckets, args.chunk)
    theta0 = np.array([START[k] for k in VARY])

    t0 = time.perf_counter()
    r = residual(theta0)
    jax.block_until_ready(r)
    t_first = time.perf_counter() - t0
    print(f"first residual (incl. XLA compile): {t_first:.2f} s")

    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = residual(theta0)
    jax.block_until_ready(r)
    t_resid = (time.perf_counter() - t0) / n_rep
    print(f"residual, warm:                     {t_resid*1e3:.1f} ms "
          f"({r.shape[0]} residuals)")
    chi2_0 = float(jnp.sum(r**2))
    print(f"chi2 at start: {chi2_0:.6e}")

    # ---- exact Jacobian ----
    jac = jax.jit(jax.jacfwd(residual))
    t0 = time.perf_counter()
    J = jac(theta0)
    jax.block_until_ready(J)
    t_jac_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        J = jac(theta0)
    jax.block_until_ready(J)
    t_jac = (time.perf_counter() - t0) / 3
    print(f"exact Jacobian ({J.shape}):        {t_jac*1e3:.0f} ms "
          f"({t_jac/t_resid:.1f}x residual; central FD would be "
          f"{2*len(VARY)*t_resid*1e3:.0f} ms)")

    out = {
        "implementation": "gasfir-jax",
        "n_points": int(len(sub)),
        "seed": SEED,
        "n_residuals": int(r.shape[0]),
        "buckets": args.buckets,
        "chunk_size": args.chunk,
        "dt": args.dt, "dT": args.dT, "refine": args.refine,
        "kernel_work_Melements": work,
        "t_precompute_s": t_precompute,
        "t_first_residual_s": t_first,
        "t_residual_warm_s": t_resid,
        "t_jacobian_s": t_jac,
        "t_jacobian_first_s": t_jac_first,
        "chi2_start": chi2_0,
    }

    # ---- step 1a: same DE as legacy ----
    if not args.skip_de:
        n_eval = [0]

        def objective(theta):
            n_eval[0] += 1
            return float(jnp.sum(residual(theta) ** 2))

        print(f"\nDE: maxiter={DE_MAXITER}, popsize={DE_POPSIZE}, "
              f"{len(VARY)} params")
        t0 = time.perf_counter()
        res = differential_evolution(
            objective, bounds=[BOUNDS[k] for k in VARY], maxiter=DE_MAXITER,
            popsize=DE_POPSIZE, tol=1e-7, workers=1, seed=SEED, polish=False,
            init="sobol",
        )
        t_de = time.perf_counter() - t0
        print(f"DE wall clock: {t_de:.1f} s over {n_eval[0]} evaluations "
              f"({t_de/max(n_eval[0],1)*1e3:.0f} ms/eval)")
        print(f"best chi2: {res.fun:.6e} at "
              f"{dict(zip(VARY, np.round(res.x, 5)))}")
        out.update(de_n_eval=n_eval[0], t_de_s=t_de,
                   t_per_eval_s=t_de / max(n_eval[0], 1),
                   chi2_best_de=float(res.fun),
                   best_de={k: float(v) for k, v in zip(VARY, res.x)})

    # ---- step 1b: JAX-native, multi-start Gauss-Newton with exact Jacobian ----
    print("\nmulti-start Gauss-Newton (exact Jacobian, 8 Sobol starts)")
    lo = np.array([BOUNDS[k][0] for k in VARY])
    hi = np.array([BOUNDS[k][1] for k in VARY])
    try:
        from scipy.stats import qmc
        starts = qmc.Sobol(len(VARY), scramble=True, seed=SEED).random(8)
    except Exception:
        starts = np.random.default_rng(SEED).random((8, len(VARY)))
    starts = lo + starts * (hi - lo)

    def gauss_newton(x0, n_iter=12, lam=1e-3):
        x = np.asarray(x0, dtype=float)
        best_x, best_c = x.copy(), float(jnp.sum(residual(x) ** 2))
        for _ in range(n_iter):
            rr = np.asarray(residual(x))
            JJ = np.asarray(jac(x))
            A = JJ.T @ JJ + lam * np.eye(len(x)) * max(np.trace(JJ.T @ JJ), 1.0)
            try:
                dx = np.linalg.solve(A, -JJ.T @ rr)
            except np.linalg.LinAlgError:
                break
            # backtracking, clipped to bounds
            step = 1.0
            improved = False
            for _ in range(8):
                xn = np.clip(x + step * dx, lo, hi)
                cn = float(jnp.sum(residual(xn) ** 2))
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

    t0 = time.perf_counter()
    results = [gauss_newton(s) for s in starts]
    t_gn = time.perf_counter() - t0
    best_x, best_c = min(results, key=lambda z: z[1])
    print(f"GN wall clock: {t_gn:.1f} s over {len(starts)} starts")
    print(f"best chi2: {best_c:.6e} at {dict(zip(VARY, np.round(best_x, 5)))}")
    out.update(t_gauss_newton_s=t_gn, chi2_best_gn=best_c,
               best_gn={k: float(v) for k, v in zip(VARY, best_x)},
               gn_starts=len(starts))

    (HERE / "results_jax.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE/'results_jax.json'}")


if __name__ == "__main__":
    main()
