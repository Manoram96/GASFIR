"""Step-1 (global search) timing for legacy GASFIR on the Argon dataset.

Runs the *real* legacy pipeline: ``gasfir.fitting.ret_residual_function`` for
the residual and ``gasfir.retrieval.run_global_search(method="cma")`` for the
search.  Nothing about the optimiser is reimplemented here.

Deliberately measures only phase 1 -- no least-squares polish, no emcee.

    PYTHONPATH=/Users/manor/VSCode/gasfir/src \
      /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python \
      benchmarks/argon_step1_legacy.py

Writes ``benchmarks/results_legacy.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402
import lmfit  # noqa: E402

from gasfir.fitting import ret_residual_function  # noqa: E402
from gasfir.pulse import ret_pulse_from_pandas_table  # noqa: E402
from gasfir.retrieval import run_global_search  # noqa: E402


def pin_cma_seed(seed: int) -> None:
    """Force a reproducible CMA-ES seed inside legacy ``run_global_search``.

    Legacy never sets ``opts['seed']``, so ``cma`` falls back to ``'time'`` and
    the run is irreproducible.  ``run_global_search`` exposes no seed argument,
    so the only way to pin it without editing the untouched legacy repo is to
    wrap the constructor.  This changes *which* points CMA-ES visits, not how
    many or how expensive they are, so the timing is unaffected.
    """
    import cma

    original = cma.CMAEvolutionStrategy

    class SeededCMA(original):  # type: ignore[misc, valid-type]
        def __init__(self, x0, sigma0, inopts=None, **kw):
            if inopts is not None:
                inopts["seed"] = seed
            super().__init__(x0, sigma0, inopts, **kw)

    cma.CMAEvolutionStrategy = SeededCMA


def main() -> None:
    pin_cma_seed(cfg.SEED)

    sub = cfg.load_sample()
    print(f"Argon: {len(sub)} pulses  [{cfg.FILTER}]  seed {cfg.SEED}")
    print(f"  wavel  {sub.wavel.min():.0f}-{sub.wavel.max():.0f} nm")
    print(f"  intens {sub.intens.min():.2e}-{sub.intens.max():.2e} W/cm2")
    print(f"  FWHM   {sorted(sub.FWHM_OC.unique())} OC")

    sub["pulses"] = ret_pulse_from_pandas_table(sub)

    # ---- Layer-1 equivalent: legacy's one-off pulse precomputation ----
    t0 = time.perf_counter()
    residual_fn = ret_residual_function(
        sub,
        uncertainty_Nadiabatic=cfg.RELATIVE_SIGMA * sub.Y.values,
        dt=cfg.DT,
        dT=cfg.DTT,
    )
    t_precompute = time.perf_counter() - t0
    print(f"\nprecompute (ret_residual_function): {t_precompute:.2f} s")

    params = lmfit.Parameters()
    for k, v in cfg.FIXED.items():
        params.add(k, value=v, vary=False)
    params.add("αPol", value=0.0, vary=False)
    for k in cfg.VARY:
        lo, hi = cfg.BOUNDS[k]
        params.add(k, value=cfg.START[k], min=lo, max=hi, vary=True)

    # ---- warm up numba so the timing is steady-state, like the JAX side ----
    t0 = time.perf_counter()
    residual_fn(params)  # discarded: this call exists to trigger the JIT
    t_first = time.perf_counter() - t0
    print(f"first residual (incl. numba JIT):   {t_first:.2f} s")

    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = residual_fn(params)
    t_resid = (time.perf_counter() - t0) / n_rep
    n_data = max(len(r) - len(cfg.VARY), 1)
    print(
        f"residual, warm:                     {t_resid*1e3:.1f} ms "
        f"({len(r)} residuals)"
    )
    chi2_0 = float(np.sum(r**2))
    print(f"chi2 at start: {chi2_0:.6e}  (red {chi2_0/n_data:.4g})")

    # ---- step 1: the actual legacy global search, CMA-ES ----
    print(
        f"\nCMA-ES via gasfir.retrieval.run_global_search "
        f"(maxfevals={cfg.CMA_MAXFEVALS}, sigma0={cfg.CMA_SIGMA0})"
    )

    n_eval = [0]
    trace: list[tuple[int, float, float]] = []
    t_start = [0.0]
    best = [np.inf]

    def counting_residual(p):
        n_eval[0] += 1
        rr = residual_fn(p)
        c = float(np.sum(rr**2))
        if c < best[0]:
            best[0] = c
            trace.append((n_eval[0], time.perf_counter() - t_start[0], c))
        return rr

    t_start[0] = time.perf_counter()
    params_out, es_result = run_global_search(
        counting_residual,
        params,
        method="cma",
        cma_sigma0=cfg.CMA_SIGMA0,
        cma_maxiter=cfg.CMA_MAXFEVALS,
    )
    t_cma = time.perf_counter() - t_start[0]

    best_x = {k: float(params_out[k].value) for k in cfg.VARY}
    chi2_best = float(es_result.fbest)
    print(
        f"CMA wall clock: {t_cma:.1f} s over {n_eval[0]} evaluations "
        f"({t_cma/max(n_eval[0], 1)*1e3:.0f} ms/eval)"
    )
    print(f"best chi2: {chi2_best:.6e}  (red {chi2_best/n_data:.4g})  at {best_x}")

    out = {
        "implementation": "legacy-numba",
        "optimiser": "cma",
        "driver": "gasfir.retrieval.run_global_search",
        "n_points": int(len(sub)),
        "n_requested": cfg.N_POINTS,
        "seed": cfg.SEED,
        "filter": cfg.FILTER,
        "n_residuals": int(len(r)),
        "n_data": int(n_data),
        "dt": cfg.DT,
        "dT": cfg.DTT,
        "t_precompute_s": t_precompute,
        "t_first_residual_s": t_first,
        "t_residual_warm_s": t_resid,
        "chi2_start": chi2_0,
        "cma_maxfevals": cfg.CMA_MAXFEVALS,
        "cma_sigma0": cfg.CMA_SIGMA0,
        "cma_n_eval": n_eval[0],
        "t_cma_s": t_cma,
        "t_per_eval_s": t_cma / max(n_eval[0], 1),
        "chi2_best_cma": chi2_best,
        "best_cma": best_x,
        "trace_cma": [[int(e), float(t), float(c)] for e, t, c in trace],
        "bounds": {k: list(v) for k, v in cfg.BOUNDS.items()},
        "fixed": cfg.FIXED,
        "start": cfg.START,
    }
    out_path = cfg.results_path("legacy")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
