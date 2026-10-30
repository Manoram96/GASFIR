"""Assert that ``argon_config.run_cma`` reproduces legacy's CMA-ES exactly.

The JAX environment cannot import ``gasfir.retrieval`` (it needs ``lmfit`` and
the numba kernels), so the JAX benchmark drives a local copy of that CMA-ES
branch.  A copy is only defensible if it is verified, so this runs both drivers
on the same cheap synthetic residual -- same bounds, same start, same budget --
and checks they visit the same number of points and land on the same optimum.

    PYTHONPATH=/Users/manor/VSCode/gasfir/src \
      /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python \
      benchmarks/check_cma_parity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402
import lmfit  # noqa: E402
from argon_step1_legacy import pin_cma_seed  # noqa: E402

from gasfir.retrieval import run_global_search  # noqa: E402

# A rough, non-separable surrogate for the real chi2 surface: 20 "data points",
# curvature that differs per parameter, and a minimum inside the box.
TRUTH = np.array([12.3, 1.7, 3.9])
WEIGHT = np.linspace(0.4, 2.5, 20)[:, None]


def residual_vector(theta):
    d = (np.asarray(theta, dtype=float) - TRUTH) / np.array([10.0, 1.0, 1.0])
    return (WEIGHT * d).ravel() + 0.1 * np.sin(3.0 * d).sum() * np.ones(60)


def main() -> None:
    pin_cma_seed(cfg.SEED)

    n_eval_legacy = [0]

    def residual_fn(params):
        n_eval_legacy[0] += 1
        return residual_vector([params[k].value for k in cfg.VARY])

    params = lmfit.Parameters()
    for k, v in cfg.FIXED.items():
        params.add(k, value=v, vary=False)
    for k in cfg.VARY:
        lo, hi = cfg.BOUNDS[k]
        params.add(k, value=cfg.START[k], min=lo, max=hi, vary=True)

    p_out, es_result = run_global_search(
        residual_fn,
        params,
        method="cma",
        cma_sigma0=cfg.CMA_SIGMA0,
        cma_maxiter=cfg.CMA_MAXFEVALS,
    )
    x_legacy = np.array([p_out[k].value for k in cfg.VARY])
    f_legacy = float(es_result.fbest)

    n_eval_local = [0]

    def objective(theta):
        n_eval_local[0] += 1
        return float(np.sum(residual_vector(theta) ** 2))

    x_local, f_local, n_local, _ = cfg.run_cma(
        objective,
        np.array([cfg.START[k] for k in cfg.VARY]),
        n_data=60 - 3,
        verbose=False,
    )

    print(
        f"legacy run_global_search: {n_eval_legacy[0]:4d} evals  "
        f"f={f_legacy:.10g}  x={np.round(x_legacy, 8)}"
    )
    print(
        f"argon_config.run_cma:     {n_eval_local[0]:4d} evals  "
        f"f={f_local:.10g}  x={np.round(x_local, 8)}"
    )

    ok = (
        n_eval_legacy[0] == n_eval_local[0]
        and np.allclose(x_legacy, x_local, rtol=0, atol=0)
        and f_legacy == f_local
    )
    print("\nPARITY OK" if ok else "\nPARITY MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
