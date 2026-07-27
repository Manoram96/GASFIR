"""Step-1 (global search) timing for legacy GASFIR on the Argon dataset.

Run under the *legacy* environment:

    conda activate gasfir
    PYTHONPATH=/Users/manor/VSCode/gasfir/src python benchmarks/argon_step1_legacy.py

Deliberately measures only phase 1 of the retrieval pipeline -- no
least-squares polish, no emcee.  Writes ``benchmarks/results_legacy.json`` so
the JAX run can compare against identical pulses and an identical budget.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from gasfir.fitting import ret_residual_function
from gasfir.pulse import ret_pulse_from_pandas_table

HERE = Path(__file__).parent
ROOT = HERE.parent

N_POINTS = 100
SEED = 42
DE_MAXITER = 3  # small, fixed budget -- we extrapolate from cost/evaluation
DE_POPSIZE = 15

# Varied parameters and bounds, matching the legacy Argon retrieval setup.
# E_g and a1 are held fixed there, so they are not searched here either.
VARY = {
    "a0": (1.0, 40.0),
    "a2": (0.0, 5.0),
    "a3": (0.0, 5.0),
}
FIXED = {"E_g": 0.5791543, "a1": 4.4, "a4": 0.0, "a5": 1.0, "a6": 1.0, "αPol": 0.0}
START = {"a0": 16.4, "a2": 2.8, "a3": 2.6}


def main() -> None:
    df = pd.read_csv(ROOT / "Data/Unprocessed/Ar_SAE.csv")
    df = df.drop_duplicates(subset=["intens", "wavel", "cep", "FWHM_OC"])
    df = df.dropna(subset=["Y"]).reset_index(drop=True)
    sub = df.sample(n=N_POINTS, random_state=SEED).reset_index(drop=True)
    print(f"Argon: {len(df)} rows -> {len(sub)} sampled (seed {SEED})")
    print(f"  wavel  {sub.wavel.min():.0f}-{sub.wavel.max():.0f} nm")
    print(f"  intens {sub.intens.min():.1e}-{sub.intens.max():.1e} W/cm2")
    print(f"  FWHM   {sorted(sub.FWHM_OC.unique())} OC")

    sub["pulses"] = ret_pulse_from_pandas_table(sub)

    # ---- Layer-1 equivalent: legacy's one-off pulse precomputation ----
    t0 = time.perf_counter()
    residual_fn = ret_residual_function(sub, uncertainty_Nadiabatic=1e-2 * sub.Y.values)
    t_precompute = time.perf_counter() - t0
    print(f"\nprecompute (ret_residual_function): {t_precompute:.2f} s")

    import lmfit

    params = lmfit.Parameters()
    for k, v in FIXED.items():
        params.add(k, value=v, vary=False)
    for k, (lo, hi) in VARY.items():
        params.add(k, value=START[k], min=lo, max=hi, vary=True)

    # ---- warm up the JIT so the timing is steady-state, like the JAX side ----
    t0 = time.perf_counter()
    r0 = residual_fn(params)
    t_first = time.perf_counter() - t0
    print(f"first residual (incl. numba JIT):   {t_first:.2f} s")

    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        r = residual_fn(params)
    t_resid = (time.perf_counter() - t0) / n_rep
    print(f"residual, warm:                     {t_resid*1e3:.1f} ms "
          f"({len(r)} residuals)")
    print(f"chi2 at start: {float(np.sum(r**2)):.6e}")

    # ---- step 1: differential evolution, fixed budget ----
    var_names = list(VARY)
    bounds = [VARY[n] for n in var_names]
    n_eval = [0]

    def objective(theta):
        n_eval[0] += 1
        p = params.copy()
        for name, val in zip(var_names, theta):
            p[name].value = float(val)
        return float(np.sum(residual_fn(p) ** 2))

    print(f"\nDE: maxiter={DE_MAXITER}, popsize={DE_POPSIZE}, "
          f"{len(var_names)} params")
    t0 = time.perf_counter()
    res = differential_evolution(
        objective, bounds=bounds, maxiter=DE_MAXITER, popsize=DE_POPSIZE,
        tol=1e-7, workers=1, seed=SEED, polish=False, init="sobol",
    )
    t_de = time.perf_counter() - t0
    print(f"DE wall clock: {t_de:.1f} s over {n_eval[0]} evaluations "
          f"({t_de/max(n_eval[0],1)*1e3:.0f} ms/eval)")
    print(f"best chi2: {res.fun:.6e}  at {dict(zip(var_names, res.x))}")

    out = {
        "implementation": "legacy-numba",
        "n_points": int(len(sub)),
        "seed": SEED,
        "n_residuals": int(len(r)),
        "t_precompute_s": t_precompute,
        "t_first_residual_s": t_first,
        "t_residual_warm_s": t_resid,
        "de_maxiter": DE_MAXITER,
        "de_popsize": DE_POPSIZE,
        "de_n_eval": n_eval[0],
        "t_de_s": t_de,
        "t_per_eval_s": t_de / max(n_eval[0], 1),
        "chi2_best": float(res.fun),
        "best": {k: float(v) for k, v in zip(var_names, res.x)},
        "vary": {k: list(v) for k, v in VARY.items()},
        "fixed": FIXED,
        "start": START,
    }
    (HERE / "results_legacy.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE/'results_legacy.json'}")


if __name__ == "__main__":
    main()
