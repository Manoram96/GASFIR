"""Shared configuration for the Argon step-1 benchmark.

Imported by both ``argon_step1_legacy.py`` (legacy numba env) and
``argon_step1_jax.py``, so the two runs see byte-identical pulses, bounds and
optimiser budgets.  Deliberately depends only on pandas/numpy.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "Data/Unprocessed/Ar_SAE.csv"

N_POINTS = 20
SEED = 42

#: All 2-cycle pulses below 1000 nm.
FILTER = "FWHM_OC == 2 and wavel < 1000"

# Argon parameters.  E_g and a1 held fixed, matching the legacy retrieval setup.
VARY = ["a0", "a2", "a3"]
BOUNDS = {"a0": (1.0, 40.0), "a2": (0.0, 5.0), "a3": (0.0, 5.0)}
FIXED = {"E_g": 0.5791543, "a1": 4.4, "a4": 0.0, "a5": 1.0, "a6": 1.0}
START = {"a0": 16.4, "a2": 2.8, "a3": 2.6}

#: Identical evaluation budget on both sides, so wall clock compares directly.
CMA_MAXFEVALS = 300
CMA_SIGMA0 = 0.3
DE_MAXITER = 8
DE_POPSIZE = 15

RELATIVE_SIGMA = 1e-2


def load_sample():
    """The 20 benchmark rows.  Identical in both environments."""
    import pandas as pd

    df = pd.read_csv(CSV)
    df = df.drop_duplicates(subset=["intens", "wavel", "cep", "FWHM_OC"])
    df = df.dropna(subset=["Y"])
    df = df.query(FILTER)
    return df.sample(n=N_POINTS, random_state=SEED).reset_index(drop=True)


def normalise(theta):
    """Map physical parameters to ``[0, 1]^n``.

    CMA-ES starts with an isotropic search, so raw bounds that differ by orders
    of magnitude (``a0`` spans 39, ``a2`` spans 5) would leave the wide
    dimensions barely explored.  Legacy normalises for the same reason
    (``retrieval.py:725``); doing it identically here keeps the comparison fair.
    """
    import numpy as np

    lo = np.array([BOUNDS[k][0] for k in VARY])
    hi = np.array([BOUNDS[k][1] for k in VARY])
    return (np.asarray(theta) - lo) / (hi - lo)


def denormalise(u):
    import numpy as np

    lo = np.array([BOUNDS[k][0] for k in VARY])
    hi = np.array([BOUNDS[k][1] for k in VARY])
    return lo + np.asarray(u) * (hi - lo)


def run_cma(objective, x0_phys, maxfevals=CMA_MAXFEVALS, sigma0=CMA_SIGMA0,
            seed=SEED):
    """CMA-ES in normalised space.  Returns ``(best_x_phys, best_f, n_eval)``."""
    import cma
    import numpy as np

    n_eval = [0]

    def obj_norm(u):
        n_eval[0] += 1
        return objective(denormalise(np.clip(u, 0.0, 1.0)))

    opts = cma.CMAOptions()
    opts["bounds"] = [[0.0] * len(VARY), [1.0] * len(VARY)]
    opts["maxfevals"] = maxfevals
    opts["verbose"] = -9
    opts["verb_log"] = 0
    opts["seed"] = seed

    es = cma.CMAEvolutionStrategy(normalise(x0_phys).tolist(), sigma0, opts)
    es.optimize(obj_norm)
    return denormalise(es.result.xbest), float(es.result.fbest), n_eval[0]
