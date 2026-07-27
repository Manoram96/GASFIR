"""Shared configuration for the Argon step-1 benchmark.

Imported by both ``argon_step1_legacy.py`` (legacy numba env) and
``argon_step1_jax.py``, so the two runs see byte-identical pulses, bounds and
optimiser budgets.  Deliberately depends only on pandas/numpy (+ ``cma`` and
``scipy`` inside the optimiser helpers), so it imports cleanly in both
environments -- ``lmfit`` and ``numba`` exist only in the legacy env, ``jax``
only in the other.

Optimiser parity
----------------
The legacy side drives the *real* legacy pipeline: ``gasfir.retrieval.
run_global_search(..., method="cma")``.  The JAX side cannot import that module
(it pulls in ``lmfit`` and the numba kernels), so :func:`run_cma` below mirrors
that CMA-ES branch line for line -- same normalisation, same option set, same
ask/tell loop, same plateau rule.  ``check_cma_parity.py`` asserts the two
drivers agree on a synthetic objective.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "Data/Unprocessed/Ar_SAE.csv"

#: Dataset size.  Override with ``GASFIR_BENCH_N`` so both environments pick up
#: the same value from one place -- setting it on only one side would silently
#: compare different problems.  1040 rows match ``FILTER``.
N_POINTS = int(os.environ.get("GASFIR_BENCH_N", "20"))
SEED = 42


def results_path(name: str) -> Path:
    """Per-(N, grid) results filename, so runs do not clobber each other."""
    tag = f"n{N_POINTS}"
    if os.environ.get("GASFIR_BENCH_DTT"):
        tag += f"_dT{DTT:g}"
        tag += "_sparse" if SPARSE_SCHEDULE else "_uniform"
    return Path(__file__).resolve().parent / f"results_{name}_{tag}.json"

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

# scipy DE spends ``popsize * n_params`` evaluations on the initial population
# and the same again per generation, so 3 params x 15 x (1 + 6) = 315 lands
# within 5 % of CMA_MAXFEVALS.  Matching the *budget*, not the iteration count,
# is what makes the DE-vs-CMA wall clocks comparable.
DE_MAXITER = 6
DE_POPSIZE = 15

# Grid resolution.  Legacy's per-pulse sticky-min logic (kernels.py:910) settles
# on exactly these for a 200-990 nm set, so pinning them here keeps the two
# sides evaluating the same discretised model.  See HANDOFF.md
DT = 2.0
#: Excursion-time step.  ``GASFIR_BENCH_DTT`` overrides it, and setting
#: ``GASFIR_BENCH_SPARSE=0`` forces a uniform grid -- together these let a
#: convergence study drive the same scripts without editing this file.
DTT = float(os.environ.get("GASFIR_BENCH_DTT", "0.0625"))
REFINE = 2
DTT_SPARSE = None
T_SPARSE_THRESHOLD = 50.0

# 0.125/2 = 0.0625 till 5, then 0.125 till 10, 0.25 till 20, 0.5 till 40, and so on.
SPARSE_SCHEDULE = (
    (5.0, 0.125),
    (10.0, 0.25),
    (20.0, 0.5),
    (40.0, 1.0),
    (80.0, 2.0),
    (160.0, 4.0),
    (320.0, 8.0),
)
if os.environ.get("GASFIR_BENCH_SPARSE", "1") == "0":
    SPARSE_SCHEDULE = None

RELATIVE_SIGMA = 1e-2

#: Plateau rule, copied from ``retrieval.py:818-859``.
PLATEAU_THR = 0.005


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


def cma_options(n_vars, maxfevals=CMA_MAXFEVALS, seed=SEED):
    """The exact option set legacy uses for CMA-ES (``retrieval.py:785-807``).

    Every early-stopping heuristic is disabled so the run reaches the requested
    budget; convergence is judged from the f_best trace and the plateau rule
    instead.

    One deliberate addition: legacy leaves ``seed`` at its default of
    ``'time'``, which makes its CMA-ES run irreproducible.  A benchmark has to
    be repeatable, so the seed is pinned here and injected into the legacy run
    by a shim in ``argon_step1_legacy.py``.
    """
    import cma
    import numpy as np

    opts = cma.CMAOptions()
    opts["bounds"] = [[0.0] * n_vars, [1.0] * n_vars]
    opts["maxfevals"] = maxfevals
    opts["verbose"] = -9
    opts["verb_log"] = 0
    opts["popsize"] = 4 + int(3 * np.log(n_vars))
    opts["CMA_diagonal"] = 0
    opts["tolx"] = 0
    opts["tolfun"] = 0
    opts["tolstagnation"] = int(1e9)
    opts["tolconditioncov"] = 1e30
    opts["tolflatfitness"] = int(1e9)
    opts["maxiter"] = int(1e9)
    opts["seed"] = seed
    return opts


def run_cma(objective, x0_phys, n_data=1, maxfevals=CMA_MAXFEVALS,
            sigma0=CMA_SIGMA0, seed=SEED, verbose=True):
    """CMA-ES in normalised space, mirroring legacy's ``run_global_search``.

    Args:
        objective: ``f(theta_physical) -> chi2``.
        x0_phys: Starting point in physical units.
        n_data: Residual count minus free parameters, for the reduced-chi2
            print only -- the plateau rule is relative, so it cancels.
        maxfevals: Evaluation budget.
        sigma0: Initial step size, as a fraction of the unit box.
        seed: CMA-ES seed.
        verbose: Print the per-generation trace legacy prints.

    Returns:
        ``(best_x_phys, best_f, n_eval, trace)`` where ``trace`` is a list of
        ``(evaluations, elapsed_s, chi2_best)`` sampled once per generation --
        this is what makes the "time to a given chi2" plot possible.
    """
    import time

    import cma
    import numpy as np

    n_vars = len(VARY)
    opts = cma_options(n_vars, maxfevals=maxfevals, seed=seed)

    n_eval = [0]

    def obj_norm(u):
        n_eval[0] += 1
        return objective(denormalise(np.clip(u, 0.0, 1.0)))

    if verbose:
        print(f"\n  {'Gen':>5s}  {'Evals':>6s}  {'Budget':>7s}  "
              f"{'red-chi2 (best)':>16s}", flush=True)
        print(f"  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*16}", flush=True)

    plateau_win = max(20, maxfevals // 100)
    history: list[float] = []
    trace: list[tuple[int, float, float]] = []
    print_every = max(1, maxfevals // 50)

    es = cma.CMAEvolutionStrategy(normalise(x0_phys).tolist(), sigma0, opts)
    t0 = time.perf_counter()
    while not es.stop():
        X = es.ask()
        fit = [obj_norm(x) for x in X]
        es.tell(X, fit)

        chi2 = es.result.fbest
        gen = es.result.iterations
        trace.append((int(es.result.evaluations), time.perf_counter() - t0,
                      float(chi2)))
        if verbose and (gen == 1 or gen % print_every == 0):
            print(f"  {gen:5d}  {es.result.evaluations:6d}  "
                  f"{100.0*es.result.evaluations/maxfevals:6.1f}%  "
                  f"{chi2/n_data:16.4g}", flush=True)

        history.append(chi2 / n_data)
        if len(history) >= plateau_win:
            oldest = history[-plateau_win]
            if (oldest - history[-1]) / max(oldest, 1e-12) < PLATEAU_THR:
                if verbose:
                    print(f"\n  [CMA-ES] Plateau -- improvement < "
                          f"{PLATEAU_THR*100:.1f}% over {plateau_win} gens. "
                          f"Stopping at {es.result.evaluations} evals.",
                          flush=True)
                break

    return (denormalise(es.result.xbest), float(es.result.fbest), n_eval[0],
            trace)


def run_de(objective, maxiter=DE_MAXITER, popsize=DE_POPSIZE, seed=SEED,
           verbose=True):
    """Differential evolution over the physical box.

    Legacy's DE branch is not usable as a reference: ``retrieval.py:763`` hands
    ``differential_evolution`` the *physical* bounds while ``_scalar_objective``
    denormalises its argument, so legacy DE searches a box roughly ``width``
    times too large and its reported optimum is not in physical units.  This is
    a straightforward correct DE instead.  It only ever runs on the JAX side
    (legacy DE is impractically slow), so no parity claim is being made.

    Returns:
        ``(best_x_phys, best_f, n_eval, trace)``.
    """
    import time

    import numpy as np
    from scipy.optimize import differential_evolution

    n_eval = [0]
    best = [np.inf]
    trace: list[tuple[int, float, float]] = []
    t0 = [0.0]

    def wrapped(theta):
        n_eval[0] += 1
        f = objective(theta)
        if f < best[0]:
            best[0] = f
            trace.append((n_eval[0], time.perf_counter() - t0[0], float(f)))
        return f

    t0[0] = time.perf_counter()
    res = differential_evolution(
        wrapped,
        bounds=[BOUNDS[k] for k in VARY],
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-7,
        workers=1,
        seed=seed,
        polish=False,
        init="sobol",
    )
    if verbose:
        print(f"  DE finished: {n_eval[0]} evaluations, best {res.fun:.6e}",
              flush=True)
    return np.asarray(res.x), float(res.fun), n_eval[0], trace
