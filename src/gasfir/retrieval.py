"""Systematic nonlinear regression pipeline for GASFIR parameter retrieval.

Three-phase pipeline
--------------------
1. **Global search** — :func:`run_global_search`
   CMA-ES (default, ``cma`` package) or Differential Evolution (scipy,
   ``workers=-1``).  Finds the basin of attraction robustly without a good
   initial guess.

2. **Local polish** — :func:`run_local_polish`
   Levenberg–Marquardt least squares (lmfit).  Takes the DE/CMA-ES output and
   converges to the precise minimum quickly.

3. **Uncertainty quantification** — :func:`run_mcmc`
   ``emcee`` MCMC.  Samples the posterior and reports credible intervals.
   Supports an optional ``multiprocessing.Pool`` for walker-level parallelism.

Parallelisation notes
---------------------
The GASFIR kernel (``get_diabatic_ionization_probability_batch``) already
parallelises over pulses via Numba ``prange``, using all available CPU cores.
This is the dominant speedup for typical datasets.

For emcee, walker-level parallelism via ``multiprocessing.Pool`` is available
through the ``pool`` parameter of :func:`run_mcmc`.  Each worker process runs
the Numba kernel serially (``NUMBA_NUM_THREADS=1`` is set automatically in
workers); the overall CPU utilisation is comparable.  The pool approach
helps when *nwalkers ≫ ncores* and each individual kernel call is fast.

For differential evolution, ``scipy.optimize.differential_evolution`` is used
with ``workers=1`` by default (Numba handles inner-loop parallelism).  Passing
``workers=-1`` enables scipy's process-level parallelism, which can help when
individual residual evaluations are slow.

Typical usage
-------------
::

    from gasfir import create_pulse, ret_pulse_from_pandas_table
    from gasfir.retrieval import RetrievalConfig, retrieve

    data = pd.read_csv("my_data.csv")
    data["pulses"] = ret_pulse_from_pandas_table(data)

    cfg = RetrievalConfig(medium_name="H_SFA", output_dir="results/H_SFA")
    result = retrieve(data_NA=data, config=cfg)
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    import lmfit
    from lmfit.minimizer import MinimizerResult

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import differential_evolution

try:
    import lmfit
    from lmfit.minimizer import MinimizerResult
    _HAS_LMFIT = True
except ImportError:
    lmfit = None  # type: ignore[assignment]
    _HAS_LMFIT = False
    # MinimizerResult is intentionally left undefined when lmfit is absent.
    # Accessing it raises NameError rather than the silent TypeError that
    # `isinstance(x, None)` would produce.

try:
    import emcee
    _HAS_EMCEE = True
except ImportError:
    emcee = None  # type: ignore[assignment]
    _HAS_EMCEE = False

try:
    from tqdm.auto import tqdm
    _HAS_TQDM = True
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable
    _HAS_TQDM = False

from .fitting import ret_residual_function
from ._parameter_store import get_parameters

_log = logging.getLogger(__name__)

_RETRIEVAL_INSTALL_HINT = (
    "Install the retrieval extras with:  pip install gasfir[retrieval]"
)


def _require_lmfit() -> None:
    """Raise a helpful ImportError if lmfit is not installed."""
    if not _HAS_LMFIT:
        raise ImportError(
            "lmfit is required for parameter fitting and retrieval. "
            + _RETRIEVAL_INSTALL_HINT
        )


# ---------------------------------------------------------------------------
# Optional dependency: CMA-ES
# ---------------------------------------------------------------------------
try:
    import cma  # type: ignore[import]
    _HAS_CMA = True
except ImportError:
    _HAS_CMA = False


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    """Print a bold section header to stdout."""
    bar = "═" * 62
    print(f"\n{bar}", flush=True)
    print(f"  {title}", flush=True)
    print(bar, flush=True)


def _build_emcee_minimizer_result(
    params: lmfit.Parameters,
    var_names: List[str],
    flat_samples: npt.NDArray[np.float64],
    ndata: int,
    n_walkers: int,
    n_steps: int,
    chisqr: float,
) -> MinimizerResult:
    """Wrap emcee output in an lmfit MinimizerResult for full fit_report() support.

    Sets ``stderr`` on each varied parameter to the posterior standard deviation
    and populates ``flatchain`` as a DataFrame so lmfit corner/trace plotting works.

    Args:
        params: Parameters at the emcee median (stderr already set by run_mcmc).
        var_names: Ordered list of varied parameter names.
        flat_samples: Flattened MCMC chain, shape (n_samples, ndim).
        ndata: Number of data points used in the fit.
        n_walkers: Number of emcee walkers.
        n_steps: Total MCMC steps per walker.
        chisqr: Sum of squared residuals at the median parameter values.

    Returns:
        A :class:`lmfit.minimizer.MinimizerResult` ready for ``lmfit.fit_report()``.
    """
    nvarys = len(var_names)

    covar = (
        np.cov(flat_samples, rowvar=False)
        if flat_samples.ndim == 2 and flat_samples.shape[1] > 1
        else None
    )

    # Build correlation dicts on each parameter (used by fit_report)
    p = params.copy()
    if covar is not None:
        stds = np.sqrt(np.diag(covar))
        for i, name in enumerate(var_names):
            p[name].correl = {
                var_names[j]: float(covar[i, j] / (stds[i] * stds[j]))
                for j in range(nvarys) if j != i
            }

    redchi = chisqr / max(ndata - nvarys, 1)
    aic    = chisqr + 2 * nvarys
    bic    = chisqr + nvarys * float(np.log(ndata))

    result = MinimizerResult()
    result.method    = "emcee"
    result.var_names = var_names
    result.params    = p
    result.covar     = covar
    result.nvarys    = nvarys
    result.ndata     = ndata
    result.nfev      = n_walkers * n_steps
    result.success   = True
    result.errorbars = True
    result.chisqr    = chisqr
    result.redchi    = redchi
    result.aic       = aic
    result.bic       = bic
    result.residual  = np.array([])   # individual residuals not retained

    try:
        result.flatchain = pd.DataFrame(flat_samples, columns=var_names)
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    """All settings for the three-phase retrieval pipeline.

    Args:
        medium_name: Name used to look up initial parameters via
            :func:`~gasfir.get_parameters` (if ``initial_params`` is ``None``)
            and as the stem for output file names.
        output_dir: Directory where JSON results, HDF5 chains, and
            LaTeX/corner outputs are written.
        initial_params: Explicit initial parameter dict.  If ``None``,
            :func:`~gasfir.get_parameters(medium_name)` is used.
        fixed_params: Names of parameters to hold fixed (not varied).
            ``E_g`` and ``m_eff`` are fixed by default for non-crystal media.
        relative_bound: Half-width of parameter bounds as a multiple of
            |initial value|.  Default 2.0 means the search range is
            ``[val - 2|val|, val + 2|val|]``.
        is_crystal: If ``True``, ``m_eff`` is also varied and ``a0_per_au3``
            is converted to ``a0`` using the lattice constant.
        simultaneous: If ``True``, load and concatenate quasi-static residuals.
        dt: Coarse time step for pulse pre-computation (a.u.).
        dT: Fine time step for pulse pre-computation (a.u.).
        ret_electron_density: Pass ``True`` to fit electron density instead of
            ionization probability.
        global_method: ``"differential_evolution"`` or ``"cma"``.
        de_workers: Number of workers for differential evolution.  ``-1``
            uses all cores.  ``1`` (default) lets Numba handle intra-call
            parallelism.
        de_maxiter: Maximum iterations for differential evolution.
        de_tol: Convergence tolerance for differential evolution.
        de_popsize: Population size multiplier for differential evolution.
        cma_sigma0: Initial step size for CMA-ES.
        cma_maxiter: Maximum function evaluations for CMA-ES.
        ls_method: lmfit method for local polish (e.g. ``"least_squares"``,
            ``"leastsq"``).
        emcee_nwalkers: Number of MCMC walkers (must be even and ≥ 2×ndim).
            ``None`` → ``max(32, 4×ndim)``.
        emcee_nsteps: Total MCMC steps per walker.
        emcee_burn_fraction: Fraction of chain discarded as burn-in if
            autocorrelation time estimation fails.
        emcee_thin: Thinning factor applied when drawing flat samples.
        emcee_max_autocorr_loops: Maximum auto-correction loops (re-centre
            bounds and restart MCMC if parameters drift).
        emcee_pool: Optional ``multiprocessing.Pool``-compatible object
            passed to :class:`emcee.EnsembleSampler`.  ``None`` (default)
            uses Numba thread-level parallelism instead.
        trial_run: If ``True``, run DE and MCMC with minimal iterations for
            a quick sanity check.
    """

    medium_name: str = "unknown"
    output_dir: Union[str, Path] = "."
    initial_params: Optional[Dict[str, float]] = None
    fixed_params: Optional[List[str]] = None
    relative_bound: float = 2.0
    is_crystal: bool = False
    simultaneous: bool = False
    dt: float = 4.0
    dT: float = 0.25
    ret_electron_density: bool = False
    # --- global search ---
    global_method: str = "cma"
    de_workers: int = 1
    de_maxiter: int = 1000
    de_tol: float = 1e-7
    de_popsize: int = 15
    cma_sigma0: float = 0.3
    cma_maxiter: int = 10_000
    # --- local polish ---
    ls_method: str = "least_squares"
    # --- emcee ---
    emcee_nwalkers: Optional[int] = None
    emcee_nsteps: int = 3000
    emcee_burn_fraction: float = 0.3
    emcee_thin: int = 10
    emcee_max_autocorr_loops: int = 5
    emcee_pool: Optional[object] = field(default=None, repr=False)
    trial_run: bool = False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    """Full results from a retrieval run.

    Attributes:
        params: Final lmfit Parameters with best-fit values and (after MCMC)
            ``stderr`` attributes set to posterior standard deviations.
        var_names: Names of the varied parameters.
        chisqr: Sum of squared residuals at the best-fit point.
        redchi: Reduced chi-squared.
        ndata: Number of data points used in the fit.
        nvarys: Number of varied parameters.
        covar: Covariance matrix from the MCMC posterior.
        flat_samples: Flattened MCMC chain (shape: ``(n_samples, ndim)``).
        lnprob: Log-probability for each flat sample.
        val_stats: Out-of-sample validation statistics keyed by subset name.
        de_result: Raw scipy DE result (or ``None``).
        ls_result: Raw lmfit least-squares result (or ``None``).
        method: Comma-separated list of phases that were run.
    """

    params: lmfit.Parameters
    var_names: List[str]
    chisqr: float = 0.0
    redchi: float = 0.0
    ndata: int = 0
    nvarys: int = 0
    covar: Optional[npt.NDArray[np.float64]] = None
    flat_samples: Optional[npt.NDArray[np.float64]] = None
    lnprob: Optional[npt.NDArray[np.float64]] = None
    val_stats: Dict = field(default_factory=dict)
    de_result: object = field(default=None, repr=False)
    ls_result: object = field(default=None, repr=False)
    method: str = "emcee"


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_result(result: RetrievalResult, path: Union[str, Path]) -> None:
    """Serialise a :class:`RetrievalResult` to a JSON file.

    Args:
        result: The retrieval result to save.
        path: Output file path (will be created/overwritten).
    """
    path = Path(path)
    covar_list = result.covar.tolist() if result.covar is not None else None
    payload = {
        "params": json.loads(result.params.dumps()),
        "var_names": result.var_names,
        "chisqr": result.chisqr,
        "redchi": result.redchi,
        "ndata": result.ndata,
        "nvarys": result.nvarys,
        "covar": covar_list,
        "val_stats": result.val_stats,
        "method": result.method,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=4)
    _log.info("Result saved to %s", path)


def load_result(path: Union[str, Path]) -> RetrievalResult:
    """Load a :class:`RetrievalResult` from a JSON file written by :func:`save_result`.

    Args:
        path: Path to the JSON file.

    Returns:
        A :class:`RetrievalResult` with ``flat_samples`` and ``lnprob`` set to
        ``None`` (they are not persisted in JSON; reload the HDF5 chain for
        those).
    """
    with open(path) as fh:
        data = json.load(fh)
    params = lmfit.Parameters()
    params.loads(json.dumps(data["params"]))
    result = RetrievalResult(
        params=params,
        var_names=data.get("var_names", []),
        chisqr=data.get("chisqr", 0.0),
        redchi=data.get("redchi", 0.0),
        ndata=data.get("ndata", 0),
        nvarys=data.get("nvarys", 0),
        covar=np.array(data["covar"]) if data.get("covar") is not None else None,
        val_stats=data.get("val_stats", {}),
        method=data.get("method", "unknown"),
    )
    return result


# ---------------------------------------------------------------------------
# Parameter setup
# ---------------------------------------------------------------------------

def setup_parameters(
    params_dict: Dict[str, float],
    relative_bound: float = 2.0,
    fixed_params: Optional[List[str]] = None,
    is_crystal: bool = False,
) -> lmfit.Parameters:
    """Build a bounded :class:`lmfit.Parameters` object from a raw dict.

    Args:
        params_dict: Initial parameter values (e.g. from
            :func:`~gasfir.get_parameters`).
        relative_bound: Half-width of the search range as a multiple of
            ``|value|``.  A value of 2.0 means the range spans
            ``[val - 2|val|, val + 2|val|]``.
        fixed_params: Names of parameters to hold fixed.  Defaults to
            ``["E_g"]`` for atomic/molecular media.  For crystals (``is_crystal=True``)
            only explicitly listed names are fixed.
        is_crystal: When ``True``, ``m_eff`` is treated as a free parameter
            and ``a0_per_au3`` is converted to ``a0`` via the lattice constant.

    Returns:
        A :class:`lmfit.Parameters` instance with bounds set.
    """
    _require_lmfit()

    if fixed_params is None:
        fixed_params = [] if is_crystal else ["E_g", "m_eff"]

    params = lmfit.Parameters()

    for name, val in params_dict.items():
        if name == "lattice_constant_au":
            continue  # derived constant, not a fit parameter

        if name in fixed_params:
            params.add(name, value=val, vary=False)
            continue

        # Crystal: convert a0_per_au3 → a0 in atomic units
        if name == "a0_per_au3" and is_crystal:
            lat = params_dict.get("lattice_constant_au", 1.0)
            a0 = val * lat**3
            offset = relative_bound * abs(a0)
            params.add(
                "a0", value=a0, vary=True,
                min=max(1e-8, a0 - offset), max=a0 + offset,
            )
            continue

        offset = relative_bound * abs(val)
        if offset == 0.0:
            val = 1e-6
            offset = 4.0

        if name == "a4":
            if float(val) == 0.0:
                params.add(name, value=val, vary=False)
            else:
                lb = max(-5.0, val - offset)
                ub = min(5.0, val + offset)
                if is_crystal:
                    lb = max(-1.0, val - offset)
                params.add(name, value=val, vary=True, min=lb, max=ub)
        elif name in ("a0", "a1"):
            params.add(
                name, value=val, vary=True,
                min=max(1e-8, val - offset),
                max=min(1e3, val + offset),
            )
        else:
            params.add(name, value=val, vary=True, min=val - offset, max=val + offset)

    return params


# ---------------------------------------------------------------------------
# Statistical regularisation
# ---------------------------------------------------------------------------

def get_cleanest_value(
    mcmc_median: float,
    mcmc_err: float,
    initial_val: Optional[float] = None,
) -> float:
    """Return the statistically cleanest representative value in the 1-σ interval.

    Priority:
    1. ``initial_val`` if it falls within ``[median - err, median + err]``.
    2. ``0.0`` if zero is contained in the interval.
    3. The number with the fewest significant figures inside the interval.
    4. ``mcmc_median`` as a fallback.

    Args:
        mcmc_median: Median of the posterior sample.
        mcmc_err: Standard deviation of the posterior sample (1-σ).
        initial_val: Prior best estimate (e.g. the stored parameter value).
            Pass ``None`` when there is no prior.

    Returns:
        The cleanest representative value within the 1-σ interval.
    """
    low = mcmc_median - mcmc_err
    high = mcmc_median + mcmc_err

    if initial_val is not None and low <= initial_val <= high:
        return initial_val
    if low <= 0.0 <= high:
        return 0.0
    for sig in range(1, 15):
        fmt = "{:." + str(sig) + "g}"
        for candidate in (
            float(fmt.format(mcmc_median)),
            float(fmt.format(low)),
            float(fmt.format(high)),
        ):
            if low <= candidate <= high:
                return candidate
    return mcmc_median


# ---------------------------------------------------------------------------
# Safe residual wrapper
# ---------------------------------------------------------------------------

def _make_safe_residual(
    base_fn: Callable[[lmfit.Parameters], npt.NDArray[np.float64]],
) -> Callable[[lmfit.Parameters], npt.NDArray[np.float64]]:
    """Wrap a residual function to replace NaN/Inf with large finite values.

    Args:
        base_fn: The original residual function.

    Returns:
        A wrapped callable with the same signature that never returns NaN or
        infinite values, making it safe for all optimisers.
    """
    def safe_fn(params: lmfit.Parameters) -> npt.NDArray[np.float64]:
        res = np.asarray(base_fn(params))
        valid = np.isfinite(res)
        penalty = min(np.max(np.abs(res[valid])) * 10, 1e100) if np.any(valid) else 200.0
        return np.clip(np.nan_to_num(res, nan=penalty, posinf=penalty, neginf=-penalty), -1e100, 1e100)

    return safe_fn


# ---------------------------------------------------------------------------
# Picklable log-probability for emcee
# ---------------------------------------------------------------------------

class _LogProbability:
    """Picklable callable wrapping a GASFIR residual function for emcee.

    Using a class (rather than a closure) ensures the object is picklable
    across ``multiprocessing.Pool`` workers, which require all callables and
    their captured state to be picklable.

    Attributes:
        var_names: Ordered list of varied parameter names.
        bounds: Dict ``{name: (min, max)}`` for each varied parameter.
        params_template: A :class:`lmfit.Parameters` template that is cloned
            on each call to avoid race conditions.
    """

    def __init__(
        self,
        residual_fn: Callable,
        var_names: List[str],
        params: lmfit.Parameters,
    ) -> None:
        self._residual_fn = residual_fn
        self.var_names = var_names
        self.bounds = {
            name: (params[name].min, params[name].max)
            for name in var_names
        }
        self._params_template = params

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Evaluate log-probability at walker position *theta*.

        Args:
            theta: 1-D array of parameter values in the order of
                ``self.var_names``.

        Returns:
            Log-probability value (``-inf`` for out-of-bounds walkers).
        """
        p = self._params_template.copy()
        for name, val in zip(self.var_names, theta):
            lo, hi = self.bounds[name]
            if not (lo <= val <= hi):
                return -np.inf
            p[name].value = val

        resid = self._residual_fn(p)
        if np.any(np.abs(resid) >= 1e99):
            return -np.inf
        return float(-0.5 * np.sum(resid**2))


# ---------------------------------------------------------------------------
# Phase 1 — global search
# ---------------------------------------------------------------------------

def run_global_search(
    residual_fn: Callable,
    params: lmfit.Parameters,
    method: str = "differential_evolution",
    de_workers: int = 1,
    de_maxiter: int = 1000,
    de_tol: float = 1e-7,
    de_popsize: int = 15,
    cma_sigma0: float = 0.3,
    cma_maxiter: int = 10_000,
    trial_run: bool = False,
) -> lmfit.Parameters:
    """Global parameter search using Differential Evolution or CMA-ES.

    The result is used as the starting point for :func:`run_local_polish`.

    Args:
        residual_fn: Callable ``f(params) -> residual_array``.
        params: Starting :class:`lmfit.Parameters` with bounds set.
        method: ``"differential_evolution"`` or ``"cma"``.
        de_workers: Workers for DE.  ``1`` → Numba parallelism handles
            the inner loop.  ``-1`` → all cores for process-level DE.
        de_maxiter: Maximum DE iterations.
        de_tol: DE convergence tolerance.
        de_popsize: DE population multiplier.
        cma_sigma0: Initial step size for CMA-ES (relative to bounds width).
        cma_maxiter: Maximum CMA-ES function evaluations.
        trial_run: Use a very small budget for quick testing.

    Returns:
        Updated :class:`lmfit.Parameters` with values set to the global
        search optimum.

    Raises:
        ImportError: If ``method="cma"`` but the ``cma`` package is not
            installed.
        ValueError: If ``method`` is not recognised.
    """
    var_names = [n for n in params if params[n].vary]
    bounds = [(params[n].min, params[n].max) for n in var_names]

    def _scalar_objective(theta: npt.NDArray) -> float:
        p = params.copy()
        for name, val in zip(var_names, theta):
            p[name].value = val
        return float(np.sum(residual_fn(p) ** 2))

    if method == "differential_evolution":
        _log.info("Phase 1: Differential Evolution (workers=%d)", de_workers)
        maxiter = 10 if trial_run else de_maxiter
        de_res = differential_evolution(
            _scalar_objective,
            bounds=bounds,
            maxiter=maxiter,
            tol=de_tol,
            popsize=de_popsize,
            workers=de_workers,
            seed=42,
            polish=False,
        )
        _log.info("DE finished: success=%s  f=%g", de_res.success, de_res.fun)
        for name, val in zip(var_names, de_res.x):
            params[name].value = val
        return params, de_res

    if method == "cma":
        if not _HAS_CMA:
            raise ImportError(
                "The 'cma' package is required for CMA-ES. "
                "Install it with:  pip install cma"
            )
        _log.info("Phase 1: CMA-ES (sigma0=%.3g)", cma_sigma0)
        x0 = np.array([params[n].value for n in var_names])
        # Scale sigma0 by the bounds width
        scaled_sigma = cma_sigma0 * np.mean([hi - lo for lo, hi in bounds])
        opts = cma.CMAOptions()
        opts["bounds"] = [list(lo for lo, _ in bounds), list(hi for _, hi in bounds)]
        opts["maxfevals"] = 100 if trial_run else cma_maxiter
        opts["verbose"] = 1   # print progress every generation
        opts["verb_log"] = 0  # disable log files
        es = cma.CMAEvolutionStrategy(x0, scaled_sigma, opts)
        es.optimize(_scalar_objective, callback=lambda es: print(
            f"  CMA-ES gen {es.result.iterations:4d} | "
            f"evals {es.result.evaluations:6d} | "
            f"f_best = {es.result.fbest:.6g}",
            flush=True,
        ))
        best_x = es.result.xbest
        _log.info("CMA-ES finished: f=%g  evals=%d", es.result.fbest, es.result.evaluations)
        for name, val in zip(var_names, best_x):
            params[name].value = val
        return params, es.result

    raise ValueError(f"Unknown global_method '{method}'. Choose 'differential_evolution' or 'cma'.")


# ---------------------------------------------------------------------------
# Phase 2 — local polish
# ---------------------------------------------------------------------------

def run_local_polish(
    residual_fn: Callable,
    params: lmfit.Parameters,
    method: str = "least_squares",
) -> Tuple[lmfit.Parameters, MinimizerResult]:
    """Locally polish the global-search result with Levenberg–Marquardt.

    Args:
        residual_fn: Callable ``f(params) -> residual_array``.
        params: :class:`lmfit.Parameters` at the global search optimum.
        method: lmfit minimisation method.  ``"least_squares"`` is recommended
            as it handles bounds natively.

    Returns:
        Tuple of (updated params, :class:`lmfit.MinimizerResult`).
    """
    _require_lmfit()
    _log.info("Phase 2: Local polish with %s", method)
    print(f"  [LS] Starting {method} …", flush=True)

    _ls_iter = [0]

    def _iter_cb(params, iter_num, resid, **kw):
        _ls_iter[0] = iter_num
        if iter_num % 10 == 0:
            print(
                f"  [LS] iter {iter_num:4d} | "
                f"‖resid‖ = {float(np.sum(resid**2)):.6g}",
                flush=True,
            )

    mini = lmfit.Minimizer(residual_fn, params, nan_policy="omit",
                           iter_cb=_iter_cb)
    ls_result = mini.minimize(method=method)
    print(
        f"  [LS] done — {_ls_iter[0]} iters | "
        f"success={ls_result.success} | redchi={ls_result.redchi:.4g}",
        flush=True,
    )
    _log.info(
        "LS finished: success=%s  redchi=%.4g",
        ls_result.success, ls_result.redchi,
    )
    return ls_result.params, ls_result


# ---------------------------------------------------------------------------
# Phase 3 — MCMC
# ---------------------------------------------------------------------------

def run_mcmc(
    residual_fn: Callable,
    params: lmfit.Parameters,
    n_steps: int = 3000,
    n_walkers: Optional[int] = None,
    burn_fraction: float = 0.3,
    thin: int = 10,
    backend_path: Optional[Union[str, Path]] = None,
    pool: Optional[object] = None,
    max_autocorr_loops: int = 5,
    initial_stored_params: Optional[Dict[str, float]] = None,
    trial_run: bool = False,
) -> Tuple[lmfit.Parameters, npt.NDArray, npt.NDArray, object]:
    """Run emcee MCMC and return posterior summary.

    Wraps the residual function in a log-probability callable, runs emcee
    with optional HDF5 chain persistence and auto-correction for parameter
    drift.

    Args:
        residual_fn: Safe residual callable ``f(params) -> array``.
        params: :class:`lmfit.Parameters` at the local-polish optimum.
        n_steps: Total MCMC steps per walker.
        n_walkers: Number of walkers.  ``None`` → ``max(32, 4 × ndim)``.
        burn_fraction: Fraction of chain used as burn-in when autocorrelation
            estimation fails.
        thin: Thinning factor for flat samples.
        backend_path: HDF5 file for chain persistence.  Pass ``None`` to
            skip persistence.
        pool: Optional ``multiprocessing.Pool`` for walker-level parallelism.
            Pass ``None`` (default) to rely on Numba intra-call parallelism.
        max_autocorr_loops: Number of auto-correction cycles (re-centre
            bounds around drifted parameters and restart).
        initial_stored_params: Original parameter dict used as the reference
            for drift detection (passed to :func:`get_cleanest_value`).
        trial_run: Use a very small step count for quick testing.

    Returns:
        ``(final_params, flat_samples, lnprob, sampler)`` where
        *final_params* has ``stderr`` set to posterior standard deviations and
        values snapped to clean estimates via :func:`get_cleanest_value`.
    """
    _require_lmfit()
    if not _HAS_EMCEE:
        raise ImportError(
            "emcee is required for MCMC sampling. " + _RETRIEVAL_INSTALL_HINT
        )

    var_names = sorted([n for n in params if params[n].vary])
    ndim = len(var_names)
    if n_walkers is None:
        n_walkers = max(32, 4 * ndim)
    # emcee requires n_walkers > 2 × ndim; also enforce even
    n_walkers = max(n_walkers, 2 * ndim + 2)
    n_walkers = n_walkers + (n_walkers % 2)
    steps = 20 if trial_run else n_steps
    stored = initial_stored_params or {}

    log_prob = _LogProbability(residual_fn, var_names, params)

    _log.info(
        "Phase 3: emcee  ndim=%d  nwalkers=%d  steps=%d  pool=%s",
        ndim, n_walkers, steps, "yes" if pool else "no",
    )

    # ----- auto-correction loop -----
    final_params = params.copy()
    flat_samples: npt.NDArray = np.empty(0)
    lnprob_arr: npt.NDArray = np.empty(0)
    sampler: Optional[object] = None

    for loop in range(max_autocorr_loops):
        _log.info("MCMC auto-correction loop %d/%d", loop + 1, max_autocorr_loops)

        # Refresh log_prob with current bounds
        log_prob = _LogProbability(residual_fn, var_names, final_params)

        # HDF5 backend
        backend: Optional[emcee.backends.HDFBackend] = None
        if backend_path is not None:
            bp = Path(backend_path)
            bp.parent.mkdir(parents=True, exist_ok=True)
            backend = emcee.backends.HDFBackend(str(bp))

        # Determine initial state
        if (
            loop == 0
            and backend is not None
            and bp.exists()
            and backend.iteration > 0
            and backend.shape == (n_walkers, ndim)
        ):
            _log.info("Resuming from existing chain at step %d", backend.iteration)
            initial_state = backend.get_last_sample()
            remaining = max(0, steps - backend.iteration)
        else:
            if backend is not None:
                backend.reset(n_walkers, ndim)
            x0 = np.array([final_params[n].value for n in var_names])
            initial_state = x0 + 1e-4 * np.random.default_rng(42 + loop).standard_normal(
                (n_walkers, ndim)
            )
            remaining = steps

        sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob, backend=backend, pool=pool)

        if remaining > 0:
            with tqdm(total=remaining, desc=f"emcee loop {loop+1}", unit="step") as pbar:
                for _ in sampler.sample(initial_state, iterations=remaining):
                    pbar.update(1)

        # Autocorrelation-based burn-in
        try:
            tau = sampler.get_autocorr_time(quiet=True)
            burnin = int(2 * np.max(tau))
            thin_auto = max(1, int(0.5 * np.min(tau)))
        except Exception:  # emcee.autocorr.AutocorrError or chain too short
            n_stored = sampler.get_chain().shape[0]
            burnin = max(0, int(n_stored * burn_fraction))
            thin_auto = thin

        n_stored = sampler.get_chain().shape[0]
        burnin = min(burnin, n_stored // 2)

        flat_samples = sampler.get_chain(discard=burnin, thin=thin_auto, flat=True)
        lnprob_arr = sampler.get_log_prob(discard=burnin, thin=thin_auto, flat=True)

        if len(flat_samples) == 0:
            _log.warning("Empty flat samples — chain too short. Proceeding without thinning.")
            flat_samples = sampler.get_chain(flat=True)
            lnprob_arr = sampler.get_log_prob(flat=True)

        # Drift detection and snapping
        all_stable = True
        next_params = final_params.copy()
        _log.info("Drift analysis:")
        for i, name in enumerate(var_names):
            median = float(np.median(flat_samples[:, i]))
            sigma = float(np.std(flat_samples[:, i]))
            init = stored.get(name)
            clean = get_cleanest_value(median, sigma, init)
            next_params[name].value = clean
            next_params[name].stderr = sigma
            if init is not None and clean != init:
                _log.info("  DRIFT  %s: %.4g → %.4g  (σ=%.2g)", name, init, clean, sigma)
                all_stable = False
            else:
                _log.info("  STABLE %s: %.4g  (σ=%.2g)", name, clean, sigma)

        final_params = next_params

        if all_stable or loop == max_autocorr_loops - 1:
            if not all_stable:
                _log.warning("Max autocorrection loops reached; using current best.")
            else:
                _log.info("Convergence confirmed — all parameters stable.")
            break

    # Copy fixed params
    for name in params:
        if not params[name].vary:
            final_params[name].value = params[name].value

    assert sampler is not None
    return final_params, flat_samples, lnprob_arr, sampler


# ---------------------------------------------------------------------------
# Validation metrics
# ---------------------------------------------------------------------------

def compute_validation_metrics(
    result_params: lmfit.Parameters,
    validation_df: pd.DataFrame,
    uncertainty: float = 5e-2,
    dt: float = 4.0,
    dT: float = 0.25,
    ret_electron_density: bool = False,
) -> Dict[str, float]:
    """Compute chi-squared and RMSE for an out-of-sample validation set.

    Args:
        result_params: Best-fit parameters.
        validation_df: DataFrame with ``"pulses"`` and ``"Y"`` columns.
        uncertainty: Fractional uncertainty (applied as ``uncertainty × Y``).
        dt: Coarse time step for the kernel.
        dT: Fine time step for the kernel.
        ret_electron_density: Pass ``True`` to use electron density.

    Returns:
        Dict with keys ``"N"``, ``"chisqr"``, ``"redchi"``, ``"rmse"``.
    """
    uncert_arr = uncertainty * validation_df["Y"].to_numpy()
    val_fn = ret_residual_function(
        validation_df, uncert_arr, None, None,
        dt=dt, dT=dT, ret_electron_density=ret_electron_density,
    )
    resid = np.asarray(val_fn(result_params))
    chisqr = float(np.sum(resid**2))
    n = len(validation_df)
    rmse = float(np.sqrt(np.mean((resid * uncert_arr)**2)))
    return {"N": n, "chisqr": chisqr, "redchi": chisqr / n, "rmse": rmse}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def retrieve(
    data_NA: pd.DataFrame,
    config: RetrievalConfig,
    uncertainty_NA: Optional[npt.NDArray[np.float64]] = None,
    data_QS: Optional[pd.DataFrame] = None,
    uncertainty_QS: Optional[Union[npt.NDArray[np.float64], float]] = None,
    data_validation: Optional[pd.DataFrame] = None,
    run_phases: Tuple[bool, bool, bool] = (True, True, True),
) -> RetrievalResult:
    """Run the full DE/CMA-ES → least_squares → emcee retrieval pipeline.

    Args:
        data_NA: Training DataFrame with ``"pulses"`` and ``"Y"`` columns.
        config: :class:`RetrievalConfig` controlling all pipeline settings.
        uncertainty_NA: Per-point uncertainty array.  If ``None``, defaults
            to ``0.05 × Y`` (5% relative uncertainty).
        data_QS: Optional quasi-static data with ``"field"`` and ``"Y"``
            columns for simultaneous fitting.
        uncertainty_QS: Uncertainty for QS data.  Defaults to 5%.
        data_validation: Optional out-of-sample DataFrame for validation
            metrics (same columns as ``data_NA``).
        run_phases: Three-tuple ``(global, polish, mcmc)`` controlling which
            pipeline phases to execute.  Default ``(True, True, True)``
            runs all three.

    Returns:
        A :class:`RetrievalResult` with the best-fit parameters, posterior
        statistics, and optional validation metrics.
    """
    _require_lmfit()

    # Validate optional dependencies before any expensive computation.
    run_global, run_polish, run_mcmc_flag = run_phases
    if run_global and config.global_method == "cma" and not _HAS_CMA:
        raise ImportError(
            "CMA-ES is the default global search method but the 'cma' package "
            "is not installed. Either install it with "
            "  pip install gasfir[retrieval]\n"
            "or switch to differential evolution:\n"
            "  config.global_method = 'differential_evolution'"
        )
    if run_mcmc_flag and not _HAS_EMCEE:
        raise ImportError(
            "emcee is required for MCMC sampling. " + _RETRIEVAL_INSTALL_HINT
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- uncertainty defaults ---
    if uncertainty_NA is None:
        uncertainty_NA = 0.05 * data_NA["Y"].to_numpy()
    if uncertainty_QS is None and data_QS is not None:
        uncertainty_QS = 0.05 * data_QS["Y"].to_numpy()

    # --- initial parameters ---
    stored = (
        config.initial_params.copy()
        if config.initial_params is not None
        else get_parameters(config.medium_name)
    )

    # Crystal: pre-expand a0_per_au3 → a0
    if config.is_crystal and "a0_per_au3" in stored and "lattice_constant_au" in stored:
        stored["a0"] = stored["a0_per_au3"] * stored["lattice_constant_au"]**3

    params = setup_parameters(
        stored,
        relative_bound=config.relative_bound,
        fixed_params=config.fixed_params,
        is_crystal=config.is_crystal,
    )

    _section(f"Initial Parameters — {config.medium_name}")
    params.pretty_print()

    # --- residual function ---
    base_residual = ret_residual_function(
        data_NA, uncertainty_NA,
        data_QS, uncertainty_QS,
        dt=config.dt, dT=config.dT,
        ret_electron_density=config.ret_electron_density,
    )
    residual_fn = _make_safe_residual(base_residual)

    # --- track which phases ran ---
    phases_run: List[str] = []
    de_result = None
    ls_result = None

    # === Phase 1: Global search ===
    if run_global:
        params, de_result = run_global_search(
            residual_fn, params,
            method=config.global_method,
            de_workers=config.de_workers,
            de_maxiter=config.de_maxiter,
            de_tol=config.de_tol,
            de_popsize=config.de_popsize,
            cma_sigma0=config.cma_sigma0,
            cma_maxiter=config.cma_maxiter,
            trial_run=config.trial_run,
        )
        phases_run.append(config.global_method)
        _section(f"Phase 1 — {config.global_method.upper()} best parameters")
        params.pretty_print()

    # === Phase 2: Local polish ===
    if run_polish:
        params, ls_result = run_local_polish(residual_fn, params, method=config.ls_method)
        phases_run.append("least_squares")
        _section("Phase 2 — Least Squares Fit Report")
        print(lmfit.fit_report(ls_result), flush=True)

    # === Phase 3: MCMC ===
    flat_samples: Optional[npt.NDArray] = None
    lnprob_arr: Optional[npt.NDArray] = None
    covar: Optional[npt.NDArray] = None

    if run_mcmc_flag:
        backend_path = output_dir / f"{config.medium_name}_emcee_chain.h5"
        params, flat_samples, lnprob_arr, sampler = run_mcmc(
            residual_fn, params,
            n_steps=config.emcee_nsteps,
            n_walkers=config.emcee_nwalkers,
            burn_fraction=config.emcee_burn_fraction,
            thin=config.emcee_thin,
            backend_path=backend_path,
            pool=config.emcee_pool,
            max_autocorr_loops=config.emcee_max_autocorr_loops,
            initial_stored_params=stored,
            trial_run=config.trial_run,
        )
        phases_run.append("emcee")
        covar = np.cov(flat_samples, rowvar=False) if flat_samples.ndim == 2 else None

    # === Goodness of fit at best-fit point ===
    best_resid = residual_fn(params)
    var_names = sorted([n for n in params if params[n].vary])
    ndata = len(data_NA) + (len(data_QS) if data_QS is not None else 0)
    nvarys = len(var_names)
    chisqr = float(np.sum(best_resid**2))
    redchi = chisqr / max(ndata - nvarys, 1)

    # === MCMC fit report (needs chisqr computed above) ===
    if run_mcmc_flag and flat_samples is not None and len(flat_samples) > 0:
        emcee_mr = _build_emcee_minimizer_result(
            params, var_names, flat_samples,
            ndata=ndata,
            n_walkers=max(32, 4 * nvarys),
            n_steps=config.emcee_nsteps,
            chisqr=chisqr,
        )
        _section("Phase 3 — MCMC Posterior Report")
        print(lmfit.fit_report(emcee_mr), flush=True)

    # === Out-of-sample validation ===
    val_stats: Dict = {}
    if data_validation is not None and len(data_validation) > 0:
        _log.info("Computing out-of-sample validation metrics...")
        subsets: Dict[str, pd.DataFrame] = {"All_Validation": data_validation}
        if "intens" in data_validation.columns:
            subsets["High_Intensity"] = data_validation[data_validation["intens"] >= 1e14]
            subsets["Low_Intensity"] = data_validation[data_validation["intens"] < 1e14]
        if "wavel" in data_validation.columns:
            subsets["Short_wl"] = data_validation[data_validation["wavel"] <= 800]
            subsets["Long_wl"] = data_validation[data_validation["wavel"] > 800]

        for subset_name, df_sub in subsets.items():
            if len(df_sub) == 0:
                continue
            val_stats[subset_name] = compute_validation_metrics(
                params, df_sub,
                dt=config.dt, dT=config.dT,
                ret_electron_density=config.ret_electron_density,
            )
            v = val_stats[subset_name]
            _log.info(
                "  [%s] N=%d  redchi=%.3f  RMSE=%.2e",
                subset_name, v["N"], v["redchi"], v["rmse"],
            )

    # === Assemble result ===
    result = RetrievalResult(
        params=params,
        var_names=var_names,
        chisqr=chisqr,
        redchi=redchi,
        ndata=ndata,
        nvarys=nvarys,
        covar=covar,
        flat_samples=flat_samples,
        lnprob=lnprob_arr,
        val_stats=val_stats,
        de_result=de_result,
        ls_result=ls_result,
        method="+".join(phases_run),
    )

    # === Final summary ===
    _section(f"Pipeline Complete — {config.medium_name}  [{'+'.join(phases_run)}]")
    print(f"  Phases run    : {' → '.join(phases_run)}", flush=True)
    print(f"  N data points : {ndata}", flush=True)
    print(f"  N free params : {nvarys}", flush=True)
    print(f"  χ²            : {chisqr:.4g}", flush=True)
    print(f"  red-χ²        : {redchi:.4g}", flush=True)
    if val_stats:
        print(f"  Validation:", flush=True)
        for name, v in val_stats.items():
            print(f"    {name:30s}  N={v['N']:4d}  red-χ²={v['redchi']:.3f}  RMSE={v['rmse']:.2e}", flush=True)
    print(f"  Output dir    : {output_dir}", flush=True)

    # === Persist ===
    json_path = output_dir / f"{config.medium_name}_retrieval_result.json"
    save_result(result, json_path)
    print(f"  JSON saved    : {json_path}", flush=True)
    return result


# ---------------------------------------------------------------------------
# Multiprocessing helper
# ---------------------------------------------------------------------------

def make_emcee_pool(n_workers: Optional[int] = None) -> multiprocessing.Pool:
    """Create a ``multiprocessing.Pool`` for use as ``config.emcee_pool``.

    Each worker sets ``NUMBA_NUM_THREADS=1`` so Numba does not over-subscribe
    the CPU when combined with process-level parallelism.

    Args:
        n_workers: Number of worker processes.  ``None`` → CPU count.

    Returns:
        An initialised :class:`multiprocessing.Pool`.  **Remember to close it
        after the retrieval run:**  ``pool.close(); pool.join()``.

    Example::

        pool = make_emcee_pool()
        config.emcee_pool = pool
        result = retrieve(data_NA, config)
        pool.close()
        pool.join()
    """
    def _worker_init() -> None:
        os.environ["NUMBA_NUM_THREADS"] = "1"

    n = n_workers or multiprocessing.cpu_count()
    return multiprocessing.Pool(processes=n, initializer=_worker_init)
