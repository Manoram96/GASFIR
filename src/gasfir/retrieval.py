"""Three-phase parameter retrieval, JAX-native.

Mirrors the structure of v1 ``gasfir.retrieval`` -- global search, local
polish, uncertainty quantification -- with the same ``RetrievalConfig`` /
``RetrievalResult`` shape, without ``lmfit``, ``emcee`` or
``scipy.optimize``.  Phase 1 uses the ``cma`` package (host-side, from the
``inference`` extra); phases 2 and 3 are implemented here.

Why this differs from a naive JAX port
--------------------------------------
The obvious translation is BFGS on ``jax.grad`` plus NUTS.  For *this*
objective that is the wrong architecture.  The cost of each derivative, in
units of one residual evaluation, on the 20-pulse Argon set
(``benchmarks/RESULTS_argon_step1.md``, section "Exact Jacobian"):

============================  =========  ==============
operation                     time       x residual
============================  =========  ==============
residual                      229 ms     1.0
``jacfwd(residual)``          1137 ms    5.0
``jax.grad(chi2)`` (reverse)  7279 ms    31.8
``jax.hessian(chi2)``         168 s      735
============================  =========  ==============

``jacfwd`` is forward-mode differentiation, which carries one derivative
alongside each value per parameter; ``jax.grad`` is reverse mode, which must
store every intermediate array of the calculation -- including the whole
``(n_T, n_t)`` kernel of every pulse -- so that it can run back through it.
Reverse mode pays off only when there are many parameters, and here there
are 3-7, so it costs about six times as much as forward mode.  Three
consequences shape this module:

1. **No reverse mode.**  The only derivative is the Jacobian of the residual
   vector in the local polish, never ``grad`` of the scalar chi2.  By default
   it is taken by finite differences (``lm_jacobian_mode="fd"``); forward
   mode (``"columnwise"`` or ``"batched"``, i.e. ``jacfwd``) is optional.
2. **The Hessian is never formed.**  Least squares gives it for free as
   ``J^T J`` (1.14 s against 168 s in the same benchmark) -- and with the
   right normalisation: since ``chi2 = sum r^2`` and ``-log L = chi2 / 2``,
   the Hessian of the negative log-likelihood is ``J^T J``, so
   ``Cov = (J^T J)^-1`` directly, with no factor of two.
3. **Sampling is gradient-free.**  NUTS needs a gradient at every step of
   its trajectories, up to ``2**10 = 1024`` of them per sample at
   ``tree_depth=10``; at 7.3 s per gradient that is about 2 h per sample.
   The affine-invariant ensemble sampler below is emcee's algorithm written
   in JAX: no gradients, and walkers are evaluated in batches with
   ``lax.map`` (a compiled loop over the batches).

On penalties
------------
v1 wrapped the residual to replace NaN with a large finite value.  That is
not reproduced.  Bounds are handled in two ways.  A hard bound (``taper = 0``)
is enforced by projection: the local solver clips each trial step into the
box.  A tapered bound (``taper > 0``) is a smooth quadratic penalty, appended
as extra residual rows (:func:`bound_penalty_rows`) that every phase sees,
including the Jacobian; the search box is widened by
:data:`SOFT_BOUND_WIDTHS` tapers so it can be crossed.  The sampler, by
default (``mcmc_unbounded=True``), ignores the box and sees only the
likelihood and the penalty rows; with ``mcmc_unbounded=False`` a proposal
outside the search box gets ``-inf``, rejected by the Metropolis step.  In both
modes non-finite log-probabilities are mapped to ``-inf``.
"""

from __future__ import annotations

import re
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from .normalization import (
    A0_PER_ATOM_BOUNDS,
    GAP_WINDOW_EV,
    Cell,
    CellRequiredError,
    convert_units,
    gap_bounds,
)

#: How many taper widths past a bound the search may go, and therefore how far a
#: reported value may sit outside it.  At 3 widths the penalty is 9 in chi2 --
#: steep enough to be a real edge, shallow enough that the data can overrule it.
#: Shared by ``Parameter.clipped`` and ``Parameters.search_bounds`` so that what
#: the optimiser may explore and what may be reported never disagree.
SOFT_BOUND_WIDTHS = 3.0

#: Plateau rule: stop when the best chi2 improves by less than this fraction
#: over :func:`default_plateau_window` generations.  v1
#: used 0.5 % over ``max(20, budget // 100)``, which can stop a run that is
#: still slowly improving and report the unconverged point as final
#: (``benchmarks/RESULTS_argon_step1.md``, "Plateau rule truncates
#: unconverged runs").  Stricter on both axes, so the rule only fires on a
#: genuine stall.
PLATEAU_THR = 0.001


def default_plateau_window(budget: int) -> int:
    """Default plateau window in generations for a budget of ``budget`` evals."""
    return max(50, budget // 50)


__all__ = [
    "Parameter",
    "Parameters",
    "RetrievalConfig",
    "RetrievalResult",
    "fit",
    "FIT_BOUNDS",
    "write_fit_report",
    "generate_error_map",
    "generate_publication_corner",
    "generate_fit_summary",
    "validation_stats",
    "format_validation_stats",
    "pulse_table",
    "run_global_search",
    "run_local_polish",
    "laplace_covariance",
    "run_mcmc",
    "validation_metrics",
    "cleanest_value",
    "clean_report",
    "snap_jointly",
    "format_snap_report",
    "Cell",
    "CellRequiredError",
    "convert_units",
    "gap_bounds",
    "A0_PER_ATOM_BOUNDS",
    "GAP_WINDOW_EV",
    "setup_parameters",
    "SOFT_BOUND_WIDTHS",
    "apply_bound_taper",
    "bound_penalty_rows",
    "cold_start_params",
    "compare_to_stored",
    "autocorr_time",
    "ChainWriter",
    "save_chain",
    "load_chain",
    "save_result",
    "load_result",
    "post_process_mcmc",
    "generate_latex_summary",
    "generate_latex_report",
    "generate_corner_plot",
    "generate_trace_plot",
    "residual_metrics",
    "anova_oneway",
    "format_anova",
    "CrossTable",
    "cross_tabulate",
    "format_cross_table",
    "format_validation_report",
    "generate_validation_latex",
    "generate_validation_heatmap",
    "scan_curves",
    "generate_points_plot",
    "METRIC_SPECS",
    "retrieve",
]


# ---------------------------------------------------------------------------
# Parameter container -- replaces lmfit.Parameters
# ---------------------------------------------------------------------------


@dataclass
class Parameter:
    """One fit parameter.

    Attributes:
        value: Current value.
        vary: Whether the parameter is searched.  Fixed parameters are passed
            through to the model untouched.
        min: Lower bound (``-inf`` for unbounded).
        max: Upper bound.
        stderr: 1-sigma uncertainty, filled in by the Laplace step or by MCMC.
        taper: How strictly the bounds are obeyed, in this parameter's own
            units.  ``0`` is a hard wall.  A positive width ``w`` turns the
            bound into a penalty: going ``w`` past it costs 1 in chi2, ``2w``
            costs 4, ``3w`` costs 9.  ``inf`` ignores the bound entirely.

            Keep a physical limit hard (a1 > 0: the kernel is 0/0 at T=0); a
            taper suits a bound that is only a guess at the plausible range,
            since the data can then pull the value past it.
    """

    value: float
    vary: bool = True
    min: float = -np.inf
    max: float = np.inf
    stderr: Optional[float] = None
    taper: float = 0.0

    def clipped(self, v: float) -> float:
        """Project into the bounds the search was actually allowed to use.

        With a taper the box is soft, so the value is clipped to the bound
        widened by :data:`SOFT_BOUND_WIDTHS` tapers rather than to the nominal
        bound; an infinite taper does not clip at all.
        """
        if not np.isfinite(self.taper):
            return float(v)  # bound ignored entirely
        if self.taper > 0:
            pad = SOFT_BOUND_WIDTHS * self.taper
            return float(np.clip(v, self.min - pad, self.max + pad))
        return float(np.clip(v, self.min, self.max))


class Parameters(dict):
    """Ordered ``name -> Parameter`` map with vector round-tripping.

    Deliberately a plain ``dict`` subclass rather than a JAX pytree (a nested
    container JAX can pass into compiled code): only the *free parameter
    vector*, a dense array, enters compiled code.  Keeping the bookkeeping
    in ordinary Python means no compiled function depends on the ``vary``
    flags, which do not change during a fit anyway.
    """

    def add(
        self,
        name: str,
        value: float,
        vary: bool = True,
        min: float = -np.inf,
        max: float = np.inf,
        taper: float = 0.0,
    ) -> None:
        self[name] = Parameter(
            float(value), bool(vary), float(min), float(max), taper=float(taper)
        )

    # -- free-parameter views -------------------------------------------
    @property
    def free_names(self) -> List[str]:
        return [k for k, p in self.items() if p.vary]

    @property
    def values_dict(self) -> Dict[str, float]:
        return {k: p.value for k, p in self.items()}

    def to_vector(self) -> np.ndarray:
        return np.array([self[k].value for k in self.free_names], dtype=float)

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.array([self[k].min for k in self.free_names], dtype=float)
        hi = np.array([self[k].max for k in self.free_names], dtype=float)
        return lo, hi

    def tapers(self) -> np.ndarray:
        """Per-parameter taper widths, in each parameter's own units."""
        return np.array([self[k].taper for k in self.free_names], dtype=float)

    def search_bounds(self, k: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds an optimiser may explore, widened by ``k`` taper widths.

        A tapered bound is useless if the search cannot cross it, so the box
        handed to CMA-ES and to the projection in LM is the *soft* box.  Three
        taper widths out the penalty is 9 in chi2, which is steep enough to be a
        real edge and shallow enough that the data can overrule it.
        """
        k = SOFT_BOUND_WIDTHS if k is None else k
        lo, hi = self.bounds()
        t = np.where(np.isfinite(self.tapers()), self.tapers(), 0.0)
        lo = np.where(t > 0, lo - k * t, lo)
        hi = np.where(t > 0, hi + k * t, hi)
        # An infinite taper means the bound is not enforced at all.
        free_ = ~np.isfinite(self.tapers())
        lo = np.where(free_, -np.inf, lo)
        hi = np.where(free_, np.inf, hi)
        return lo, hi

    def updated(self, x: "np.typing.ArrayLike") -> "Parameters":
        """Copy with the free parameters set from ``x`` (bounds respected)."""
        out = Parameters({k: replace(p) for k, p in self.items()})
        for k, v in zip(self.free_names, np.asarray(x, dtype=float)):
            out[k].value = out[k].clipped(v)
        return out

    def set_stderr(self, errs: "np.typing.ArrayLike") -> None:
        for k, e in zip(self.free_names, np.asarray(errs, dtype=float)):
            self[k].stderr = None if e is None or not np.isfinite(e) else float(e)


# ---------------------------------------------------------------------------
# Configuration and result
# ---------------------------------------------------------------------------


@dataclass
class RetrievalConfig:
    """Settings for the three phases.

    Unlike v1 there are no ``emcee_pool``, ``de_workers`` or ``ls_method``
    settings: walkers are batched in-process, there is no scipy differential
    evolution, and there is one local method.
    """

    medium_name: str = "unknown"
    output_dir: Optional[str] = None

    # --- phase 1: global search ---
    cma_sigma0: float = 0.3
    cma_maxfevals: int = 3000
    #: CMA-ES seed.  **Must be non-zero.**  ``cma`` documents "``None`` and ``0``
    #: equate to ``time``", so a seed of 0 makes the run irreproducible.  v1
    #: set no seed, so its runs are not reproducible; the parity harness pins
    #: one with a ``pin_cma_seed`` shim.  Passing 0 here warns.
    cma_seed: int = 42
    #: Stop when the best chi2 improves by less than this fraction over
    #: :attr:`cma_plateau_window` generations.  ``<= 0`` disables the rule and
    #: lets the search spend its whole budget.
    #:
    #: Default 0.1 %, stricter than v1's 0.5 % (see ``PLATEAU_THR``).
    #: Progress is slow while the covariance is still adapting to the valley,
    #: and a loose threshold or a short window stops the run there.
    cma_plateau_thr: float = PLATEAU_THR
    #: Plateau window in generations.  ``None`` uses
    #: ``max(50, budget // 50)`` -- 60 for a 3000-evaluation budget, against
    #: v1's ``max(20, budget // 100)`` = 30.
    cma_plateau_window: Optional[int] = None
    #: Extra CMA-ES runs from fresh starting points, best kept.
    #:
    #: This is the answer to a wide box, and a *longer* run is not.  A wide
    #: bound does not blunt CMA-ES's resolution: its step size adapts by
    #: factors, so a box ten times wider costs only a few more generations.
    #: What a wide box does is make a single run unreliable -- on a valley
    #: with several minima, one run may settle in the wrong one, and running
    #: it longer only refines that minimum.  Each restart from a fresh point is
    #: an independent chance to land in the best basin, so restarts are what
    #: buys reliability back, and more of them buy more.  The default of 15
    #: errs on the side of reliability: the global phase is a small share of
    #: a run whose cost is dominated by sampling, so paying for it here is
    #: cheap in context.
    #:
    #: **If CMA-ES is taking too long and your bounds are well known, reduce
    #: this.**  Restarts buy coverage of a box you are unsure about; a box you
    #: trust does not need 15 of them, and 4 or even 0 is reasonable when the
    #: starting point is already close.  Narrowing the bounds -- the
    #: per-atom box for ``a0`` and the gap at Gamma for ``E_g`` -- is the
    #: cheaper fix, and does more good.
    cma_restarts: int = 15
    #: Population multiplier per restart, as in IPOP-CMA-ES (CMA-ES restarted
    #: with an increasing population, to make each restart more global).
    #:
    #: Defaults to ``1.0`` -- no growth -- because growth hurts with a fixed
    #: budget.  ``cma_maxfevals`` is a *per-restart* budget, so a population
    #: twice as large gets half as many generations and each restart
    #: converges less.  IPOP works when the budget grows with the population;
    #: it does not work bolted onto a fixed one.  Raise ``cma_maxfevals``
    #: alongside this if you want it.
    cma_restart_popsize_factor: float = 1.0
    #: Where each restart begins.  ``"sample"`` draws uniformly in the box --
    #: log-uniformly for a parameter listed in ``log_params`` -- which is what
    #: covers a wide box.  ``"best"`` restarts from the best point so far,
    #: which intensifies instead of exploring.
    cma_restart_from: str = "sample"
    #: Parameters to sample log-uniformly when restarting.  A decade is the
    #: natural unit for an amplitude, and uniform sampling of a 6-decade box
    #: puts 90% of its starts in the top decade.
    #:
    #: Offered rather than recommended: it is expected to help when the
    #: optimum sits near the bottom of a wide box, and has shown no advantage
    #: over uniform sampling otherwise.
    cma_log_params: Sequence[str] = ()
    #: Multiplies CMA-ES's default population ``4 + 3 ln n``.  A larger
    #: population is more global per generation and slower per unit of
    #: progress.  On restart ``k`` the restart loop replaces it with
    #: ``cma_restart_popsize_factor ** k`` when that factor is not 1.0 (the
    #: default is 1.0, so the population does not grow).
    cma_popsize_factor: float = 1.0
    #: Progress line every N generations.  ``None`` uses ``max(1, budget//50)``.
    cma_progress_every: Optional[int] = None

    # --- phase 2: local polish (Levenberg-Marquardt) ---
    #: Iteration cap.  Set well above what a polish from a good CMA-ES start
    #: needs, so that a polish from a poorer start is not cut off while it is
    #: still improving.
    lm_max_iter: int = 120
    lm_lambda0: float = 1e-3
    #: Relative cost improvement below which the polish stops.  1e-8 matches
    #: ``scipy.optimize.least_squares``'s ``ftol`` default, which is what v1
    #: used.  Model error, not measurement noise, dominates the misfit here,
    #: so relative improvements below 1e-8 reflect floating-point noise
    #: rather than a better fit.
    lm_tol: float = 1e-8
    #: Convergence on the *projected* gradient, relative to ||r||.  Needed
    #: because with an active bound the full gradient never goes to zero.
    lm_gtol: float = 1e-8
    #: How to evaluate the Jacobian.  Forward-mode differentiation carries,
    #: for each parameter being differentiated, a derivative array (a
    #: "tangent") the size of the residual's working arrays alongside the
    #: ordinary calculation.
    #:
    #: ``"batched"``     -- ``jacfwd``: all ``n_free`` tangents at once, so
    #:                     peak memory is ``1 + n_free`` times that of a
    #:                     plain residual evaluation.
    #: ``"fd"``          -- 2-point finite differences: ``n_free`` plain
    #:                     residual evaluations and *no* tangents, so the
    #:                     residual can keep its full batch of pulses in
    #:                     memory at once.  What v1 used.
    #: ``"columnwise"``  -- one tangent per pass (``jvp``), ``n_free``
    #:                     passes in sequence: the same arithmetic as
    #:                     ``"batched"``, at twice the memory of a plain
    #:                     residual evaluation.
    #: ``"auto"``        -- ask :func:`gasfir.resources.jacobian_mode`,
    #:                     which compares the batched footprint against the
    #:                     machine's budget.  Requires
    #:                     :attr:`max_grid_elements`; without it, falls back to
    #:                     the conservative columnwise path.
    #:
    #: Default ``"fd"``, for memory: finite differences hold one copy of the
    #: working arrays, forward mode ``1 + n_free`` (batched) or two
    #: (columnwise).  On a large grid with several free parameters that is
    #: the difference between fitting in memory and not.
    #:
    #: ``"columnwise"`` and ``"batched"`` remain available for a machine where
    #: exact derivatives are wanted and the memory is there.
    lm_jacobian_mode: str = "fd"
    #: Relative step for ``lm_jacobian_mode="fd"``.
    #:
    #: **Not** scipy's ``sqrt(eps) ~ 1.5e-8``.  That default assumes a residual
    #: accurate to machine precision, and this one is not: XLA fast-math is on
    #: by default (the compiler may reorder and approximate floating-point
    #: operations for speed), so the residual carries rounding noise well
    #: above machine precision.  A finite difference divides that noise by the
    #: step ``h``, so a step as small as 1.5e-8 would turn it into large
    #: derivative errors.  The step has to be set against the residual's
    #: actual noise floor, not against machine precision; hence 1e-6.
    #: ``benchmarks/compare_jacobian_modes.py`` sweeps the step and compares
    #: the result with exact forward-mode derivatives.
    lm_fd_step: float = 1e-6
    #: Largest ``n_T * n_t`` in the dataset.  The retrieval module cannot see
    #: inside an opaque ``residual_fn``, so the caller -- which built the
    #: buckets -- has to supply it for ``"auto"`` to make a memory-based
    #: decision instead of a conservative guess.
    max_grid_elements: Optional[int] = None
    #: Largest number of kernel elements one residual evaluation holds at
    #: once: pulses x ``n_T * n_t`` of its largest batch (bucket or chunk).
    #: Not the same as :attr:`max_grid_elements`, which is one pulse's grid:
    #: an MCMC walker evaluates the *whole* residual, so this is what a walker
    #: costs.  The caller -- which built the batches -- supplies it, and
    #: ``mcmc_walker_chunk="auto"`` sizes walker batches from it on an
    #: accelerator.  Without it, walkers go one at a time there.
    max_batch_elements: Optional[int] = None
    #: Default taper as a fraction of each parameter's box width, applied to any
    #: free parameter that does not set its own ``Parameter.taper``.
    #:
    #: ``0.0`` (default) keeps every bound hard, i.e. today's behaviour.  ``0.05``
    #: says "5% of the box past the edge costs 1 in chi2", which lets the data
    #: argue with a bound that was a guess.  Use :func:`apply_bound_taper`.
    bound_taper_fraction: float = 0.0
    #: Scale the covariance by reduced chi2, as lmfit and ``curve_fit``
    #: (``absolute_sigma=False``) do.  Appropriate when ``sigma`` is a relative
    #: guess rather than a calibrated uncertainty, which it is here.
    scale_covar: bool = True

    # --- phase 3: affine-invariant ensemble sampler ---
    mcmc_nwalkers: Optional[int] = None
    mcmc_nsteps: int = 3000
    mcmc_burn_fraction: float = 0.3
    mcmc_thin: int = 10
    mcmc_seed: int = 0
    #: Keep sampling in ``mcmc_nsteps`` segments until the chain is long
    #: enough to believe, instead of stopping at a step count picked in
    #: advance.  ``mcmc_nsteps`` becomes the segment length rather than the
    #: total.  After each segment the chain is tested against
    #: :attr:`mcmc_n_tau` and :attr:`mcmc_tau_rtol`, and sampling stops once
    #: both hold or after :attr:`mcmc_max_segments`.  Set ``False`` for
    #: exactly ``mcmc_nsteps`` steps and no convergence test.
    mcmc_extend_chain: bool = True
    #: Converged when the chain is this many autocorrelation times long.  50
    #: is the usual rule of thumb and what ``emcee`` documents; below ~10 the
    #: tau estimate is not trustworthy enough to be worth testing against.
    mcmc_n_tau: float = 50.0
    #: ...and when tau itself has stopped moving, to this relative tolerance
    #: over one segment.  Length alone is not enough: a chain still finding
    #: the typical set has a tau that is still growing, and will satisfy
    #: ``N >= 50 tau`` against an underestimate.
    mcmc_tau_rtol: float = 0.05
    #: Hard ceiling on segments, so an unconverged run stops rather than
    #: sampling forever.  It reports that it did not converge.
    mcmc_max_segments: int = 8
    #: Take burn-in as ``2*max(tau)`` and thinning as ``min(tau)/2`` instead of
    #: ``mcmc_burn_fraction`` and ``mcmc_thin``.  Falls back to the fixed
    #: values whenever tau is not estimable (a chain too short to measure).
    mcmc_auto_burn_thin: bool = True
    #: Continue an existing chain on disk rather than starting a new one, when
    #: ``output_dir`` already holds one of matching shape, so an unconverged
    #: run can be continued by rerunning it.  Only the HDF5 backend of
    #: :class:`ChainWriter` can resume.
    mcmc_resume: bool = False
    #: Sample without the parameter box.  A bound is a *prior* to a sampler,
    #: not a search constraint: a hard edge asserts the value is impossible
    #: there, truncates the marginal and understates sigma.  For example, in
    #: the hydrogen fit recorded in ``benchmarks/scan_retrieval.py`` (the note
    #: on a1's bound), a1 = 19.06 +/- 1.17 sat 0.8 sigma below a wall at 20.
    #: Where the likelihood already falls off -- it does for a1, with chi2
    #: 2.4x worse by 22 -- the box contributes nothing but that truncation.
    #: Tapered-bound penalty rows still apply, and non-finite evaluations are
    #: still rejected, so unevaluable regions remain excluded.
    #:
    #: On by default: the bounds steer CMA-ES and the local polish, and the
    #: posterior is whatever the sampler explores around their optimum.
    #: ``False`` rejects every proposal outside
    #: the search box (:meth:`Parameters.search_bounds`) and clips the initial
    #: walkers into it.
    mcmc_unbounded: bool = True
    #: Stretch-move scale ``a``; 2.0 is the Goodman & Weare / emcee default.
    mcmc_stretch_a: float = 2.0
    #: With ``verbose``, print a progress line (acceptance, median log
    #: probability, time per step, ETA) every this many steps.
    mcmc_progress_every: int = 10
    #: Checkpoint the chain every this many steps, when ``output_dir`` is set.
    #: A chain is small (3000 steps x 32 walkers x 5 parameters in float64 is
    #: 3.8 MB); checkpointing is so that a crash keeps the steps already drawn.
    mcmc_flush_every: int = 25
    #: Walkers evaluated together in one batch of the sampler's compiled loop
    #: (``lax.map``).  ``"auto"`` is 1 on a CPU --
    #: one grid already saturates every core, so batching walkers there costs
    #: memory and buys nothing -- and on an accelerator as many walkers as fit
    #: in the memory budget at :attr:`max_batch_elements` each; 1 if that is
    #: not given.
    mcmc_walker_chunk: Union[int, str] = "auto"
    #: Initial ball around the phase-2 optimum, as a fraction of each bound
    #: width.  Used only if no Laplace covariance is available.
    mcmc_init_scatter: float = 1e-3

    #: Replace each fitted value with the tidiest number inside its 1-sigma
    #: interval (:func:`cleanest_value`).  This is how the stored constants
    #: came to be -- ``a1 = 4.4``, ``a5 = a6 = 1`` were never measured to those
    #: digits, they are the simplest values the error bars could not exclude.
    #: Off by default: it must be a deliberate act, because it moves the
    #: reported optimum away from the chi2 minimum.
    snap_values: bool = False
    #: Published values snapping should prefer if they survive the interval.
    snap_reference: Optional[Dict[str, float]] = field(default=None, repr=False)
    #: How rounding treats correlations.
    #:
    #: ``"joint"`` (default) rounds one parameter at a time inside its
    #: *conditional* uncertainty given those already rounded, re-fitting the
    #: rest after each so they follow the ridge -- see :func:`snap_jointly`.
    #: ``"independent"`` rounds each inside its own marginal 1-sigma interval,
    #: as v1 did before 1.1.0.  On strongly correlated parameters (``a0`` and
    #: ``a4`` are an example) the marginal intervals are far wider than the
    #: narrow ridge of good fits, so rounding each one independently can walk
    #: off the joint optimum and raise chi2 by far more than one sigma's
    #: worth.
    #: ``"none"`` reports the tidy values without ever substituting them.
    snap_mode: str = "joint"
    #: How much chi2 all the roundings together are allowed to cost, in units
    #: where 1.0 is the edge of the joint 1-sigma region.
    #:
    #: This is the aggressiveness dial.  Each parameter is rounded inside
    #: ``k * sigma_conditional`` with ``k = sqrt(budget / n_free)``, so a
    #: smaller budget means a narrower interval and therefore more significant
    #: figures kept.  The default 0.25 spends at most half a sigma on tidiness;
    #: v1's equivalent default is 1.0, which permits rounding right up to
    #: the 1-sigma boundary and is more aggressive than is usually wanted.
    snap_dchi2_budget: float = 0.25
    #: The simulation cell of a solid's data, which ``Y`` was converted to per
    #: atom with.  Required for crystals, as metadata: the fit does not use
    #: it.  Recorded on the result so ``a0`` can be re-expressed per cell or
    #: per volume -- see :class:`~gasfir.normalization.Cell`.
    cell: Optional[Cell] = field(default=None, repr=False)
    #: Print per-phase progress, and non-finite objective evaluations with the
    #: parameters that produced them: the first 20 per CMA-ES run in the
    #: global search, every rejected trial step in the local polish.  (A
    #: count of non-finite global evaluations is printed regardless.)  Worth
    #: turning on whenever ``a4`` is free: it enters as
    #: ``term0**(1.5 + a4)`` and ``term0 ~ i/T``, so ``a4 < -1.5`` makes the
    #: pre-exponential grow with T and the large-T tail can overflow.
    verbose: bool = False
    trial_run: bool = False
    latex_mapping: Optional[Dict[str, str]] = field(default=None, repr=False)


@dataclass
class RetrievalResult:
    """Outcome of a retrieval run.  Same fields as v1, minus lmfit."""

    params: Parameters
    var_names: List[str]
    chisqr: float = 0.0
    redchi: float = 0.0
    ndata: int = 0
    nvarys: int = 0
    covar: Optional[np.ndarray] = None
    flat_samples: Optional[np.ndarray] = None
    lnprob: Optional[np.ndarray] = None
    #: ``(n_steps, n_walkers, n_dim)`` -- what generate_trace_plot needs.
    chain: Optional[np.ndarray] = None
    #: ``(n_steps, n_walkers)`` log-probabilities of ``chain``, so that
    #: :func:`post_process_mcmc` can still find the best sample after
    #: re-slicing the burn-in.
    chain_lnprob: Optional[np.ndarray] = None
    acceptance_fraction: Optional[float] = None
    val_stats: Dict = field(default_factory=dict)
    #: ``{"pulses", "Y", "P"}``: the fitted pulses, their data and the model at
    #: the result.  Filled in by :func:`fit`; not saved by :func:`save_result`.
    predictions: Optional[Dict[str, Any]] = field(default=None, repr=False)
    #: The same for the held-out pulses passed to :func:`fit` as ``validation``.
    val_predictions: Optional[Dict[str, Any]] = field(default=None, repr=False)
    #: Starting values of the fitted parameters, for the fit summary.
    initial: Optional[Dict[str, float]] = field(default=None, repr=False)
    global_result: object = field(default=None, repr=False)
    local_result: object = field(default=None, repr=False)
    method: str = ""
    timings: Dict[str, float] = field(default_factory=dict)
    #: Per-parameter fitted value, interval and tidiest value (see
    #: :func:`clean_report`).  Populated whenever stderr is available.
    snap: Dict[str, dict] = field(default_factory=dict)
    #: The joint-snapping report (:func:`snap_jointly`), when ``snap_mode`` was
    #: ``"joint"`` and snapping ran.  Carries the conditional sigmas actually
    #: used and what the rounding cost, so a rejected snap says why.
    snap_joint: Optional[Dict[str, Any]] = None
    #: chi2 at the snapped values, when snapping was applied.
    chisqr_snapped: Optional[float] = None
    #: The cell of a crystal's data.  ``a0`` is per atom regardless; stored so
    #: it can be converted per cell or per volume reliably.
    cell: Optional[Cell] = None


# ---------------------------------------------------------------------------
# Objective plumbing
# ---------------------------------------------------------------------------


def bound_penalty_rows(x, lo, hi, taper):
    """Extra residual rows penalising excursions past a tapered bound.

    Zero inside the bounds, ``(excursion / taper)`` outside, so appending them
    to the residual adds ``(excursion/taper)**2`` to chi2 -- a Gaussian prior of
    width ``taper`` beyond each edge.  Added as *residual rows* rather than as a
    separate objective term so that every phase optimises and samples the same
    function: CMA-ES sees it in chi2, LM sees it in the Jacobian, the sampler
    sees it in the log-probability, with no chance of the three disagreeing.

    Parameters with ``taper <= 0`` (hard) or non-finite (ignored) contribute
    nothing here; those are handled by the box itself.
    """
    t = np.asarray(taper, dtype=float)
    active = np.isfinite(t) & (t > 0)
    if not np.any(active):
        return jnp.zeros(0)
    # The indices come from the taper widths, which are ordinary numbers, so
    # they are fixed constants when JAX compiles this function and only the
    # arithmetic on x is compiled.  Calling numpy on x itself would fail under
    # jit, where x is a symbolic placeholder rather than an array.
    idx = np.flatnonzero(active)
    xi = jnp.asarray(x)[idx]
    over = jnp.maximum(0.0, xi - jnp.asarray(np.asarray(hi, float)[idx]))
    under = jnp.maximum(0.0, jnp.asarray(np.asarray(lo, float)[idx]) - xi)
    return (over + under) / jnp.asarray(t[idx])


def _free_residual(
    residual_fn: Callable, params: Parameters, penalise: bool = False
) -> Callable:
    """Wrap ``residual_fn(values_dict) -> (n,)`` as ``f(x_free) -> (n,)``.

    With ``penalise``, tapered-bound rows are appended (see
    :func:`bound_penalty_rows`), so chi2 carries the soft-bound cost.
    """
    free = params.free_names
    fixed = {k: p.value for k, p in params.items() if not p.vary}
    lo, hi = params.bounds()
    tap = params.tapers()
    n_pen = int(np.sum(np.isfinite(tap) & (tap > 0)))

    def f(x):
        d = dict(fixed)
        d.update({k: x[i] for i, k in enumerate(free)})
        return residual_fn(d)

    if not penalise or n_pen == 0:
        return f

    def f_pen(x):
        r = f(x)
        pen = bound_penalty_rows(x, lo, hi, tap)
        return jnp.concatenate([jnp.asarray(r), jnp.asarray(pen)])

    return f_pen


def _normalise_maps(params: Parameters):
    """Physical <-> unit-box maps.

    CMA-ES starts isotropic, so bounds differing by orders of magnitude would
    leave the wide directions unexplored.  v1 normalises for the same
    reason.
    """
    lo, hi = params.search_bounds()
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError(
            "global search needs finite bounds on every free "
            "parameter (a taper of inf leaves one unbounded)"
        )
    width = hi - lo
    return (
        lambda t: (np.asarray(t) - lo) / width,
        lambda u: lo + np.asarray(u) * width,
    )


# ---------------------------------------------------------------------------
# Phase 1 -- global search
# ---------------------------------------------------------------------------


def _global_search_once(
    residual_fn: Callable, params: Parameters, config: RetrievalConfig
):
    """CMA-ES over the unit box.

    Args:
        residual_fn: ``f(values_dict) -> residual vector``.
        params: Starting values and bounds.
        config: See :class:`RetrievalConfig`.

    Returns:
        ``(params, info)`` with ``params`` at the best point found.
    """
    import cma  # host-side optimiser; only the objective touches the device

    free = params.free_names
    to_u, to_x = _normalise_maps(params)
    # Penalised: the soft box lets the search cross a tapered bound, and this is
    # what makes crossing it cost something.
    f = _free_residual(residual_fn, params, penalise=True)
    chi2 = jax.jit(lambda x: jnp.sum(f(x) ** 2))

    n_eval = [0]
    trace: List[Tuple[int, float, float]] = []
    best = [np.inf]

    n_bad = [0]

    def obj(u):
        n_eval[0] += 1
        theta = to_x(np.clip(u, 0.0, 1.0))
        v = float(chi2(jnp.asarray(theta)))
        if not np.isfinite(v):
            n_bad[0] += 1
            if config.verbose and n_bad[0] <= 20:
                vals = "  ".join(f"{k}={t:+.4g}" for k, t in zip(free, theta))
                print(
                    f"    [non-finite chi2 #{n_bad[0]} at eval "
                    f"{n_eval[0]}]  {vals}",
                    flush=True,
                )
            # CMA-ES is derivative-free, so a hard reject is safe here.  inf,
            # not nan: cma treats nan as "unevaluated" and can stall on it.
            return float(np.inf)
        if v < best[0]:
            best[0] = v
            trace.append((n_eval[0], time.perf_counter(), v))
        return v

    if len(free) < 2:
        # cma adapts a covariance matrix, which needs at least two directions to
        # mean anything.  At n = 1 its bound-transform initialisation is also
        # unreliable: it intermittently raises "not yet initialized
        # (dimension needed)" from cma.transformations.  An explicit error is
        # raised instead.
        raise ValueError(
            f"CMA-ES needs at least 2 free parameters; got {len(free)} "
            f"({free}).  For a single parameter use phases='local' -- "
            f"Levenberg-Marquardt handles 1-D fine."
        )
    if not config.cma_seed:
        print(
            "    [cma] WARNING: cma_seed is 0/None, which cma treats as "
            "'time' -- this run is NOT reproducible",
            flush=True,
        )
    budget = 100 if config.trial_run else config.cma_maxfevals
    opts = cma.CMAOptions()
    opts["bounds"] = [[0.0] * len(free), [1.0] * len(free)]
    opts["maxfevals"] = budget
    opts["verbose"] = -9
    opts["verb_log"] = 0
    opts["seed"] = config.cma_seed
    # As in v1, cma's own early-stopping heuristics are disabled (the loop
    # below); the run stops on the budget or on the plateau rule.
    opts["popsize"] = max(
        4, int(round((4 + 3 * np.log(len(free))) * config.cma_popsize_factor))
    )
    for k, v in (
        ("CMA_diagonal", 0),
        ("tolx", 0),
        ("tolfun", 0),
        ("tolstagnation", int(1e9)),
        ("tolconditioncov", 1e30),
        ("tolflatfitness", int(1e9)),
        ("maxiter", int(1e9)),
    ):
        opts[k] = v

    t0 = time.perf_counter()
    es = cma.CMAEvolutionStrategy(
        to_u(params.to_vector()).tolist(), config.cma_sigma0, opts
    )
    # Explicit ask/tell, as in v1.  ``es.optimize()`` is not equivalent: it
    # goes through ``ask_and_eval``, which resamples infeasible or non-finite
    # candidates, so the trajectory differs from v1's and the evaluation count
    # no longer matches what the objective saw.
    plateau_win = int(config.cma_plateau_window or default_plateau_window(budget))
    every = int(config.cma_progress_every or max(1, budget // 50))
    n_data = int(np.asarray(f(params.to_vector())).size)
    history: List[float] = []
    stop_reason = "budget"
    last_shown = [np.inf]
    if config.verbose:
        print(
            f"    [cma] popsize {opts['popsize']}, sigma0 "
            f"{config.cma_sigma0:g}, budget {budget} evals; plateau "
            + (
                f"< {config.cma_plateau_thr*100:.1f}% over {plateau_win} gens"
                if config.cma_plateau_thr > 0
                else "DISABLED"
            ),
            flush=True,
        )
        print(
            f"    [cma] {'gen':>4s} {'evals':>6s} {'budget':>7s} "
            f"{'chi2':>12s} {'red-chi2':>11s}  note",
            flush=True,
        )
    while not es.stop():
        X = es.ask()
        fit = [obj(x) for x in X]
        es.tell(X, fit)
        fbest = float(es.result.fbest)  # NB: `best` is obj()'s closure cell
        history.append(fbest)
        gen, ev = int(es.result.iterations), int(es.result.evaluations)
        if config.verbose:
            improved = fbest < last_shown[0] * 0.99
            if gen == 1 or gen % every == 0 or improved:
                note = (
                    f"down {100*(1-fbest/last_shown[0]):.1f}%"
                    if improved and np.isfinite(last_shown[0])
                    else ""
                )
                print(
                    f"    [cma] {gen:>4d} {ev:>6d} {100*ev/budget:>6.1f}% "
                    f"{fbest:>12.5e} {fbest/max(n_data, 1):>11.4g}  {note}",
                    flush=True,
                )
                if improved:
                    last_shown[0] = fbest
        if config.cma_plateau_thr > 0 and len(history) >= plateau_win:
            oldest = history[-plateau_win]
            rel = (oldest - history[-1]) / max(abs(oldest), 1e-12)
            if rel < config.cma_plateau_thr:
                stop_reason = "plateau"
                if config.verbose:
                    print(
                        f"    [cma] plateau: best improved {rel*100:.2f}% "
                        f"over {plateau_win} generations "
                        f"(threshold {config.cma_plateau_thr*100:.1f}%); "
                        f"stopping at {ev}/{budget} evals "
                        f"({100*ev/budget:.0f}% of budget)",
                        flush=True,
                    )
                break
    elapsed = time.perf_counter() - t0
    if config.verbose:
        print(
            f"    [cma] finished: {int(es.result.evaluations)} evals, "
            f"best chi2 {float(es.result.fbest):.6e}, "
            f"stop '{stop_reason}', {elapsed:.0f}s",
            flush=True,
        )

    out = params.updated(to_x(es.result.xbest))
    if n_bad[0]:
        print(
            f"  [global] {n_bad[0]}/{n_eval[0]} evaluations were non-finite "
            f"({100*n_bad[0]/max(n_eval[0], 1):.1f}%)",
            flush=True,
        )
    info = dict(
        method="cma",
        n_eval=n_eval[0],
        chi2=float(es.result.fbest),
        n_nonfinite=n_bad[0],
        seconds=elapsed,
        stop_reason=stop_reason,
        n_generations=len(history),
        plateau_window=plateau_win,
        fbest_history=list(history),
        trace=[(n, t - t0, c) for n, t, c in trace],
    )
    return out, info


def run_global_search(
    residual_fn: Callable, params: Parameters, config: RetrievalConfig
):
    """Global search, optionally restarted from fresh starting points.

    With ``cma_restarts = 0`` this is one CMA-ES run and nothing else.  Above
    zero it runs ``1 + cma_restarts`` searches and keeps the best, which is
    what makes a wide box usable -- see
    :attr:`RetrievalConfig.cma_restarts` for why.

    Each restart gets its own seed, derived from ``cma_seed`` and never zero,
    because ``cma`` reads a seed of 0 as "use the clock".

    Args:
        residual_fn: ``f(values_dict) -> residual vector``.
        params: Starting values and bounds.
        config: See :class:`RetrievalConfig`.

    Returns:
        ``(params, info)`` at the best point over all restarts.  ``info`` is
        the winning run's, plus ``restarts`` (every run's chi2, in order),
        ``restart_won`` (which one) and a summed ``n_eval``.
    """
    n_restarts = max(0, int(config.cma_restarts))
    if n_restarts == 0:
        return _global_search_once(residual_fn, params, config)

    if config.cma_restart_from not in ("sample", "best"):
        raise ValueError(
            f"cma_restart_from must be 'sample' or 'best', "
            f"got {config.cma_restart_from!r}"
        )

    free = params.free_names
    lo, hi = params.search_bounds()
    log_names = set(config.cma_log_params or ())
    rng = np.random.default_rng(config.cma_seed or 1)
    if not config.cma_seed:
        # The caller asked for a seed that cma reads as the clock; the restart
        # loop substitutes 1 so the sequence is reproducible, and warns.
        warnings.warn(
            "cma_seed is 0/None, which cma treats as a time seed and is "
            "therefore NOT reproducible; the restart loop is using seed 1 "
            "instead. Set cma_seed explicitly to choose.",
            RuntimeWarning,
            stacklevel=2,
        )
        if config.verbose:
            print(
                "    [cma] cma_seed is 0/None (cma would treat that as time, "
                "NOT reproducible); using seed 1 for the restart sequence",
                flush=True,
            )

    def sampled_start() -> np.ndarray:
        x = np.empty(len(free))
        for j, name in enumerate(free):
            a, b = lo[j], hi[j]
            if name in log_names and a > 0 and b > 0:
                # Uniform in the decade, not in the value: a 6-decade box
                # sampled uniformly puts 90% of starts in the top decade.
                x[j] = float(10 ** rng.uniform(np.log10(a), np.log10(b)))
            else:
                x[j] = float(rng.uniform(a, b))
        return x

    best_out = best_info = None
    chi2s: List[float] = []
    total_evals = 0
    won = 0
    for k in range(n_restarts + 1):
        cfg = replace(
            config,
            # Never 0: cma treats it as the clock, which would silently make
            # the whole sequence irreproducible.
            cma_seed=int(config.cma_seed or 1) + 1000 * k,
            cma_restarts=0,
        )
        if k > 0 and config.cma_restart_popsize_factor != 1.0:
            grow = float(config.cma_restart_popsize_factor) ** k
            cfg = replace(cfg, cma_popsize_factor=grow)
        start = params
        if k > 0:
            start = (
                best_out
                if config.cma_restart_from == "best" and best_out is not None
                else params.updated(sampled_start())
            )
        out, info = _global_search_once(residual_fn, start, cfg)
        chi2s.append(float(info["chi2"]))
        total_evals += int(info.get("n_eval", 0))
        if best_info is None or info["chi2"] < best_info["chi2"]:
            best_out, best_info, won = out, info, k
        if config.verbose:
            mark = " *" if won == k else ""
            print(
                f"    [cma] restart {k}/{n_restarts}: chi2 {info['chi2']:.6e}"
                f"  ({info['n_generations']} gen, {info['stop_reason']}){mark}",
                flush=True,
            )
            # The run's best point, so the log shows which basin each restart
            # found -- otherwise only the overall winner is ever reported.
            print(
                "    [cma]   "
                + "  ".join(f"{n}={out[n].value:.6g}" for n in out.free_names),
                flush=True,
            )
    assert best_info is not None and best_out is not None
    best_info = dict(best_info)
    best_info.update(
        restarts=chi2s, restart_won=won, n_eval=total_evals, n_restarts=n_restarts
    )
    if config.verbose:
        print(
            f"    [cma] best of {n_restarts + 1} runs: chi2 "
            f"{best_info['chi2']:.6e} from restart {won}; "
            f"median {float(np.median(chi2s)):.6e}",
            flush=True,
        )
    return best_out, best_info


# ---------------------------------------------------------------------------
# Phase 2 -- local polish and the Laplace approximation
# ---------------------------------------------------------------------------


def make_jacobian(residual_fn: Callable, params: Parameters, config: RetrievalConfig):
    """Build the Jacobian evaluator the local polish will use.

    Separate from :func:`run_local_polish` so it can be built (and compiled)
    once and called many times, e.g. by a benchmark that should time
    evaluation rather than compilation.

    Returns:
        ``(jac, mode, res)``.  ``jac(x, r0=None)`` returns the Jacobian, reusing
        ``r0`` as the finite-difference base when given; ``res(x)`` is the jitted
        free-parameter residual.
    """
    # Declare how many derivative arrays will ride along *before* the
    # residual is compiled: it picks its pulse chunk size at compile time,
    # and a batched Jacobian holds 1 + n_free copies of the kernel's working
    # arrays.
    from .resources import set_tangent_width

    n_free = len(params.free_names)
    mode = config.lm_jacobian_mode
    if mode == "auto":
        if config.max_grid_elements:
            from .resources import jacobian_mode

            mode, why = jacobian_mode(config.max_grid_elements, n_free)
        else:
            mode, why = "columnwise", (
                "no max_grid_elements given; taking the " "memory-safe path"
            )
        if config.verbose:
            print(f"    [LM] jacobian {mode}: {why}", flush=True)
    # Finite differences carry no derivative arrays at all, so the residual's
    # automatic pulse chunk stays at full size; the forward modes shrink it in
    # proportion to the 1 + n_tangents copies they hold.
    set_tangent_width(0 if mode == "fd" else (1 if mode == "columnwise" else n_free))

    # The soft box, so a tapered bound can be crossed; the penalty rows below
    # are what make it expensive.
    lo, hi = params.search_bounds()
    f = _free_residual(residual_fn, params, penalise=True)
    res = jax.jit(f)
    if mode == "fd":
        # n_free plain residual evaluations, which is what v1 did (lmfit ->
        # scipy least_squares with no `jac`, hence 2-point differences).  Costs
        # n_free units against columnwise forward mode's 2*n_free, and -- the
        # bigger effect -- needs no derivative arrays in memory, so nothing
        # halves the pulse chunk and jacobian_mode's batched-vs-columnwise
        # question is moot.
        #
        # The step is set against the residual's floating-point noise, not
        # machine precision: see RetrievalConfig.lm_fd_step.
        rel_step = float(config.lm_fd_step)

        def jac(x, r0=None):
            x = np.asarray(x, dtype=float)
            base = np.asarray(res(jnp.asarray(x))) if r0 is None else np.asarray(r0)
            cols = []
            for j in range(n_free):
                h0 = rel_step * max(1.0, abs(x[j]))
                # Step inward if forward would leave the box, so a difference
                # never straddles a bound and picks up the projection.
                if x[j] + h0 > hi[j]:
                    h0 = -h0
                col = None
                # Try the chosen direction, then the other one.  Widening a box
                # to let a search explore also lets it probe into regions where
                # the kernel overflows; a Jacobian column must not be abandoned
                # because one side of it happened to land there.
                for h in (h0, -h0):
                    if not (lo[j] <= x[j] + h <= hi[j]):
                        continue
                    xp = x.copy()
                    xp[j] = x[j] + h
                    dh = xp[j] - x[j]  # the step actually taken
                    if dh == 0.0:
                        continue
                    trial = np.asarray(res(jnp.asarray(xp)))
                    if np.all(np.isfinite(trial)):
                        col = (trial - base) / dh
                        break
                if col is None:
                    # Both sides non-finite: report zero sensitivity rather than
                    # a NaN that would poison the whole linear system.
                    col = np.zeros_like(base)
                    if config.verbose:
                        print(
                            f"    [LM] non-finite on both sides of "
                            f"{params.free_names[j]}; column set to zero",
                            flush=True,
                        )
                cols.append(col)
            return np.stack(cols, axis=1)

    elif mode == "columnwise":
        # n sequential forward-mode passes (JVPs), one per parameter.  Same
        # total arithmetic as jacfwd, but only one derivative array is held at
        # a time, so peak memory is 2x a plain residual instead of (1 + n)x.
        _jvp = jax.jit(lambda x, v: jax.jvp(f, (x,), (v,))[1])
        _basis = np.eye(n_free)

        def jac(x, r0=None):
            return np.stack(
                [np.asarray(_jvp(jnp.asarray(x), jnp.asarray(e))) for e in _basis],
                axis=1,
            )

    else:
        _jacfwd = jax.jit(jax.jacfwd(f))

        def jac(x, r0=None):
            return np.asarray(_jacfwd(jnp.asarray(x)))

    if config.verbose:
        print(f"    [LM] jacobian mode: {mode} ({n_free} free params)", flush=True)
    return jac, mode, res


def run_local_polish(
    residual_fn: Callable, params: Parameters, config: RetrievalConfig
):
    """Levenberg-Marquardt on the residual vector.

    The Jacobian comes from ``make_jacobian``: 2-point finite differences
    by default (``lm_jacobian_mode="fd"``, relative step ``lm_fd_step``), or
    forward mode (``"columnwise"``/``"batched"``) on request.  Gauss-Newton
    rather than BFGS on the scalar chi2: a Jacobian costs ``n_free`` residual
    evaluations by FD, or about 5 by ``jacfwd``, against about 32 for one
    reverse-mode gradient of chi2 (the table in the module docstring), and
    the same Jacobian yields ``J^T J`` -- the covariance -- at no extra cost.

    Each trial step is projected (clipped) into the search box,
    :meth:`Parameters.search_bounds`.  Parameters on a bound whose step points
    outward are frozen and the step re-solved in the remaining subspace.
    Tapered bounds additionally contribute smooth penalty rows
    (:func:`bound_penalty_rows`) to the residual, so they enter the Jacobian
    like any other residual.
    """
    jac, mode, res = make_jacobian(residual_fn, params, config)
    # The soft box: trial steps are projected into what the search is
    # allowed to explore, not into the nominal bound, or a tapered bound
    # would be uncrossable however shallow its penalty.
    lo, hi = params.search_bounds()

    x = params.to_vector()
    r = np.asarray(res(jnp.asarray(x)))
    cost = float(r @ r)
    lam = config.lm_lambda0
    n_res = n_jac = 0
    t0 = time.perf_counter()

    n_bad = 0
    bound_tol = 1e-12
    n_iter = 0
    reason = "max_iter"
    for _ in range(config.lm_max_iter):
        n_iter += 1
        t_iter = time.perf_counter()
        J = jac(x, r)  # r is the residual at x; FD reuses it as its base
        n_jac += 1
        if not np.all(np.isfinite(J)):
            n_bad += 1
            reason = "non-finite Jacobian"
            if config.verbose:
                print(
                    f"    [LM] non-finite Jacobian at "
                    f"{dict(zip(params.free_names, np.round(x, 6)))}; stopping",
                    flush=True,
                )
            break
        JTJ = J.T @ J
        g = J.T @ r

        # --- active set -------------------------------------------------
        # A parameter sitting on a bound whose step would push it further out
        # is *constrained*: leaving it in the linear system means solving for a
        # move that clipping then throws away, and the small leftover progress
        # may never trip lm_tol, so the loop would run to its iteration cap.
        # Freeze those directions and re-solve in the free subspace, repeating
        # until the set stops changing.
        free = np.ones_like(x, dtype=bool)
        dx = np.zeros_like(x)
        for _ in range(len(x) + 1):
            idx = np.flatnonzero(free)
            if idx.size == 0:
                break
            A = JTJ[np.ix_(idx, idx)]
            A = A + lam * np.diag(np.maximum(np.diag(A), 1e-12))
            try:
                step = np.linalg.solve(A, -g[idx])
            except np.linalg.LinAlgError:
                step = np.zeros(idx.size)
            dx[:] = 0.0
            dx[idx] = step
            newly = (
                ((x <= lo + bound_tol) & (dx < 0)) | ((x >= hi - bound_tol) & (dx > 0))
            ) & free
            if not newly.any():
                break
            free &= ~newly

        # Converged when the projected gradient is flat: the correct test under
        # constraints, since ||g|| itself stays large at an active bound.
        if free.any() and np.linalg.norm(g[free]) <= config.lm_gtol * max(
            1.0, np.linalg.norm(r)
        ):
            reason = "projected gradient"
            break
        if not free.any():
            reason = "all parameters at bounds"
            break

        improved = False
        rel = np.inf
        for _ in range(12):
            if not np.all(np.isfinite(dx)):
                lam *= 10.0
                break
            xn = np.clip(x + dx, lo, hi)
            rn = np.asarray(res(jnp.asarray(xn)))
            n_res += 1
            cn = float(rn @ rn)
            if not np.isfinite(cn):
                n_bad += 1
                if config.verbose:
                    vals = "  ".join(
                        f"{k}={v:+.4g}" for k, v in zip(params.free_names, xn)
                    )
                    print(f"    [LM] non-finite chi2 at  {vals}", flush=True)
                lam *= 10.0
                dx *= 0.5
                continue
            if cn < cost:
                rel = (cost - cn) / max(cost, 1e-300)
                x, r, cost = xn, rn, cn
                lam = max(lam * 0.3, 1e-12)
                improved = True
                break
            lam *= 10.0
            dx *= 0.5
        if config.verbose:
            # One progress line per iteration, so a long polish can be
            # monitored from outside the process.
            gnorm = float(np.linalg.norm(g[free])) if free.any() else 0.0
            print(
                f"    [LM] iter {n_iter:3d}  chi2 {cost:.8e}  "
                f"rel {rel:.2e}  lambda {lam:.1e}  |g_free| {gnorm:.3e}  "
                f"free {int(free.sum())}/{len(x)}  "
                f"{time.perf_counter() - t_iter:.1f}s",
                flush=True,
            )
        if not improved:
            reason = "no improving step"
            break
        if rel < config.lm_tol:
            reason = "relative cost"
            break

    J = jac(x, r)
    n_jac += 1
    from .resources import set_tangent_width

    set_tangent_width(0)
    out = params.updated(x)
    info = dict(
        method="levenberg-marquardt",
        n_residual=n_res,
        n_jacobian=n_jac,
        n_nonfinite=n_bad,
        n_iter=n_iter,
        stop_reason=reason,
        jacobian_mode=mode,
        chi2=cost,
        seconds=time.perf_counter() - t0,
        jacobian=J,
    )
    return out, info


def laplace_covariance(
    J: np.ndarray, chi2: float, n_data: int, n_vary: int, scale_covar: bool = True
) -> Optional[np.ndarray]:
    r"""Covariance from the Gauss-Newton Hessian, ``(J^T J)^{-1}``.

    The residuals are already divided by ``sigma``, so ``chi2 = sum r^2`` and
    ``-\log L = chi2/2``.  The Hessian of the negative log-likelihood is then
    ``J^T J`` (dropping the second-derivative term, which vanishes at a good
    fit), giving ``Cov = (J^T J)^{-1}`` -- no factor of two.  Taking
    ``jax.hessian`` of chi2 and inverting it would need that factor, and is
    far slower: 168 s against 1.14 s for ``J^T J`` in
    ``benchmarks/RESULTS_argon_step1.md``.

    Args:
        J: Jacobian of the residual vector, ``(n_data, n_vary)``.
        chi2: Sum of squared residuals at the optimum.
        n_data: Number of residuals.
        n_vary: Number of free parameters.
        scale_covar: Multiply by reduced chi2, as lmfit does by default.  Right
            when ``sigma`` encodes relative weights rather than absolute
            uncertainties.

    Returns:
        ``(n_vary, n_vary)`` covariance, or ``None`` if ``J^T J`` is singular.
    """
    JTJ = J.T @ J
    try:
        cov = np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(cov)):
        return None
    if scale_covar:
        dof = max(n_data - n_vary, 1)
        cov = cov * (chi2 / dof)
    return cov


# ---------------------------------------------------------------------------
# Phase 3 -- affine-invariant ensemble sampler
# ---------------------------------------------------------------------------


def _stretch_step(log_prob_batch, x, lp, key, a, lo, hi):
    """One Goodman & Weare stretch sweep, both halves.

    The ensemble is split in two; each half is proposed against the *other*
    half only.  That is what keeps the moves valid when a whole half is updated
    simultaneously, and it is what makes the update vectorisable.
    """
    n, d = x.shape
    half = n // 2
    n_acc = jnp.asarray(0, dtype=jnp.int32)  # traced; stays an array

    for first in (True, False):
        # `first` is a Python bool, so these slices are fixed when the step is
        # compiled and only the active half is ever handed to the model.  Masking a full-ensemble
        # evaluation instead would double the cost of the whole sampler, which
        # is the dominant term here.
        sl = slice(0, half) if first else slice(half, n)
        comp_lo = half if first else 0
        x_act, lp_act = x[sl], lp[sl]

        key, k_partner, k_z, k_acc = jax.random.split(key, 4)
        partner = comp_lo + jax.random.randint(k_partner, (half,), 0, half)
        xj = x[partner]

        # z ~ g(z) = 1/sqrt(z) on [1/a, a]
        u = jax.random.uniform(k_z, (half,))
        z = ((a - 1.0) * u + 1.0) ** 2 / a

        y = xj + z[:, None] * (x_act - xj)
        inside = jnp.all((y >= lo) & (y <= hi), axis=-1)
        # Out-of-box proposals are rejected outright: a Metropolis
        # accept/reject on a prior, never differentiated.  With
        # mcmc_unbounded the box passed in is (-inf, inf), so nothing is
        # rejected here.
        lp_y = jnp.where(inside, log_prob_batch(y), -jnp.inf)

        log_acc = (d - 1.0) * jnp.log(z) + lp_y - lp_act
        accept = jnp.log(jax.random.uniform(k_acc, (half,))) < log_acc
        x = x.at[sl].set(jnp.where(accept[:, None], y, x_act))
        lp = lp.at[sl].set(jnp.where(accept, lp_y, lp_act))
        n_acc = n_acc + jnp.sum(accept)

    return x, lp, key, n_acc


def _walker_chunk(config: RetrievalConfig, n_walk: int, profile=None) -> int:
    """Walkers to evaluate at once for ``mcmc_walker_chunk="auto"``.

    A walker evaluates the whole residual, so on an accelerator the batch is
    planned from :attr:`RetrievalConfig.max_batch_elements` -- as many walkers
    as fit beside each other in the memory budget.  The residual is opaque, so
    without that number it returns 1 (one walker at a time) rather than risk
    running out of device memory.  On a CPU one grid already saturates the
    cores, so it is 1 either way.
    """
    from .resources import detect, plan_kernel

    prof = profile or detect()
    if prof.platform == "cpu" or not config.max_batch_elements:
        return 1
    return plan_kernel(
        int(config.max_batch_elements), 1, n_outer=n_walk, profile=prof
    ).outer_chunk


def run_mcmc(
    residual_fn: Callable,
    params: Parameters,
    config: RetrievalConfig,
    cov: Optional[np.ndarray] = None,
    sigma_scale: float = 1.0,
):
    """Affine-invariant ensemble sampling -- emcee's algorithm, in JAX.

    Gradient-free by design.  NUTS takes a gradient at every step of its
    trajectory, and a reverse-mode gradient of this objective costs about 32
    residual evaluations (the table in the module docstring), so even a
    32-step trajectory would cost about 1000 times what one ensemble sweep
    costs per walker.  Walkers are evaluated with ``jax.lax.map`` (a compiled
    loop) in batches of
    ``mcmc_walker_chunk`` walkers (1 on a CPU by default; see
    ``_walker_chunk``).

    Args:
        residual_fn: ``f(values_dict) -> residual vector``.
        params: Starting point; usually the phase-2 optimum.
        config: See :class:`RetrievalConfig`.
        cov: Laplace covariance used to seed the walker ball.  Falls back to
            ``mcmc_init_scatter`` when ``None``.
        sigma_scale: Multiplies the assumed ``sigma``, i.e. divides chi2 by
            ``sigma_scale**2``.  This is what keeps phases 2 and 3 describing
            the *same* posterior.  With ``scale_covar=True`` the Laplace
            covariance is inflated by reduced chi2; unless the likelihood here
            is widened to match, the two phases report error bars differing by
            ``sqrt(redchi)`` -- large whenever reduced chi2 is far above 1,
            which looks like a bug in one of them and is really a mismatch of
            assumptions.

    Returns:
        ``(params, info)`` with ``stderr`` set from the posterior.
    """
    free = params.free_names
    d = len(free)
    lo, hi = params.search_bounds()
    f = _free_residual(residual_fn, params, penalise=True)

    inv_var = 1.0 / (sigma_scale**2)

    def log_prob_one(x):
        r = f(x)
        lp_ = -0.5 * inv_var * jnp.sum(r**2)
        # A wider box lets walkers probe where the kernel overflows.  Mapping
        # non-finite to -inf rejects those moves cleanly; leaving NaN would rely
        # on every downstream comparison being False by accident.
        return jnp.where(jnp.isfinite(lp_), lp_, -jnp.inf)

    n_walk = config.mcmc_nwalkers or max(32, 4 * d)
    if n_walk % 2:
        n_walk += 1
    chunk: Union[int, str] = config.mcmc_walker_chunk
    if chunk == "auto":
        chunk = _walker_chunk(config, n_walk)
    chunk = max(1, int(chunk))
    log_prob_batch = jax.jit(lambda X: jax.lax.map(log_prob_one, X, batch_size=chunk))

    n_steps = 50 if config.trial_run else config.mcmc_nsteps

    # --- initial ball: Laplace covariance if we have it -----------------
    rng = np.random.default_rng(config.mcmc_seed)
    # Centre the ball inside the box even if the start point is outside it.
    # Otherwise every walker clips to the same wall, the ensemble has zero
    # spread in that coordinate, and a stretch move -- which proposes along
    # differences between walkers -- can never move it again.
    x0 = np.clip(params.to_vector(), lo, hi)
    if cov is not None and np.all(np.isfinite(cov)):
        try:
            start = rng.multivariate_normal(x0, cov, size=n_walk)
        except np.linalg.LinAlgError:
            start = x0 + rng.normal(size=(n_walk, d)) * config.mcmc_init_scatter
    else:
        scale = config.mcmc_init_scatter * np.where(np.isfinite(hi - lo), hi - lo, 1.0)
        start = x0 + rng.normal(size=(n_walk, d)) * scale
    if not config.mcmc_unbounded:
        start = np.clip(start, lo, hi)

    # Checkpoint to disk when output_dir is set, so a crash during sampling
    # keeps the steps already drawn.
    writer = None
    if config.output_dir:
        from pathlib import Path

        out_dir = Path(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = ChainWriter(
            out_dir / f"chain_{config.medium_name}",
            n_walk,
            d,
            flush_every=max(1, config.mcmc_flush_every),
            resume=config.mcmc_resume,
        )

    # --- resume: continue the stored chain rather than restarting ---------
    prior_chain = prior_lnp = None
    if writer is not None and writer.resumed_from > 0:
        prior_chain, prior_lnp = load_chain(writer.path)
        start = np.asarray(prior_chain[-1])
        if config.verbose:
            print(
                f"    [mcmc] continuing a stored chain at step "
                f"{writer.resumed_from}",
                flush=True,
            )

    x = jnp.asarray(start)
    lp = log_prob_batch(x)
    # Offset the key by what is already on disk.  Reusing PRNGKey(seed) would
    # replay the same random stream over a continued chain, which correlates
    # the new samples with the old ones for no reason.
    key = jax.random.PRNGKey(config.mcmc_seed + (writer.resumed_from if writer else 0))
    if config.mcmc_unbounded:
        lo_j = jnp.full_like(jnp.asarray(lo), -jnp.inf)
        hi_j = jnp.full_like(jnp.asarray(hi), jnp.inf)
    else:
        lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    n_acc = 0
    n_drawn = 0
    if config.verbose:
        box = "unbounded (likelihood only)" if config.mcmc_unbounded else "boxed"
        where = (
            f"{box}; checkpointing to {writer.path} ({writer.backend})"
            if writer is not None
            else f"{box}; not checkpointed (no output_dir)"
        )
        print(
            f"    [mcmc] {n_walk} walkers x {n_steps} steps, "
            f"walker chunk {chunk}; {where}",
            flush=True,
        )

    every = max(1, config.mcmc_progress_every)
    t0 = time.perf_counter()
    max_segments = max(1, config.mcmc_max_segments) if config.mcmc_extend_chain else 1
    segments: List[np.ndarray] = (
        [] if prior_chain is None else [np.asarray(prior_chain)]
    )
    lnp_segments: List[np.ndarray] = (
        [] if prior_lnp is None else [np.asarray(prior_lnp)]
    )
    tau = None
    prev_tau = None
    converged = False
    n_segments = 0
    try:
        for seg in range(max_segments):
            seg_chain = np.empty((n_steps, n_walk, d))
            seg_lnp = np.empty((n_steps, n_walk))
            for i in range(n_steps):
                x, lp, key, acc = _stretch_step(
                    log_prob_batch, x, lp, key, config.mcmc_stretch_a, lo_j, hi_j
                )
                seg_chain[i] = np.asarray(x)
                seg_lnp[i] = np.asarray(lp)
                n_acc += int(acc)
                n_drawn += 1
                if writer is not None:
                    writer.append(seg_chain[i], seg_lnp[i])
                if config.verbose and ((i + 1) % every == 0 or i == n_steps - 1):
                    el = time.perf_counter() - t0
                    rate = el / n_drawn
                    # Acceptance is the diagnostic that matters live: a stretch
                    # move drifting towards 0 or 1 is not sampling, and waiting
                    # until the end to discover that wastes the whole run.
                    print(
                        f"    [mcmc] segment {seg+1}/{max_segments} "
                        f"step {i+1:4d}/{n_steps}  "
                        f"accept {n_acc / (n_drawn * n_walk):.3f}  "
                        f"median lnP {np.median(seg_lnp[i]):+.6e}  "
                        f"{rate:.1f}s/step  "
                        f"eta {(n_steps - i - 1) * rate / 60:.0f} min",
                        flush=True,
                    )
            segments.append(seg_chain)
            lnp_segments.append(seg_lnp)
            n_segments = seg + 1
            if not config.mcmc_extend_chain:
                break

            # --- is it long enough to believe yet? ------------------------
            so_far = np.concatenate(segments, axis=0)
            tau = autocorr_time(so_far)
            n_done = so_far.shape[0]
            if not np.all(np.isfinite(tau)) or np.any(tau <= 0):
                if config.verbose:
                    print(
                        f"    [mcmc] {n_done} steps: tau not yet estimable",
                        flush=True,
                    )
                prev_tau = None
                continue
            # Length alone is not enough.  A chain still finding the typical
            # set has a tau that is still growing, so N >= 50 tau can be
            # satisfied against an underestimate; requiring tau to have
            # settled is what makes the test mean something.
            if prev_tau is None or not np.all(np.isfinite(prev_tau)):
                dtau = np.inf
            else:
                dtau = float(np.max(np.abs(prev_tau - tau) / tau))
            converged = bool(
                n_done >= config.mcmc_n_tau * np.max(tau)
                and dtau < config.mcmc_tau_rtol
            )
            if config.verbose:
                print(
                    f"    [mcmc] {n_done} steps | tau_max = {np.max(tau):.0f} | "
                    f"N/tau = {n_done / np.max(tau):.1f} "
                    f"(need {config.mcmc_n_tau:g}) | "
                    f"dtau/tau = {dtau:.3f} | "
                    + ("converged" if converged else "not converged"),
                    flush=True,
                )
            if converged:
                break
            prev_tau = tau
    finally:
        if writer is not None:
            writer.close()

    chain = np.concatenate(segments, axis=0)
    lnp = np.concatenate(lnp_segments, axis=0)
    n_total = chain.shape[0]
    if config.mcmc_extend_chain and not converged:
        msg = (
            f"MCMC chain not converged after {n_total} steps. Rerun with "
            f"mcmc_resume=True to continue it, or raise mcmc_max_segments / "
            f"mcmc_nsteps."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if config.verbose:
            print(f"    [mcmc] {msg}", flush=True)

    # Burn-in and thinning from tau where tau is known: 2*max(tau) and
    # min(tau)/2, the standard choices.  Otherwise the fixed
    # mcmc_burn_fraction and mcmc_thin.
    tau_final = autocorr_time(chain) if tau is None else tau
    if (
        config.mcmc_auto_burn_thin
        and tau_final is not None
        and np.all(np.isfinite(tau_final))
        and np.all(tau_final > 0)
    ):
        burn = min(int(2 * np.max(tau_final)), n_total // 2)
        thin = max(1, int(0.5 * np.min(tau_final)))
    else:
        burn = int(config.mcmc_burn_fraction * n_total)
        thin = max(1, config.mcmc_thin)
    flat = chain[burn::thin].reshape(-1, d)
    flat_lnp = lnp[burn::thin].reshape(-1)

    median = np.median(flat, axis=0)
    if config.mcmc_unbounded:
        # The box was not enforced, so it must not be enforced on the way out
        # either: Parameters.updated clips, which would report the wall instead
        # of the posterior.  Widen each bound to cover the range the retained
        # samples visited, so a posterior outside the original box is reported
        # as it is rather than clipped onto the edge.
        relaxed = Parameters({k: replace(p_) for k, p_ in params.items()})
        for j, k in enumerate(free):
            relaxed[k].min = float(min(relaxed[k].min, flat[:, j].min()))
            relaxed[k].max = float(max(relaxed[k].max, flat[:, j].max()))
        out = relaxed.updated(median)
    else:
        out = params.updated(median)
    out.set_stderr(np.std(flat, axis=0))
    # The highest-posterior point of the whole chain, burn-in included: a
    # point estimate is not a sample from the posterior, so burn-in does not
    # disqualify it.  Rounding starts from here, not from the medians.
    best = _best_sample(chain, lnp)
    info = dict(
        method="ensemble-mcmc",
        n_walkers=n_walk,
        n_steps=n_total,
        n_steps_drawn=n_drawn,
        n_segments=n_segments,
        resumed_from=(writer.resumed_from if writer is not None else 0),
        autocorr_time=(None if tau_final is None else np.asarray(tau_final)),
        converged=converged,
        burn=burn,
        thin=thin,
        sigma_scale=sigma_scale,
        acceptance_fraction=n_acc / max(n_drawn * n_walk, 1),
        seconds=time.perf_counter() - t0,
        flat_samples=flat,
        lnprob=flat_lnp,
        # Unflattened, for the trace plot: a trace of flattened samples
        # has no per-walker trajectory and is meaningless.  It is small
        # (154 KB for 120 steps x 32 walkers x 5 parameters in float64), so
        # there is no reason not to carry it.
        chain=chain,
        chain_lnprob=lnp,
        covar=np.cov(flat, rowvar=False),
        best_sample=None if best is None else best[0],
        best_lnprob=None if best is None else best[1],
    )
    return out, info


def _best_sample(
    samples: Optional[np.ndarray], lnprob: Optional[np.ndarray]
) -> Optional[Tuple[np.ndarray, float]]:
    """The sample with the highest log-probability, with that log-probability.

    ``samples`` may be ``(n, d)`` or ``(n_steps, n_walkers, d)``; ``lnprob``
    has the matching leading shape.  ``None`` when there is nothing to pick
    from: no log-probabilities, mismatched sizes, or none finite.
    """
    if samples is None or lnprob is None:
        return None
    s = np.asarray(samples, dtype=float)
    s = s.reshape(-1, s.shape[-1])
    lp = np.asarray(lnprob, dtype=float).reshape(-1)
    if lp.size != s.shape[0] or not np.any(np.isfinite(lp)):
        return None
    i = int(np.argmax(np.where(np.isfinite(lp), lp, -np.inf)))
    return s[i].copy(), float(lp[i])


def _snap_start(
    residual_fn: Callable,
    params: Parameters,
    candidates: Sequence[Tuple[str, Optional[np.ndarray]]],
) -> Tuple[Parameters, str]:
    """The candidate point with the lowest chi2, as a copy of ``params``.

    After sampling, ``params`` holds the posterior medians.  On a correlated
    ridge the point made of the marginal medians can lie well off the best fit
    (v1, SiO2_TBmBJ: chi2 12.2 at the optimum, 278 after rounding the medians),
    so joint rounding must start from a best point instead.  The candidates are
    the optimum sampling started from and the chain's highest-posterior sample;
    they are compared on the unpenalised chi2 that rounding itself uses.  The
    error bars of ``params`` are kept.
    """
    f = _free_residual(residual_fn, params)
    best_label, best_x, best_chi2 = "posterior median", None, np.inf
    for label, x in candidates:
        if x is None:
            continue
        x = np.asarray(x, dtype=float)
        r = np.asarray(f(params.updated(x).to_vector()), dtype=float)
        c = float(r @ r)
        if np.isfinite(c) and c < best_chi2:
            best_label, best_x, best_chi2 = label, x, c
    if best_x is None:
        return params, best_label
    return params.updated(best_x), best_label


def validation_metrics(
    residual_fn: Callable, params: Parameters, sigma: np.ndarray
) -> Dict[str, float]:
    """Out-of-sample statistics on a held-out set.

    Same keys as v1 ``compute_validation_metrics`` so the reporting code
    downstream is unchanged: ``N``, ``chisqr``, ``redchi``, ``rmse``.  Note
    v1 divides by ``N`` rather than by the degrees of freedom -- correct
    here, since no parameter was fitted to these points.

    Args:
        residual_fn: ``f(values_dict) -> (model - data) / sigma`` on the
            held-out set.
        params: Best-fit parameters.
        sigma: The per-point sigma used inside ``residual_fn``; needed to undo
            the weighting for ``rmse``, which v1 reports in data units.
    """
    r = np.asarray(residual_fn(params.values_dict))
    chisqr = float(r @ r)
    n = int(r.size)
    return {
        "N": n,
        "chisqr": chisqr,
        "redchi": chisqr / max(n, 1),
        "rmse": float(np.sqrt(np.mean((r * np.asarray(sigma)) ** 2))),
    }


# ---------------------------------------------------------------------------
# "Simplest number consistent with the error bar"
# ---------------------------------------------------------------------------


def cleanest_value(
    value: float, stderr: float, initial: Optional[float] = None
) -> float:
    """The tidiest number inside ``value +- stderr``.

    Port of v1 ``get_cleanest_value``.  This is what justifies the
    hard-coded constants in the stored parameter sets: ``a1 = 4.4``,
    ``a5 = a6 = 1``, ``a4 = 0`` were not measured to those digits, they are the
    simplest values the error bars could not exclude.  Re-deriving them is
    therefore a *test* of those constants, not a replacement for them.

    Priority, unchanged from v1:

    1. ``initial`` if the interval contains it -- keeps a previously published
       constant rather than churning it for a fit-noise-level change.
    2. ``0.0`` if the interval contains zero.
    3. The fewest-significant-figure rounding of the value or either endpoint
       that still lands inside.
    4. ``value`` itself.

    Args:
        value: Best-fit value (or posterior median).
        stderr: 1-sigma uncertainty.
        initial: Prior/published value, if any.
    """
    if stderr is None or not np.isfinite(stderr):
        return float(value)
    low, high = value - stderr, value + stderr
    if initial is not None and low <= initial <= high:
        return float(initial)
    if low <= 0.0 <= high:
        return 0.0
    for sig in range(1, 15):
        fmt = "{:." + str(sig) + "g}"
        for cand in (
            float(fmt.format(value)),
            float(fmt.format(low)),
            float(fmt.format(high)),
        ):
            if low <= cand <= high:
                return float(cand)
    return float(value)


def clean_report(
    params: Parameters, initial: Optional[Dict[str, float]] = None
) -> Dict[str, dict]:
    """Per-parameter fitted value, 1-sigma interval, and the tidiest value in it.

    Returns a dict keyed by parameter name with ``value``, ``stderr``, ``low``,
    ``high``, ``clean`` and ``initial_ok`` -- the last saying whether a
    published constant survives the interval.
    """
    initial = initial or {}
    out: Dict[str, dict] = {}
    for k in params.free_names:
        p = params[k]
        e = p.stderr
        lo = None if e is None else p.value - e
        hi = None if e is None else p.value + e
        init = initial.get(k)
        out[k] = {
            "value": p.value,
            "stderr": e,
            "low": lo,
            "high": hi,
            "clean": cleanest_value(p.value, e, init),
            "initial": init,
            "initial_ok": (
                init is not None
                and lo is not None
                and hi is not None
                and lo <= init <= hi
            ),
        }
    return out


def _conditional(
    cov: np.ndarray, x_best: np.ndarray, fixed: List[int], free: List[int], x_fixed
):
    """Gaussian conditional mean of the free block, and its covariance.

    The Schur complement of the already-rounded block.  ``pinv`` rather than
    ``inv`` because a sharp ridge -- the case joint snapping exists for --
    often gives a numerically singular sub-block.
    """
    if not fixed:
        return x_best[free].copy(), cov[np.ix_(free, free)]
    S_ff = cov[np.ix_(free, free)]
    S_fF = cov[np.ix_(free, fixed)]
    S_FF_inv = np.linalg.pinv(cov[np.ix_(fixed, fixed)])
    mean = x_best[free] + S_fF @ S_FF_inv @ (np.asarray(x_fixed) - x_best[fixed])
    return mean, S_ff - S_fF @ S_FF_inv @ S_fF.T


def snap_jointly(
    params: Parameters,
    cov: Optional[np.ndarray],
    *,
    residual_fn: Optional[Callable] = None,
    config: Optional["RetrievalConfig"] = None,
    reference: Optional[Dict[str, float]] = None,
    dchi2_budget: float = 0.25,
    order: Optional[Sequence[str]] = None,
    max_retries: int = 3,
) -> Tuple[Parameters, Dict[str, Any]]:
    """Round correlated parameters to tidy values without leaving the best fit.

    :func:`cleanest_value` applied per parameter uses the *marginal* 1-sigma
    interval.  When parameters are correlated the joint posterior is a narrow
    ridge, and a point that is comfortably inside every marginal interval can
    be far off that ridge -- the marginals describe the bounding box, not the
    region.  Here each parameter is instead rounded inside its *conditional*
    uncertainty given those already rounded, and the rest are moved to follow:

    1. Start from ``params`` as given, which should be a best-fit point, not
       the marginal medians.  After sampling, :func:`retrieve` passes the
       better (lower chi2) of the optimum sampling started from and the
       highest-posterior sample; :func:`post_process_mcmc` passes the
       highest-posterior sample.
    2. Round least-constrained first, by ``sigma / |value|``, unless ``order``
       is given.  The loosest parameter can absorb the most tidying, and doing
       it first leaves the tightly-determined ones the most room to respond.
    3. Round parameter *i* inside ``k * sigma_cond`` where
       ``k = sqrt(dchi2_budget / n)``, so that *n* roundings together cost
       about ``dchi2_budget`` in chi2.
    4. Move the rest: re-fit them with ``residual_fn`` if one is given
       ("profile" mode, exact), otherwise shift them by the Gaussian
       conditional mean ("gaussian" mode, which evaluates no model and is what
       a bare chain supports).
    5. Check the total cost.  Above ``2 * dchi2_budget`` the ridge is not
       locally Gaussian, so halve ``k`` and retry; if that never passes, give
       the unrounded values back rather than a tidy wrong answer.

    Ported from v1 ``snap_parameters_jointly`` (GASFIR 1.1.0), with a
    ``dchi2_budget`` default of 0.25 against v1's 1.0 -- see
    :attr:`RetrievalConfig.snap_dchi2_budget` for why.

    Args:
        params: Fitted parameters.  Only ``vary`` ones are rounded.
        cov: Covariance over the free parameters, in their order.  From the
            Laplace step or from the chain (``np.cov(flat_samples.T)``).
        residual_fn: ``f(values_dict) -> residuals``.  Supplying it selects
            profile mode; its absence selects gaussian mode.
        config: Used for the re-fits in profile mode.  A cheap default is
            constructed if omitted.
        reference: Published values to keep when the interval contains them.
        dchi2_budget: Total chi2 the rounding may spend.
        order: Explicit rounding order; default is least constrained first.
        max_retries: Halvings of ``k`` before giving up.

    Returns:
        ``(params, report)``.  ``params`` is a new object -- rounded if that
        came in under budget, otherwise the input values unchanged.  ``report``
        carries ``mode``, ``k``, ``budget``, ``dchi2``, ``chi2_best``,
        ``chi2_snapped``, ``accepted``, ``reason`` and a ``rows`` list of
        ``{name, best, centre, sigma_cond, value}``.
    """
    names = list(params.free_names)
    n = len(names)
    report: Dict[str, Any] = {
        "mode": "profile" if residual_fn is not None else "gaussian",
        "k": 0.0,
        "budget": float(dchi2_budget),
        "dchi2": 0.0,
        "chi2_best": float("nan"),
        "chi2_snapped": float("nan"),
        "rows": [],
        "accepted": False,
        "reason": "",
    }
    if n == 0:
        report["reason"] = "no free parameters"
        return params, report
    cov = None if cov is None else np.atleast_2d(np.asarray(cov, dtype=float))
    if cov is None or cov.shape != (n, n) or not np.all(np.isfinite(cov)):
        # Without a covariance there is no conditional interval.  Nothing is
        # rounded, rather than falling back to the marginal interval.
        report["reason"] = "no usable covariance; nothing rounded"
        return params, report

    idx = {nm: i for i, nm in enumerate(names)}
    x_best = params.to_vector()
    reference = reference or {}
    # Bound once, non-Optional, so the closures below do not each have to
    # re-establish that profile mode implies both of these are present.
    profile = residual_fn is not None
    resid: Callable = residual_fn if residual_fn is not None else (lambda d: ())
    cfg: RetrievalConfig = config if config is not None else RetrievalConfig()

    def chi2_of(x: np.ndarray) -> float:
        r = np.asarray(resid(params.updated(x).values_dict), dtype=np.float64)
        return float(np.sum(r * r))

    def reoptimise(x: np.ndarray, fixed: List[int]) -> np.ndarray:
        """Re-fit the not-yet-rounded parameters at the rounded ones."""
        p = params.updated(x)
        for j, nm in enumerate(names):
            p[nm].vary = j not in fixed
        if not p.free_names:
            return x
        out, _ = run_local_polish(resid, p, cfg)
        return np.array([out[nm].value for nm in names], dtype=float)

    if order is None:
        sig = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        rel = sig / np.maximum(np.abs(x_best), 1e-300)
        order = [names[i] for i in np.argsort(-rel)]

    chi2_best = chi2_of(x_best) if profile else float("nan")
    cov_pinv = None if profile else np.linalg.pinv(cov)
    k = float(np.sqrt(max(float(dchi2_budget), 0.0) / n))

    x = x_best.copy()
    rows: List[Dict[str, Any]] = []
    accepted = False
    dchi2 = 0.0
    chi2_snap = float("nan")
    for _ in range(max_retries + 1):
        x = x_best.copy()
        fixed: List[int] = []
        rows = []
        for nm in order:
            i = idx[nm]
            free = [j for j in range(n) if j not in fixed]
            mean, S = _conditional(cov, x_best, fixed, free, x[fixed])
            s_c = float(np.sqrt(max(float(S[free.index(i), free.index(i)]), 0.0)))
            if not profile:
                x[free] = mean
            centre = float(x[i])
            x[i] = params[nm].clipped(
                cleanest_value(centre, k * s_c, reference.get(nm))
            )
            fixed.append(i)
            if profile:
                x = reoptimise(x, fixed)
            rows.append(
                {
                    "name": nm,
                    "best": float(x_best[i]),
                    "centre": centre,
                    "sigma_cond": s_c,
                    "value": float(x[i]),
                }
            )
        if profile:
            chi2_snap = chi2_of(x)
            dchi2 = chi2_snap - chi2_best
        else:
            d = x - x_best
            dchi2 = float(d @ cov_pinv @ d)
        accepted = bool(np.isfinite(dchi2) and dchi2 <= 2.0 * float(dchi2_budget))
        if accepted:
            break
        k /= 2.0

    if not accepted:
        x = x_best.copy()
        chi2_snap = chi2_best
        dchi2 = 0.0
        report["reason"] = (
            f"rounding cost more than {2 * float(dchi2_budget):.3g} in chi2 even "
            f"after {max_retries} halvings of k; values left unrounded"
        )

    out = params.updated(x)
    for nm in names:  # a rounding does not make the error bars narrower
        out[nm].stderr = params[nm].stderr
    report.update(
        k=k,
        dchi2=float(dchi2),
        chi2_best=float(chi2_best),
        chi2_snapped=float(chi2_snap),
        rows=rows,
        accepted=accepted,
    )
    return out, report


def format_snap_report(report: Dict[str, Any]) -> str:
    """Render :func:`snap_jointly`'s report as a table."""
    rows = report.get("rows") or []
    if not rows:
        return f"  [snap] nothing rounded ({report.get('reason') or 'no rows'})"
    head = (
        f"  Joint snapping ({report['mode']} mode, "
        f"k = {float(report['k']):.3g} sigma_cond, "
        f"budget {float(report['budget']):.3g})"
    )
    w = max(len(str(r["name"])) for r in rows)
    lines = [
        head,
        f"    {'name':<{w}}  {'best':>12}  {'sigma_cond':>12}  {'rounded':>12}",
        f"    {'-' * w}  {'-' * 12}  {'-' * 12}  {'-' * 12}",
    ]
    for r in rows:
        lines.append(
            f"    {str(r['name']):<{w}}  {float(r['best']):>12.6g}  "
            f"{float(r['sigma_cond']):>12.3g}  {float(r['value']):>12.6g}"
        )
    verdict = "accepted" if report["accepted"] else "REJECTED"
    lines.append(f"    total dchi2 = {float(report['dchi2']):.4g}  [{verdict}]")
    if report.get("start"):
        lines.append(f"    rounded from: {report['start']}")
    if report.get("reason"):
        lines.append(f"    {report['reason']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def retrieve(
    residual_fn: Callable,
    params: Parameters,
    config: Optional[RetrievalConfig] = None,
    phases: str = "global,local,mcmc",
) -> RetrievalResult:
    """Run the pipeline and collect a :class:`RetrievalResult`.

    Args:
        residual_fn: ``f(values_dict) -> residual vector``, already normalised
            by ``sigma``.  Build one with
            :func:`gasfir.datasets.build_dataset` plus
            :func:`gasfir.observables.residuals`.
        params: Initial values and bounds.
        config: Settings; defaults are fine for a first pass.
        phases: Comma-separated subset of ``global``, ``local``, ``mcmc``.

    Returns:
        A :class:`RetrievalResult`.
    """
    config = config or RetrievalConfig()
    want = {p.strip() for p in phases.split(",") if p.strip()}
    timings: Dict[str, float] = {}
    g_info = l_info = None
    cov = None
    ran: List[str] = []

    if "global" in want:
        params, g_info = run_global_search(residual_fn, params, config)
        timings["global"] = g_info["seconds"]
        ran.append("global")

    n_data = int(
        np.asarray(_free_residual(residual_fn, params)(params.to_vector())).size
    )

    if "local" in want:
        params, l_info = run_local_polish(residual_fn, params, config)
        timings["local"] = l_info["seconds"]
        ran.append("local")
        cov = laplace_covariance(
            l_info["jacobian"],
            l_info["chi2"],
            n_data,
            len(params.free_names),
            config.scale_covar,
        )
        if cov is not None:
            params.set_stderr(np.sqrt(np.diag(cov)))

    m_info = None
    if "mcmc" in want:
        if l_info is not None and config.output_dir:
            # Save the local optimum before sampling, so a crash during
            # sampling does not lose it.  Restart from this with
            # ``load_result`` and ``phases="local,mcmc"``.
            from pathlib import Path

            local_path = Path(config.output_dir) / (
                f"{config.medium_name}_local_result.json"
            )
            save_result(
                RetrievalResult(
                    params=params,
                    var_names=params.free_names,
                    chisqr=float(l_info["chi2"]),
                    redchi=float(l_info["chi2"])
                    / max(n_data - len(params.free_names), 1),
                    ndata=n_data,
                    nvarys=len(params.free_names),
                    covar=cov,
                    method=",".join(ran),
                    timings=dict(timings),
                    cell=config.cell,
                ),
                local_path,
            )
            if config.verbose:
                print(f"    [local] optimum saved to {local_path}", flush=True)
        # Every program compiled so far stays loaded on the device, outside
        # the memory pool XLA reserves for arrays; after the global and local
        # phases this can leave too little GPU memory to load the sampler's
        # compiled programs, which then fails with an out-of-memory error.
        # Clear the caches first; recompiling the objective is cheap next to
        # sampling.
        jax.clear_caches()
        # Same widening the Laplace step applied, so both phases describe one
        # posterior.  redchi >> 1 means the stated sigma is optimistic, and
        # the uncertainty is taken to be sqrt(redchi) larger.
        sigma_scale = 1.0
        if config.scale_covar and l_info is not None:
            dof = max(n_data - len(params.free_names), 1)
            sigma_scale = float(np.sqrt(l_info["chi2"] / dof))
        x_opt = params.to_vector()  # the optimum sampling starts from
        params, m_info = run_mcmc(
            residual_fn, params, config, cov, sigma_scale=sigma_scale
        )
        m_info["x_opt"] = x_opt
        timings["mcmc"] = m_info["seconds"]
        ran.append("mcmc")
        cov = m_info["covar"]

    r = np.asarray(_free_residual(residual_fn, params)(params.to_vector()))
    chisqr = float(r @ r)
    nvarys = len(params.free_names)

    # Snapping is reported unconditionally and *applied* only on request: the
    # report is information, the substitution is a decision.
    #
    # The per-parameter report says whether a published constant survives its
    # own error bar.  Its "clean" column uses the marginal interval, so it is
    # substituted only for snap_mode="independent"; on correlated parameters
    # those values are off the ridge.  See RetrievalConfig.snap_mode.
    snap = clean_report(params, config.snap_reference)
    snap_joint: Optional[Dict[str, Any]] = None
    chisqr_snapped = None
    if config.snap_values and snap and config.snap_mode != "none":
        if config.snap_mode == "independent":
            snapped = params.updated([snap[k]["clean"] for k in params.free_names])
            for k in params.free_names:  # keep the fitted error bars
                snapped[k].stderr = params[k].stderr
        elif config.snap_mode == "joint":
            # After sampling, params holds the posterior medians; round from
            # the best point instead (see _snap_start).
            start, start_label = params, "fitted values"
            if m_info is not None:
                start, start_label = _snap_start(
                    residual_fn,
                    params,
                    [
                        ("optimum before sampling", m_info["x_opt"]),
                        ("best MCMC sample", m_info.get("best_sample")),
                    ],
                )
            snapped, snap_joint = snap_jointly(
                start,
                cov,
                residual_fn=residual_fn,
                config=config,
                reference=config.snap_reference,
                dchi2_budget=config.snap_dchi2_budget,
            )
            snap_joint["start"] = start_label
            if not snap_joint["accepted"]:
                snapped = params  # nothing rounded: report what was fitted
            if config.verbose:
                print(format_snap_report(snap_joint), flush=True)
        else:
            raise ValueError(
                f"snap_mode must be 'joint', 'independent' or 'none', "
                f"got {config.snap_mode!r}"
            )
        rs = np.asarray(_free_residual(residual_fn, snapped)(snapped.to_vector()))
        chisqr_snapped = float(rs @ rs)
        params = snapped
        if config.verbose:
            print(
                f"  [snap] chi2 {chisqr:.6e} -> {chisqr_snapped:.6e} "
                f"({100*(chisqr_snapped-chisqr)/max(chisqr, 1e-300):+.2f}%)",
                flush=True,
            )
        chisqr = chisqr_snapped

    return RetrievalResult(
        params=params,
        var_names=params.free_names,
        chisqr=chisqr,
        redchi=chisqr / max(n_data - nvarys, 1),
        ndata=n_data,
        nvarys=nvarys,
        covar=cov,
        flat_samples=None if m_info is None else m_info["flat_samples"],
        lnprob=None if m_info is None else m_info["lnprob"],
        chain=None if m_info is None else m_info.get("chain"),
        chain_lnprob=None if m_info is None else m_info.get("chain_lnprob"),
        acceptance_fraction=(None if m_info is None else m_info["acceptance_fraction"]),
        global_result=g_info,
        local_result=l_info,
        method=",".join(ran),
        timings=timings,
        snap=snap,
        snap_joint=snap_joint,
        chisqr_snapped=chisqr_snapped,
        cell=config.cell,
    )


# ---------------------------------------------------------------------------
# fit: pulses and yields in, fitted parameter set out
# ---------------------------------------------------------------------------

#: Search box of each kernel parameter in :func:`fit`, in physical units.
#: ``a0`` is per atom.  The floors of ``a1``, ``a3`` and ``a4`` are numerical
#: limits: at ``a1 = 0`` the kernel is singular at ``T = 0``; the damping goes
#: as ``a1 a3``, so a large negative product overflows ``exp()``; below
#: ``a4 = -1.5`` the pre-exponential grows with ``T``.
FIT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "a0": A0_PER_ATOM_BOUNDS,
    "a1": (1e-6, 100.0),
    "a2": (-5.0, 20.0),
    "a3": (-5.0, 20.0),
    "a4": (-1.5, 5.0),
}

#: Parameters :func:`fit` can vary, in the order they are reported.
FIT_NAMES = ("E_g", "a0", "a1", "a2", "a3", "a4", "m_eff", "alpha_pol")


def _duration_buckets(pulses, n_buckets: int) -> List[np.ndarray]:
    """Indices of the pulses, split into ``n_buckets`` groups by duration."""
    width = np.array([float(hi - lo) for lo, hi in (p.time_interval() for p in pulses)])
    order = np.argsort(width, kind="stable")
    return [idx for idx in np.array_split(order, n_buckets) if len(idx)]


def _log_a0_to_a0(result: "RetrievalResult") -> "RetrievalResult":
    """Report ``a0`` for a fit run on ``log10_a0``: values, errors, samples."""
    ln10 = float(np.log(10.0))
    params = Parameters()
    for k, p in result.params.items():
        if k != "log10_a0":
            params[k] = p
            continue
        a0 = 10.0**p.value
        params["a0"] = Parameter(
            a0,
            p.vary,
            10.0**p.min,
            10.0**p.max,
            stderr=None if p.stderr is None else a0 * ln10 * p.stderr,
        )
    names = ["a0" if k == "log10_a0" else k for k in result.var_names]
    out = replace(result, params=params, var_names=names)
    if "log10_a0" in result.var_names:
        i = result.var_names.index("log10_a0")
        if result.covar is not None:
            scale = np.ones(len(names))
            scale[i] = params["a0"].value * ln10
            out.covar = result.covar * np.outer(scale, scale)
        for attr in ("flat_samples", "chain"):
            arr = getattr(result, attr)
            if arr is not None:
                arr = np.array(arr, copy=True)
                arr[..., i] = 10.0 ** arr[..., i]
                setattr(out, attr, arr)
    return out


def fit(
    pulses,
    Y,
    medium: str,
    *,
    sigma=None,
    relative_sigma: float = 1e-2,
    E_g: Optional[float] = None,
    cell: Optional[Cell] = None,
    start: Optional[Dict[str, float]] = None,
    fixed: Optional[Sequence[str]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    log_a0: bool = False,
    n_buckets: Optional[int] = None,
    dt: float = 2.0,
    dT: Union[float, str] = "auto",
    config: Optional[RetrievalConfig] = None,
    phases: str = "global,local,mcmc",
    validation: Optional[Tuple] = None,
    report: bool = True,
) -> RetrievalResult:
    r"""Fit a parameter set to the yields ``Y`` of ``pulses``.

    The defaults come from ``medium``:

    * a published set (:func:`~gasfir.parameter_sets.get_parameters` knows the
      name): the fit starts from its values and uses its ``E_g`` and cell;
    * any other name: a cold start, with ``E_g`` from ``E_g=`` or, for an
      element, from :func:`~gasfir.atomic_data.get_ionization_potential`.

    A medium with a cell is a solid: ``Y`` is then the excited electron
    density per atom, :math:`n_e = \int\Gamma\,\mathrm{d}t`, and the model is
    fitted to it.  For an atom ``Y`` is the ionization probability.

    Args:
        pulses: Pulse objects, one per yield.  Any pulse class works.
        Y: Yields, shape ``(n,)``: probabilities for an atom, :math:`n_e` per
            atom for a solid.
        medium: A published set name, or the name of a new medium.
        sigma: Absolute uncertainty of each yield, shape ``(n,)``.  Without
            it, ``relative_sigma`` times each yield.
        relative_sigma: Relative uncertainty used when ``sigma`` is not given.
        E_g: Ionization potential or band gap (a.u.).  Needed for a new
            medium that is not an element.
        cell: The simulation cell of a new solid
            (:class:`~gasfir.normalization.Cell`).
        start: Starting values, overriding those from ``medium``.
        fixed: Parameters held at their starting values.  Default: ``E_g``
            and ``a4`` for an atom, ``a4`` for a solid (whose ``E_g`` is
            fitted within :data:`~gasfir.normalization.GAP_WINDOW_EV` of the
            starting gap).  ``a5`` and ``a6`` are always fixed.
        bounds: Search boxes ``{name: (min, max)}`` overriding
            :data:`FIT_BOUNDS`.  Giving a box for ``m_eff`` or
            ``alpha_pol`` fits it too.
        log_a0: Fit :math:`\log_{10} a_0` instead of ``a0``, so the search
            treats every decade of the ``a0`` box alike.  The result still
            reports ``a0``.
        n_buckets: Number of groups the pulses are split into by duration,
            each with its own grid, so that short pulses are not evaluated on
            the grid of the longest.  Default: one per 25 pulses, at most 8.
        dt: Ionization-moment spacing (a.u.).
        dT: Excursion-time spacing (a.u.), or ``"auto"``.
        config: Settings for the three phases.  ``medium_name``, ``cell`` and
            ``max_grid_elements`` are filled in when left at their defaults.
        phases: Comma-separated subset of ``global``, ``local``, ``mcmc``.
            ``""`` runs none of them and evaluates the starting values, which
            validates a published set as it is.
        validation: Held-out data, ``(pulses, Y)`` or ``(pulses, Y, sigma)``,
            predicted with the result: ``result.val_stats`` holds the errors
            (:func:`validation_stats`) and ``result.val_predictions`` the
            predictions.
        report: Write the result, the corner and trace plots, the error map
            and the LaTeX fit summary (:func:`write_fit_report`) to
            ``config.output_dir``, which defaults to the medium name.

    Returns:
        A :class:`RetrievalResult`, with ``result.params`` in physical units
        and ``result.predictions`` the model at the result for every fitted
        pulse.

    Raises:
        ValueError: If ``pulses`` and ``Y`` differ in length, or no ``E_g``
            can be found for a new medium.
    """
    from .atomic_data import get_ionization_potential
    from .kernel import KernelParams
    from .parameter_sets import get_parameters

    pulses = list(pulses)
    Y = np.asarray(Y, dtype=float).ravel()
    if len(pulses) != Y.size:
        raise ValueError(f"{len(pulses)} pulses but {Y.size} yields")
    sig = None if sigma is None else np.broadcast_to(np.asarray(sigma, float), Y.shape)

    # --- starting values, E_g and cell from the medium ---
    try:
        pset = get_parameters(medium)
    except KeyError:
        pset = None
    if pset is not None:
        values = dict(pset.values)
        cell = cell if cell is not None else pset.cell
    else:
        if E_g is None:
            E_g = get_ionization_potential(medium)
        if E_g is None:
            raise ValueError(
                f"{medium!r} is neither a published set nor an element: pass E_g="
            )
        values, _ = cold_start_params({"E_g": float(E_g)}, cell=cell)
    if E_g is not None:
        values["E_g"] = float(E_g)
    values.update(start or {})
    base = KernelParams(
        **{k: v for k, v in values.items() if k in KernelParams._fields}
    )._asdict()
    solid = cell is not None

    # --- which parameters vary, and their boxes ---
    fixed_set = (
        set(fixed) if fixed is not None else ({"a4"} if solid else {"E_g", "a4"})
    )
    boxes = dict(FIT_BOUNDS)
    boxes["E_g"] = gap_bounds(float(base["E_g"]), GAP_WINDOW_EV)
    boxes.update(bounds or {})
    default_free = ("E_g", "a0", "a1", "a2", "a3", "a4")
    free = [
        k
        for k in FIT_NAMES
        if k not in fixed_set and (k in default_free or k in (bounds or {}))
    ]

    params = Parameters()
    for k, v in base.items():
        if k not in free:
            params.add(k, float(v), vary=False)
    for k in free:
        lo, hi = boxes[k]
        v = float(base[k])
        if not lo <= v <= hi:
            warnings.warn(
                f"fit: starting {k} = {v:g} lies outside its box [{lo:g}, {hi:g}] "
                f"and is moved into it; pass bounds= to widen the box",
                RuntimeWarning,
                stacklevel=2,
            )
            v = float(np.clip(v, lo, hi))
        if k == "a0" and log_a0:
            params.add("log10_a0", np.log10(v), min=np.log10(lo), max=np.log10(hi))
        else:
            params.add(k, v, min=lo, max=hi)

    # --- one dataset and one compiled model per duration group ---
    if n_buckets is None:
        n_buckets = max(1, min(8, len(pulses) // 25))
    train = _BucketedModel(pulses, Y, sig, relative_sigma, n_buckets, dt, dT, solid)

    def residual(v):
        d = dict(v)
        if "log10_a0" in d:
            d["a0"] = 10.0 ** d.pop("log10_a0")
        return train.residual(d)

    # --- settings ---
    config = config or RetrievalConfig(verbose=True)
    fill: Dict[str, Any] = {}
    if config.medium_name == "unknown":
        fill["medium_name"] = medium
    if config.cell is None and cell is not None:
        fill["cell"] = cell
    if config.max_grid_elements is None:
        fill["max_grid_elements"] = train.max_grid_elements
    if config.output_dir is None and report:
        fill["output_dir"] = medium
    config = replace(config, **fill)

    initial = {
        ("a0" if k == "log10_a0" else k): (
            10.0**p.value if k == "log10_a0" else p.value
        )
        for k, p in params.items()
        if p.vary
    }
    result = retrieve(residual, params, config, phases=phases)
    if log_a0:
        result = _log_a0_to_a0(result)
    result.initial = initial

    # --- predictions at the result, and out-of-sample validation ---
    values = {k: float(p.value) for k, p in result.params.items()}
    result.predictions = {
        "pulses": pulses,
        "Y": Y,
        "P": train.predict(values),
        "sigma": train.sigma,
    }
    if validation is not None:
        v_pulses, v_Y = list(validation[0]), np.asarray(validation[1], float).ravel()
        if len(v_pulses) != v_Y.size:
            raise ValueError(
                f"validation: {len(v_pulses)} pulses but {v_Y.size} yields"
            )
        v_sig = None if len(validation) < 3 else np.asarray(validation[2], float)
        n_v = max(1, min(32, len(v_pulses) // 25))
        held = _BucketedModel(v_pulses, v_Y, v_sig, relative_sigma, n_v, dt, dT, solid)
        v_P = held.predict(values)
        result.val_predictions = {
            "pulses": v_pulses,
            "Y": v_Y,
            "P": v_P,
            "sigma": held.sigma,
        }
        result.val_stats = validation_stats(
            v_pulses, v_Y, v_P, held.sigma, E_g=values["E_g"], cell=cell
        )
        if config.verbose:
            print(
                format_validation_stats(result.val_stats, _training_stats(result)),
                flush=True,
            )

    if report and config.output_dir:
        write_fit_report(
            result, config.output_dir, config.medium_name, verbose=config.verbose
        )
    return result


class _BucketedModel:
    """Pulses split into duration groups, each with its own grid and jitted model.

    ``residual(values)`` is in group order (what the fit needs);
    ``predict(values)`` is in the order the pulses were given.
    """

    def __init__(self, pulses, Y, sigma, relative_sigma, n_buckets, dt, dT, solid):
        from .datasets import build_dataset
        from .kernel import KernelParams
        from .observables import ionization_probability_batch

        self.order = []
        self.datasets = []
        for idx in _duration_buckets(pulses, n_buckets):
            self.order.append(idx)
            self.datasets.append(
                build_dataset(
                    [pulses[i] for i in idx],
                    target=Y[idx],
                    sigma=(
                        None if sigma is None else np.broadcast_to(sigma, Y.shape)[idx]
                    ),
                    relative_sigma=relative_sigma,
                    dt=dt,
                    dT=dT,
                )
            )
        self.n = len(pulses)
        self.sigma = np.empty(self.n)
        for idx, ds in zip(self.order, self.datasets):
            self.sigma[idx] = np.asarray(ds.sigma)
        self.max_grid_elements = max(ds.grid.n_T * ds.grid.n_t for ds in self.datasets)
        self._models = []
        for ds in self.datasets:

            @jax.jit
            def model(d, _f=ds.fields, _g=ds.grid):
                return ionization_probability_batch(
                    _f, _g, KernelParams(**d), return_electron_density=solid
                )

            self._models.append(model)

    def residual(self, d):
        return jnp.concatenate(
            [
                (m(d) - ds.target) / ds.sigma
                for m, ds in zip(self._models, self.datasets)
            ]
        )

    def predict(self, values) -> np.ndarray:
        from .kernel import KernelParams

        d = {k: v for k, v in values.items() if k in KernelParams._fields}
        out = np.empty(self.n)
        for idx, m in zip(self.order, self._models):
            out[idx] = np.asarray(m(d))
        return out


def pulse_table(pulses) -> "Any":
    """Wavelength (nm), peak intensity (W/cm²), FWHM (cycles), CEP, peak field
    ``E0`` and carrier frequency ``omega`` (a.u.) of each pulse.

    For ``cos^N`` pulses (:class:`~gasfir.pulses.CosNPulse`) these are the
    nominal values :func:`~gasfir.pulses.create_pulse` takes; for other pulse
    classes the intensity is the sampled peak and the FWHM and CEP are NaN.
    """
    import pandas as pd

    from .pulses import CosNPulse
    from .units import AtomicUnits

    rows = []
    for p in pulses:
        try:
            wl = float(p.central_wavelength_nm())
            inten = float(p.peak_intensity_Wcm2())
            w = float(p.get_w0())
        except Exception:  # noqa: BLE001 -- not every pulse class has a carrier
            wl = inten = w = float("nan")
        fwhm = cep = float("nan")
        if isinstance(p, CosNPulse):
            fwhm_au = 4.0 * float(p.tau) * np.arccos(2.0 ** (-1.0 / (2 * p.N))) / np.pi
            fwhm = fwhm_au * float(p.w0) / (2.0 * np.pi)
            cep = float(p.cep)
            # The nominal intensity create_pulse was given, not the sampled peak
            # of a few-cycle field, which depends on the CEP and wavelength.
            a0 = float(np.linalg.norm(np.asarray(p.A0)))
            inten = float(AtomicUnits.field_au_to_intensity_Wcm2(a0 * float(p.w0)))
            w = float(p.w0)
        E0 = float(np.sqrt(AtomicUnits.intensity_Wcm2_to_au(inten)))
        rows.append(dict(wavel=wl, intens=inten, FWHM_OC=fwhm, cep=cep, E0=E0, omega=w))
    return pd.DataFrame(rows)


#: Bohr radius in nm, for electron densities per nm³.
_BOHR_NM = 0.0529177210903


def validation_stats(
    pulses, Y, P, sigma, E_g: float, cell: Optional[Cell] = None
) -> Dict[str, Dict]:
    r""":func:`residual_metrics` of held-out predictions, overall and by group.

    The groups split the pulses by regime, which applies to any medium:

    * Keldysh parameter :math:`\gamma = \omega\sqrt{2E_g}/E_0` below and
      above 1 (tunnelling and multiphoton), with the intensity at which
      :math:`\gamma = 1` for 800 nm in the label;
    * photon order :math:`E_g/\omega` below and above 4;
    * one group per pulse duration (in optical cycles), for ``cos^N``
      pulses of several durations;
    * for a solid (with ``cell``), the excited electron density below
      :math:`10^{-3}`, between :math:`10^{-3}` and 10, and above 10 per nm³.

    Args:
        pulses: The held-out pulses.
        Y: Their data.
        P: The predictions.
        sigma: The uncertainties.
        E_g: Ionization potential or band gap (a.u.).
        cell: The cell of a solid.
    """
    from .units import AtomicUnits

    Y, P = np.asarray(Y, float), np.asarray(P, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), Y.shape)
    r = (P - Y) / sigma
    t = pulse_table(pulses)
    omega, E0 = t.omega.to_numpy(), t.E0.to_numpy()
    gamma = omega * np.sqrt(2.0 * E_g) / E0
    order = E_g / omega
    w800 = float(AtomicUnits.wavelength_nm_to_omega_au(800.0))
    i1 = float(AtomicUnits.field_au_to_intensity_Wcm2(w800 * np.sqrt(2.0 * E_g)))
    i1s = f"{i1:.2g}".replace("e+", "e")  # 1.1e14, not 1.1e+14
    groups: List[Tuple[str, np.ndarray]] = [
        ("All validation", np.ones(len(Y), bool)),
        (f"gamma < 1 (I > {i1s} W/cm^2 at 800 nm)", gamma < 1),
        (f"gamma >= 1 (I <= {i1s} W/cm^2 at 800 nm)", gamma >= 1),
        ("photon order < 4", order < 4),
        ("photon order >= 4", order >= 4),
    ]
    cyc = np.round(t.FWHM_OC.to_numpy(), 2)
    finite = np.unique(cyc[np.isfinite(cyc)])
    if len(finite) > 1:
        groups += [(f"FWHM = {c:g} cycles", cyc == c) for c in finite]
    if cell is not None:
        n_nm3 = Y * cell.n_atoms / cell.volume_au3 / _BOHR_NM**3
        groups += [
            ("n_e >= 10 /nm^3", n_nm3 >= 10),
            ("1e-3 <= n_e < 10 /nm^3", (n_nm3 >= 1e-3) & (n_nm3 < 10)),
            ("n_e < 1e-3 /nm^3", n_nm3 < 1e-3),
        ]
    out = {}
    for name, mask in groups:
        m = residual_metrics(r[mask], sigma[mask], Y[mask])
        if m is not None:
            out[name] = m
    return out


def format_validation_stats(
    stats: Dict[str, Dict], training: Optional[Dict] = None
) -> str:
    """The :func:`validation_stats` table as aligned text, as the fit prints it."""
    rows = ([("Training data (baseline)", training)] if training else []) + list(
        stats.items()
    )
    w = max(len(n) for n, _ in rows) + 2
    lines = [
        "  out-of-sample validation",
        f"    {'data subset':<{w}s}{'N':>6s}{'rel. RMSE':>11s}",
    ]
    for name, m in rows:
        lines.append(f"    {name:<{w}s}{m['N']:>6d}{m['rms_rel_pct']:>10.1f}%")
    return "\n".join(lines)


def _prediction_frame(result: "RetrievalResult"):
    """One row per fitted and held-out pulse: its parameters, Y, P, and set."""
    import pandas as pd

    frames = []
    for name, s in (
        ("fit", result.predictions),
        ("validation", result.val_predictions),
    ):
        if not s:
            continue
        t = pulse_table(s["pulses"])
        t["Y"] = np.asarray(s["Y"], float)
        t["P"] = np.asarray(s["P"], float)
        t["train"] = name == "fit"
        frames.append(t)
    if not frames:
        raise ValueError("the result holds no predictions; fit() stores them")
    return pd.concat(frames, ignore_index=True)


def generate_error_map(result: "RetrievalResult", path, vmax: float = 140.0) -> None:
    """Relative error of the model against the data, one panel per pulse duration.

    The figure of the GASFIR thesis (relative error map of the hydrogen TDSE
    retrieval): for every intensity, a line along the wavelength axis
    coloured by :math:`|P - Y|/Y` in percent, interpolated between the
    pulses; the fitted pulses are marked.  It uses the fitted and held-out
    pulses that :func:`fit` stores on the result, and only CEP 0 when the
    data hold several CEPs.  Needs matplotlib.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    t = _prediction_frame(result)
    t = t[np.isfinite(t.wavel) & np.isfinite(t.intens)]
    if (
        np.isfinite(t.cep).any()
        and len(np.unique(np.round(t.cep[np.isfinite(t.cep)], 6))) > 1
    ):
        t = t[np.isclose(t.cep, 0.0)]
    t = t.assign(
        err=100.0 * np.abs(t.P - t.Y) / np.abs(t.Y),
        cyc=np.round(t.FWHM_OC, 2),
        I=t.intens.round(-9),
    )
    panels = sorted(t.cyc.dropna().unique()) or [np.nan]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(2.2 * len(panels) + 1.0, 2.2),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0.05},
    )
    norm = plt.Normalize(vmin=0, vmax=vmax)
    for ax, c in zip(axes[0], panels):
        sub = t if np.isnan(c) else t[t.cyc == c]
        for inten, row in sub.groupby("I"):
            row = row.drop_duplicates(subset="wavel").sort_values("wavel")
            if len(row) < 2:
                continue
            x = np.linspace(row.wavel.min(), row.wavel.max(), 1000)
            e = np.interp(x, row.wavel, row.err)
            if len(row) >= 4:
                try:  # cubic, as in the thesis figure; linear without scipy
                    from scipy.interpolate import interp1d

                    e = np.abs(interp1d(row.wavel, row.err, kind="cubic")(x))
                except ImportError:
                    pass
            pts = np.array([x / 1e3, np.full_like(x, inten)]).T.reshape(-1, 1, 2)
            segments = list(np.concatenate([pts[:-1], pts[1:]], axis=1))
            lc = LineCollection(segments, cmap="rainbow", norm=norm)
            lc.set_array(e)
            lc.set_linewidth(3)
            lc.set_capstyle("projecting")  # no hairline gaps between segments
            ax.add_collection(lc)
        tr = sub[sub.train]
        ax.scatter(
            tr.wavel / 1e3,
            tr.intens,
            marker="|",
            c="black",
            s=10,
            label="Training data",
            zorder=3,
        )
        ax.autoscale()
        ax.set_xlabel("Wavelength (µm)", fontsize=8)
        if not np.isnan(c):
            ax.set_title(f"FWHM = {c:g} Cyc.", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("Intensity (W/cm²)", fontsize=8)
    axes[0][-1].legend(loc="upper right", fontsize=7, handlelength=0, handletextpad=1)
    sm = plt.cm.ScalarMappable(cmap="rainbow", norm=norm)
    cbar = fig.colorbar(sm, ax=axes[0].tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("Relative error (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_publication_corner(
    result: "RetrievalResult",
    path,
    latex_mapping: Optional[Dict[str, str]] = None,
    truths: Optional[Dict[str, float]] = None,
    constants: Optional[Dict[str, float]] = None,
) -> None:
    """The corner plot of GASFIR 1.x, with the adopted values and correlations.

    The posterior of each fitted parameter on the diagonal and of each pair
    below it, with two tables beside it: the adopted values (``truths``,
    default the reported values, marked on the plot) with the fixed
    ``constants``, and the correlation matrix of the samples.  Needs
    ``corner`` and ``matplotlib``.
    """
    if result.flat_samples is None or not len(result.flat_samples):
        raise ValueError("no samples to plot")
    import corner
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result.var_names)
    samples = np.asarray(result.flat_samples)
    labels = [_latex_label(n, latex_mapping) for n in names]
    adopted = [
        (truths or {}).get(n, result.params[n].value if n in result.params else np.nan)
        for n in names
    ]
    with matplotlib.rc_context({"font.size": 14, "font.family": "serif"}):
        fig = corner.corner(
            samples,
            labels=labels,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            truths=adopted,
            truth_color="firebrick",
            title_kwargs={"fontsize": 14},
            label_kwargs={"fontsize": 16},
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
            plot_datapoints=False,
            fill_contours=True,
            smooth=1.0,
            color="#005b96",
        )
        ax_p = fig.add_axes([0.60, 0.75, 0.35, 0.25])
        ax_p.axis("off")
        cells = [["Parameter", "Adopted value"]]
        cells += [[lab, f"{v:.4g}"] for lab, v in zip(labels, adopted)]
        cells += [
            [_latex_label(k, latex_mapping), f"{v:.4g} (fixed)"]
            for k, v in (constants or {}).items()
        ]
        tbl = ax_p.table(
            cellText=cells, loc="center", cellLoc="center", edges="horizontal"
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(14)
        tbl.scale(1, 1.8)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.get_text().set_weight("bold")
            if c == 1 and r <= len(names):
                cell.get_text().set_color("firebrick")
        if len(names) > 1:
            ax_c = fig.add_axes([0.53, 0.6, 0.42, 0.15])
            ax_c.axis("off")
            ax_c.set_title("Correlation matrix", fontsize=14, fontweight="bold", pad=10)
            corr = np.corrcoef(samples, rowvar=False)
            rows = [[""] + labels] + [
                [labels[i]]
                + ["1" if i == j else f"{corr[i, j]:.2g}" for j in range(len(names))]
                for i in range(len(names))
            ]
            tc = ax_c.table(cellText=rows, loc="center", cellLoc="center", edges="open")
            tc.auto_set_font_size(False)
            tc.set_fontsize(12)
            tc.scale(1, 1.8)
            for (r, c), cell in tc.get_celld().items():
                cell.visible_edges = (
                    "BR"
                    if r == 0 and c == 0
                    else "B" if r == 0 else "R" if c == 0 else ""
                )
                if r == 0 or c == 0 or r == c:
                    cell.get_text().set_weight("bold")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def generate_fit_summary(
    result: "RetrievalResult",
    path,
    medium_name: str,
    latex_mapping: Optional[Dict[str, str]] = None,
    corner_file: Optional[str] = None,
    figures: Sequence[Tuple[str, str]] = (),
) -> None:
    r"""The LaTeX fit summary of GASFIR 1.x, as in the thesis appendix.

    A ``\section`` with the parameter table (initial value, best fit,
    uncertainty), the out-of-sample validation table (training baseline,
    then each group of :func:`validation_stats`), the correlation matrix and
    the corner plot.  ``\input`` it into a document that loads ``booktabs``,
    ``graphicx`` and ``siunitx``.
    """
    lab = lambda k: _latex_label(k, latex_mapping)  # noqa: E731
    name = _latex_escape(medium_name)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", medium_name)
    initial = result.initial or {}
    L = [
        rf"\section{{Fit summary for {name}}}",
        "",
        r"\subsection{Parameters and uncertainties}",
        r"\begin{table}[h!]",
        r"\centering",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"Parameter & Initial value & Best fit & Uncertainty ($\pm$) \\",
        r"\midrule",
    ]
    for k in result.var_names:
        p = result.params[k]
        ini = initial.get(k)
        L.append(
            f"{lab(k)} & {'--' if ini is None else f'{ini:.4g}'} & "
            f"{p.value:.4g} & {'--' if p.stderr is None else f'{p.stderr:.4g}'} \\\\"
        )
    for k in ("E_g", "a0", "a1", "a2", "a3", "a4", "m_eff"):
        if k in result.params and k not in result.var_names:
            if k == "m_eff" and result.cell is None:
                continue
            L.append(f"{lab(k)} & -- & {result.params[k].value:.4g} & (fixed) \\\\")
    L += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Best-fit parameters and standard errors for {name}.}}",
        rf"\label{{tab:params_{tag}}}",
        r"\end{table}",
        "",
    ]

    if result.val_stats:

        def row(label, m):
            return f"{label} & {m['N']} & {m['rms_rel_pct']:.1f}\\% \\\\"

        L += [
            r"\subsection{Out-of-sample validation}",
            r"\begin{table}[h!]",
            r"\centering",
            r"\begin{tabular}{l c c}",
            r"\toprule",
            r"Data subset & $N$ points & Rel.\ RMSE \\",
            r"\midrule",
        ]
        train = _training_stats(result)
        if train:
            L += [row("Training data (baseline)", train), r"\midrule"]
        for g, m in result.val_stats.items():
            L.append(row(_latex_group(g), m))
        L += [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{Out-of-sample error for {name}: the RMS relative error "
            r"of the predictions, by regime.}",
            rf"\label{{tab:val_{tag}}}",
            r"\end{table}",
            "",
        ]

    if result.covar is not None and len(result.var_names) > 1:
        sd = np.sqrt(np.diag(result.covar))
        corr = result.covar / np.outer(sd, sd)
        vn = result.var_names
        L += [
            r"\subsection{Parameter correlation}",
            r"\begin{equation}",
            r"\begin{array}{c|" + "c" * len(vn) + "}",
            " & " + " & ".join(lab(k).strip("$") for k in vn) + r" \\",
            r"\hline",
        ]
        for i, k in enumerate(vn):
            L.append(
                lab(k).strip("$")
                + "".join(
                    r" & \mathbf{1}" if i == j else f" & {corr[i, j]:.4f}"
                    for j in range(len(vn))
                )
                + r" \\"
            )
        L += [
            r"\end{array}",
            r"\end{equation}",
            "",
            r"The dimensionless parameter correlation matrix.  Values approaching "
            r"$\pm 1$ indicate strong linear dependence.",
            "",
        ]

    figs = list(figures)
    if corner_file:
        figs.insert(
            0,
            (
                f"Corner plot of the posterior for {name}, with the adopted "
                "values marked.",
                corner_file,
            ),
        )
    for i, (cap, f) in enumerate(figs):
        L += [
            r"\begin{figure}[h!]",
            r"\centering",
            rf"\includegraphics[width=0.9\textwidth]{{{f}}}",
            rf"\caption{{{cap}}}",
            rf"\label{{fig:{tag}_{i}}}",
            r"\end{figure}",
            "",
        ]
    Path(path).write_text("\n".join(L))


def _latex_group(name: str) -> str:
    """A :func:`validation_stats` group name as LaTeX."""
    fixed = {
        "n_e >= 10 /nm^3": r"$n_e \geq \SI{10}{\per\nano\meter\cubed}$",
        "1e-3 <= n_e < 10 /nm^3": r"$\SI{1e-3}{} \leq n_e < "
        r"\SI{10}{\per\nano\meter\cubed}$",
        "n_e < 1e-3 /nm^3": r"$n_e < \SI{1e-3}{\per\nano\meter\cubed}$",
        "photon order < 4": r"$E_g/\omega < 4$",
        "photon order >= 4": r"$E_g/\omega \geq 4$",
    }
    if name in fixed:
        return fixed[name]
    m = re.match(r"gamma (<|>=) 1 \(I (>|<=) ([0-9.e+-]+) W/cm\^2 at 800 nm\)", name)
    if m:
        op = {"<": "<", ">=": r"\geq", ">": ">", "<=": r"\leq"}
        return (
            rf"$\gamma {op[m.group(1)]} 1$ ($I {op[m.group(2)]} "
            rf"\SI{{{m.group(3)}}}{{\watt\per\centi\meter\squared}}$ at "
            r"\SI{800}{\nano\meter})"
        )
    return _latex_escape(name)


def _training_stats(result: "RetrievalResult") -> Optional[Dict]:
    """:func:`residual_metrics` of the fit on its own pulses, if predicted."""
    s = result.predictions
    if not s or s.get("sigma") is None:
        return None
    Y, P = np.asarray(s["Y"], float), np.asarray(s["P"], float)
    m = residual_metrics((P - Y) / s["sigma"], s["sigma"], Y)
    if m is not None and result.nvarys:
        m = dict(m, redchi=m["chisqr"] / max(1, m["N"] - result.nvarys))
    return m


def write_fit_report(
    result: "RetrievalResult",
    output_dir,
    medium_name: str,
    latex_mapping: Optional[Dict[str, str]] = None,
    verbose: bool = False,
) -> Dict[str, Path]:
    """Write the result, its figures and the LaTeX fit summary to ``output_dir``.

    What GASFIR 1.x wrote at the end of every fit:

    * ``<medium>_result.json``: the result (:func:`save_result`);
    * ``<medium>_publication_corner.pdf`` and ``<medium>_trace.pdf``: the
      posterior with the adopted values and correlations
      (:func:`generate_publication_corner`) and the walkers, when the fit
      sampled;
    * ``<medium>_error_map.pdf``: the relative error of every fitted and
      held-out pulse (:func:`generate_error_map`);
    * ``<medium>_fit_summary.tex``: the parameters, the validation table, the
      correlation matrix and the figures (:func:`generate_fit_summary`).

    A figure that cannot be drawn (for example without matplotlib or
    corner) is skipped with a warning; the rest is still written.

    Returns:
        ``{kind: path}`` of the files written.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    def attempt(kind, filename, draw):
        path = out / filename
        try:
            draw(path)
        except Exception as e:  # noqa: BLE001 -- a missing plot must not lose the fit
            warnings.warn(
                f"{filename} not written: {type(e).__name__}: {e}",
                RuntimeWarning,
                stacklevel=3,
            )
            return
        written[kind] = path

    attempt("json", f"{medium_name}_result.json", lambda p: save_result(result, p))
    if result.flat_samples is not None and len(result.flat_samples):
        fixed = {
            k: p.value
            for k, p in result.params.items()
            if not p.vary and k in ("E_g", "a0", "a1", "a2", "a3", "a4")
        }
        attempt(
            "corner",
            f"{medium_name}_publication_corner.pdf",
            lambda p: generate_publication_corner(
                result, p, latex_mapping=latex_mapping, constants=fixed
            ),
        )
    if result.chain is not None:
        attempt(
            "trace",
            f"{medium_name}_trace.pdf",
            lambda p: generate_trace_plot(
                result.chain, result.var_names, p, latex_mapping=latex_mapping
            ),
        )
    if result.predictions:
        attempt(
            "error_map",
            f"{medium_name}_error_map.pdf",
            lambda p: generate_error_map(result, p),
        )
    figures = []
    if "error_map" in written:
        figures.append(
            (
                "Relative error of the fitted model for every pulse; the "
                "fitted pulses are marked.",
                written["error_map"].name,
            )
        )
    if "trace" in written:
        figures.append(("Walkers against step.", written["trace"].name))
    attempt(
        "summary",
        f"{medium_name}_fit_summary.tex",
        lambda p: generate_fit_summary(
            result,
            p,
            medium_name,
            latex_mapping=latex_mapping,
            corner_file=written["corner"].name if "corner" in written else None,
            figures=figures,
        ),
    )
    if verbose:
        for path in written.values():
            print(f"  wrote {path}", flush=True)
    return written


# ---------------------------------------------------------------------------
# Building parameters from a stored set
# ---------------------------------------------------------------------------


def apply_bound_taper(
    params: Parameters, fraction: float, only: Optional[Sequence[str]] = None
) -> Parameters:
    """Give every free parameter a taper of ``fraction`` x its box width.

    Args:
        params: Parameters to copy and modify.
        fraction: Taper width as a fraction of ``max - min``.  ``0`` restores
            hard bounds; ``inf`` drops the bounds entirely.
        only: Restrict to these names; others keep whatever they had.  Use it to
            keep a physical limit hard while softening the guesses -- ``a1 > 0``
            is 0/0 at ``T = 0`` and must stay hard however loose the rest is.

    Returns:
        A copy with ``taper`` set.

    Raises:
        ValueError: If ``only`` names a parameter that ``params`` does not have.
    """
    if only is not None:
        unknown = [k for k in only if k not in params]
        if unknown:
            raise ValueError(
                f"apply_bound_taper: unknown parameter name(s) {unknown}; "
                f"known: {list(params)}"
            )
    out = Parameters({k: replace(v) for k, v in params.items()})
    for k in out.free_names:
        if only is not None and k not in only:
            continue
        pk = out[k]
        if not np.isfinite(fraction):
            pk.taper = np.inf
        else:
            width = pk.max - pk.min
            pk.taper = float(fraction * width) if np.isfinite(width) else 0.0
    return out


def setup_parameters(
    params_dict: Dict[str, float],
    relative_bound: float = 5.0,
    fixed_params: Optional[Sequence[str]] = None,
    is_crystal: bool = False,
    param_bounds: Optional[Dict[str, tuple]] = None,
    cell: Optional[Cell] = None,
    a0_units: str = "per_atom",
    gap_window_ev: Optional[float] = GAP_WINDOW_EV,
    verbose: bool = False,
) -> Parameters:
    """Bounded :class:`Parameters` from a stored parameter dict.

    Port of v1 ``setup_parameters``, including its special cases, because
    this is the normal entry point: you start from a published set and let the
    fit move it.  Bounds are ``value +- relative_bound * |value|`` unless
    overridden.

    ``a0`` is per atom, and the data the resulting fit is given must be too:
    for a solid, ``Y`` is ``n_e`` per atom, not per cell.

    For a crystal, two of those bounds are set from physics instead:

    * ``a0`` to :data:`~gasfir.normalization.A0_PER_ATOM_BOUNDS`, the same
      per-atom box as every other medium.  ``cell`` is **required** when
      ``is_crystal``, as the metadata that records how ``Y`` was converted
      per atom -- see :class:`~gasfir.normalization.Cell`.
    * ``E_g`` to the direct gap at Gamma plus or minus ``gap_window_ev``,
      floored positive, rather than a multiplicative range.

    Args:
        params_dict: Stored values, e.g. from the v1 parameter store.
        relative_bound: Half-width as a multiple of ``|value|``.
        fixed_params: Names held fixed.  Defaults to ``("E_g", "m_eff")`` for
            atomic media -- ``E_g`` is a measured ionization potential, not a
            fitted convenience -- and to nothing for crystals.
        is_crystal: Fit ``m_eff``; use the per-atom ``a0`` box and the gap
            window; require ``cell``.
        param_bounds: Explicit ``{name: (min, max)}`` overrides.  These win
            over the physics bounds above, so an unusual material is never
            locked out.
        cell: The simulation cell of the data.  Required for crystals.
        a0_units: Unit of ``params_dict['a0']``.  The canonical store is
            ``"per_atom"``; pass ``"per_cell"`` to hand in a v1 value,
            which is converted per atom on the way in.
        gap_window_ev: Half-width of the ``E_g`` window in eV; ``None`` keeps
            the relative bound.
        verbose: Print the cell and the per-atom conversion it defines.

    Raises:
        CellRequiredError: ``is_crystal`` without a ``cell``.
        ValueError: A v1 ``a0_per_au3`` / ``lattice_constant_au`` entry.
            Convert it once to a per-atom ``a0``, as the parameter store does.
    """
    v1_keys = {"a0_per_au3", "lattice_constant_au"} & set(params_dict)
    if v1_keys:
        raise ValueError(
            f"{sorted(v1_keys)}: v1 per-volume input is not accepted.  a0 is "
            f"per atom -- convert once with convert_units(a0_per_au3, cell, "
            f"'per_bohr3', 'per_atom'), using the lattice constant v1 used."
        )
    param_bounds = dict(param_bounds or {})
    cell = _resolve_cell(is_crystal, cell)
    if cell is not None:
        cell.warn_if_unexpected()
        if verbose:
            print(cell.describe(), flush=True)
        if a0_units != "per_atom" and "a0" in params_dict:
            params_dict = dict(params_dict)
            params_dict["a0"] = convert_units(
                params_dict["a0"], cell, a0_units, "per_atom"
            )
        # a0 IS the per-atom quantity from here on, so the box is the
        # per-atom box itself -- no scaling, which is the point.
        if "a0" not in param_bounds:
            param_bounds["a0"] = A0_PER_ATOM_BOUNDS
    if (
        is_crystal
        and gap_window_ev is not None
        and "E_g" not in param_bounds
        and float(params_dict.get("E_g", 0.0)) > 0
    ):
        param_bounds["E_g"] = gap_bounds(float(params_dict["E_g"]), gap_window_ev)
    if fixed_params is None:
        fixed_params = () if is_crystal else ("E_g", "m_eff")
    fixed_names = set(fixed_params)
    positive = {"E_g", "a0", "a1"}

    out = Parameters()
    for name, val in params_dict.items():
        if name in fixed_names:
            out.add(name, val, vary=False)
            continue

        if name in param_bounds:
            lo, hi = param_bounds[name]
            out.add(name, val, vary=True, min=lo, max=hi)
            continue

        off = relative_bound * abs(val)
        if off == 0.0:
            # A stored zero carries no scale, so a relative bound is undefined.
            val, off = 1e-6, 4.0

        if name == "a4":
            if float(params_dict[name]) == 0.0:
                # v1 holds a4 at a stored zero rather than searching it.
                out.add(name, params_dict[name], vary=False)
            else:
                lo = max(-1.0 if is_crystal else -5.0, val - off)
                out.add(name, val, vary=True, min=lo, max=min(5.0, val + off))
        elif name in positive:
            out.add(name, val, vary=True, min=max(1e-8, val - off), max=val + off)
        else:
            out.add(name, val, vary=True, min=val - off, max=val + off)
    return out


def _resolve_cell(is_crystal: bool, cell: Optional[Cell]) -> Optional[Cell]:
    """The data's simulation cell, or ``None`` for an atomic target."""
    if cell is not None or not is_crystal:
        return cell
    raise CellRequiredError(
        "A crystal retrieval needs the simulation cell its data came from, "
        "stored with the result so the per-atom a0 can be re-expressed per cell "
        "or per volume.  Pass cell=Cell.orthorhombic((a, b, c), n_atoms) -- or "
        "Cell.cubic(a, n_atoms) -- using the cell THE SIMULATION RAN AT, the "
        "same one Y was converted per atom with."
    )


def cold_start_params(
    medium_params: Dict[str, float],
    cell: Optional[Cell] = None,
    gap_window_ev: Optional[float] = GAP_WINDOW_EV,
) -> tuple[Dict[str, float], Dict[str, tuple]]:
    """``(initial, absolute_bounds)`` for a run with no trustworthy prior.

    Physical boxes rather than bounds relative to a stored guess -- the point of
    a cold start is not to trust that guess.

    What *is* trusted, because it is not a fitted quantity:

    * ``cell``, if given: the data is a solid's ``n_e`` converted per atom,
      so ``a0`` gets the per-atom box
      :data:`~gasfir.normalization.A0_PER_ATOM_BOUNDS` rather than a
      blanket ``(1e-3, 1e3)``.
    * ``E_g``, if the medium supplies one: the direct gap at Gamma is known
      from the band structure the data came from, so it gets a
      ``gap_window_ev`` window instead of being searched over decades.

    Args:
        medium_params: Stored values; only ``E_g`` is read.
        cell: The simulation cell of a solid's data.  Without it ``a0`` keeps
            the wide default.
        gap_window_ev: Half-width of the ``E_g`` window in eV; ``None`` leaves
            ``E_g`` unbounded here.
    """
    initial = {
        "E_g": medium_params.get("E_g", 0.5),
        "a0": 10.0 if cell is None else 3.0,  # per atom; the published median
        "a1": 4.0,
        "a2": 2.0,
        "a3": 0.0,
        "a4": 0.0,
    }
    initial.update({k: v for k, v in medium_params.items() if k == "E_g"})
    bounds = {
        # Wide, because without a cell the units of Y are unknown and any
        # narrower box would be a guess about someone else's normalization.
        "a0": (1e-3, 1e3) if cell is None else A0_PER_ATOM_BOUNDS,
        # Wide boxes for a search from scratch.  a1 up to 50, so that a large
        # a1 such as the stored Si TBmBJ value (25.7) sits well inside the
        # box.  a2 to +-50.  The cost: the damping is
        # -a1 * (a2 xi1 + a3 xi2 ...), so a very negative a2 or a3 with a
        # large a1 turns decay into growth and exp() overflows.  Those
        # evaluations come back non-finite and the derivative-free search
        # rejects them; expect more of them in this box.
        # a1 from 0.01.  Small a1 needs a proportionally fine dT (roughly
        # dT <~ a1/4; benchmarks/RESULTS_argon_step1.md, "a1 has a resolution
        # floor"), and too coarse a dT can lower chi2 spuriously through
        # discretisation error, so check a small-a1 optimum at half dT.
        "a1": (0.01, 50.0),
        "a2": (-50.0, 50.0),
        # a3 >= 0: a negative a3 turns the damping into growth on long
        # excursions, and the kernel then diverges at long wavelengths and
        # strong fields.  The stored SiO2 TBmBJ set (a3 = -30) lies in that
        # region and is therefore outside this default box.
        "a3": (0.0, 50.0),
        "a4": (-5.0, 5.0),
    }
    e_g = float(initial["E_g"])
    if gap_window_ev is not None and e_g > 0:
        bounds["E_g"] = gap_bounds(e_g, gap_window_ev)
    return initial, bounds


# ---------------------------------------------------------------------------
# Comparison against a stored set
# ---------------------------------------------------------------------------


def compare_to_stored(
    result: "RetrievalResult",
    stored: Dict[str, float],
    sigma: float = 2.0,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Is each stored value consistent with the fit, within ``sigma`` sigma?

    Port of v1 ``compare_to_stored``.  Answers the question the stored
    constants exist to settle: does a new fit actually disagree with the
    published number, or is it the same value with a wider error bar?
    """
    rows: Dict[str, dict] = {}
    for k in result.var_names:
        p = result.params[k]
        s = stored.get(k)
        e = p.stderr
        if s is None or e is None or not np.isfinite(e) or e == 0:
            n_sig = float("nan")
        else:
            n_sig = abs(p.value - s) / e
        rows[k] = {
            "fit": p.value,
            "stderr": e,
            "stored": s,
            "n_sigma": n_sig,
            "consistent": bool(np.isfinite(n_sig) and n_sig <= sigma),
        }
    if verbose:
        print(
            f"  {'param':6s} {'fit':>12s} {'stderr':>10s} {'stored':>12s} "
            f"{'n_sigma':>8s}  verdict"
        )
        for k, r in rows.items():
            st = "n/a" if r["stored"] is None else f"{r['stored']:12.5g}"
            er = "n/a" if r["stderr"] is None else f"{r['stderr']:10.4g}"
            ns = "n/a" if not np.isfinite(r["n_sigma"]) else f"{r['n_sigma']:8.2f}"
            verdict = (
                "consistent"
                if r["consistent"]
                else "DIFFERS" if np.isfinite(r["n_sigma"]) else "-"
            )
            print(f"  {k:6s} {r['fit']:12.5g} {er} {st} {ns}  {verdict}")
    return rows


# ---------------------------------------------------------------------------
# Chain diagnostics and persistence
# ---------------------------------------------------------------------------


def autocorr_time(chain: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time per parameter, Sokal-windowed.

    Standard estimator (the one ``emcee`` uses), reimplemented so the chain
    diagnostics do not need ``emcee`` installed: FFT autocorrelation averaged
    over walkers, then ``tau = 1 + 2*sum(rho)`` truncated at the first window
    ``M`` satisfying ``M >= c*tau``.

    Args:
        chain: ``(n_steps, n_walkers, n_dim)``.
        c: Sokal window constant.

    Returns:
        ``(n_dim,)`` estimates.  Trust them only if ``n_steps > ~50*tau``.
    """
    chain = np.asarray(chain)
    n_steps, _n_walk, n_dim = chain.shape
    taus = np.empty(n_dim)
    for j in range(n_dim):
        x = chain[:, :, j] - chain[:, :, j].mean()
        n = 1 << (2 * n_steps - 1).bit_length()
        f = np.fft.fft(x, n=n, axis=0)
        acf = np.fft.ifft(f * np.conjugate(f), axis=0).real[:n_steps]
        acf = acf.mean(axis=1)
        if acf[0] == 0:
            taus[j] = np.nan
            continue
        acf /= acf[0]
        sums = 2.0 * np.cumsum(acf) - 1.0
        window = np.arange(len(sums))
        ok = np.nonzero(window >= c * sums)[0]
        taus[j] = sums[ok[0]] if ok.size else sums[-1]
    return taus


class ChainWriter:
    """Incremental chain store, HDF5 when available and ``.npz`` otherwise.

    Steps are written as they are drawn, so a crash keeps everything up to the
    last flush.  HDF5 appends to a resizable, gzip-compressed dataset and
    flushes every ``flush_every`` steps; the npz fallback keeps the whole
    chain in memory and rewrites a complete ``.npz`` file every
    ``flush_every`` steps.  With ``resume=True`` an existing HDF5 chain of
    matching shape is appended to; the npz backend always starts fresh.

    Use as a context manager::

        with ChainWriter(path, n_walkers, n_dim) as w:
            for ... : w.append(x, lp)
    """

    def __init__(
        self,
        path,
        n_walkers: int,
        n_dim: int,
        flush_every: int = 50,
        resume: bool = False,
    ):
        from pathlib import Path

        self.path = Path(path)
        self.n_walkers, self.n_dim = int(n_walkers), int(n_dim)
        self.flush_every = int(flush_every)
        self._buf_x: List[np.ndarray] = []
        self._buf_l: List[np.ndarray] = []
        #: Buffered steps already written by the npz fallback.
        self._npz_written = 0
        self._n = 0
        #: Steps already on disk when this writer opened.  Zero unless resuming.
        self.resumed_from = 0
        self._h5 = None
        try:
            import h5py

            h5_path = self.path.with_suffix(".h5")
            # The datasets are resizable, so resuming opens the file with "a"
            # ("w" would truncate it).  The stored walker count and dimension
            # must match; otherwise the file is overwritten with a new chain.
            if resume and h5_path.exists():
                f = h5py.File(h5_path, "a")
                ok = (
                    "chain" in f
                    and "lnprob" in f
                    and f["chain"].shape[1:] == (n_walkers, n_dim)
                )
                if ok:
                    self._h5 = f
                    self._dx, self._dl = f["chain"], f["lnprob"]
                    self.resumed_from = int(self._dx.shape[0])
                    return
                f.close()
            self._h5 = h5py.File(h5_path, "w")
            self._dx = self._h5.create_dataset(
                "chain",
                shape=(0, n_walkers, n_dim),
                maxshape=(None, n_walkers, n_dim),
                dtype="f8",
                chunks=(min(64, max(1, flush_every)), n_walkers, n_dim),
                compression="gzip",
            )
            self._dl = self._h5.create_dataset(
                "lnprob",
                shape=(0, n_walkers),
                maxshape=(None, n_walkers),
                dtype="f8",
                chunks=(min(64, max(1, flush_every)), n_walkers),
                compression="gzip",
            )
        except Exception:
            self._h5 = None  # fall back to npz checkpoints

    @property
    def backend(self) -> str:
        return "hdf5" if self._h5 is not None else "npz"

    def append(self, x: np.ndarray, lnprob: np.ndarray) -> None:
        self._buf_x.append(np.asarray(x, dtype=float))
        self._buf_l.append(np.asarray(lnprob, dtype=float))
        self._n += 1
        if len(self._buf_x) - self._npz_written >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self._h5 is not None:
            k = len(self._buf_x)
            if k:
                self._dx.resize(self._dx.shape[0] + k, axis=0)
                self._dl.resize(self._dl.shape[0] + k, axis=0)
                self._dx[-k:] = np.stack(self._buf_x)
                self._dl[-k:] = np.stack(self._buf_l)
                self._buf_x.clear()
                self._buf_l.clear()
            self._h5.flush()
            return
        # npz fallback keeps everything buffered and rewrites the checkpoint,
        # so the file on disk is always a complete, loadable chain.  An empty
        # buffer writes nothing (np.stack([]) would raise).
        if not self._buf_x:
            return
        np.savez_compressed(
            str(self.path.with_suffix(".npz")),
            chain=np.stack(self._buf_x),
            lnprob=np.stack(self._buf_l),
        )
        self._npz_written = len(self._buf_x)

    def close(self) -> None:
        self.flush()
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def save_chain(path, chain: np.ndarray, lnprob: np.ndarray) -> None:
    """Write a complete chain in one call (HDF5 if available, else npz)."""
    chain = np.asarray(chain)
    with ChainWriter(
        path, chain.shape[1], chain.shape[2], flush_every=max(1, len(chain))
    ) as w:
        for i in range(len(chain)):
            w.append(chain[i], np.asarray(lnprob)[i])


def load_chain(path):
    """Read a chain written by :class:`ChainWriter`, either backend."""
    from pathlib import Path

    path = Path(path)
    h5 = path.with_suffix(".h5")
    if h5.exists():
        import h5py

        with h5py.File(h5, "r") as f:
            return f["chain"][:], f["lnprob"][:]
    d = np.load(str(path.with_suffix(".npz")))
    return d["chain"], d["lnprob"]


def save_result(result: "RetrievalResult", path) -> None:
    """Serialise to JSON.  Samples go to a sibling ``.npz`` if present."""
    import json
    from pathlib import Path

    path = Path(path)
    payload = {
        "params": {
            k: {
                "value": p.value,
                "stderr": p.stderr,
                "vary": p.vary,
                "min": None if not np.isfinite(p.min) else p.min,
                "max": None if not np.isfinite(p.max) else p.max,
                "taper": p.taper,
            }
            for k, p in result.params.items()
        },
        "var_names": list(result.var_names),
        "chisqr": result.chisqr,
        "redchi": result.redchi,
        "ndata": result.ndata,
        "nvarys": result.nvarys,
        "covar": None if result.covar is None else np.asarray(result.covar).tolist(),
        "acceptance_fraction": result.acceptance_fraction,
        "val_stats": result.val_stats,
        "method": result.method,
        "timings": result.timings,
        "cell": None if result.cell is None else result.cell.to_dict(),
        "snap": result.snap,
        "snap_joint": result.snap_joint,
        "chisqr_snapped": result.chisqr_snapped,
    }
    if result.flat_samples is not None:
        samples = path.with_suffix(".samples.npz")
        np.savez_compressed(
            str(samples),
            flat_samples=result.flat_samples,
            lnprob=(np.asarray([]) if result.lnprob is None else result.lnprob),
        )
        payload["samples_path"] = samples.name
    path.write_text(json.dumps(payload, indent=2))


def load_result(path) -> "RetrievalResult":
    """Inverse of :func:`save_result`."""
    import json
    from pathlib import Path

    path = Path(path)
    d = json.loads(path.read_text())
    params = Parameters()
    for k, p in d["params"].items():
        params.add(
            k,
            p["value"],
            vary=p["vary"],
            min=-np.inf if p["min"] is None else p["min"],
            max=np.inf if p["max"] is None else p["max"],
            taper=float(p.get("taper", 0.0)),
        )
        params[k].stderr = p["stderr"]
    flat = lnp = None
    if d.get("samples_path"):
        s = np.load(str(path.parent / d["samples_path"]))
        flat = s["flat_samples"]
        lnp = s["lnprob"] if s["lnprob"].size else None
    return RetrievalResult(
        params=params,
        var_names=d["var_names"],
        chisqr=d["chisqr"],
        redchi=d["redchi"],
        ndata=d["ndata"],
        nvarys=d["nvarys"],
        covar=None if d["covar"] is None else np.array(d["covar"]),
        flat_samples=flat,
        lnprob=lnp,
        acceptance_fraction=d.get("acceptance_fraction"),
        val_stats=d.get("val_stats", {}),
        method=d.get("method", ""),
        timings=d.get("timings", {}),
        snap=d.get("snap", {}),
        snap_joint=d.get("snap_joint"),
        chisqr_snapped=d.get("chisqr_snapped"),
        cell=(None if d.get("cell") is None else Cell.from_dict(d["cell"])),
    )


# ---------------------------------------------------------------------------
# Post-processing an existing chain
# ---------------------------------------------------------------------------


def post_process_mcmc(
    result: "RetrievalResult",
    residual_fn: Optional[Callable] = None,
    drop: Optional[Sequence[str]] = None,
    snap: bool = True,
    snap_reference: Optional[Dict[str, float]] = None,
    snap_dchi2_budget: float = 0.25,
    burn_fraction: Optional[float] = None,
    thin: Optional[int] = None,
    verbose: bool = True,
) -> "RetrievalResult":
    """Re-analyse a stored chain without resampling.

    Port of v1 ``post_process_mcmc``.  Burn-in, thinning, fixing parameters
    and snapping to tidy values can be changed from the saved chain without
    sampling again.  Values are set to the posterior median (clipped as by
    :meth:`Parameter.clipped`) and ``stderr`` to the posterior standard
    deviation.  Snapping starts from the highest-posterior sample rather than
    from the medians, as v1 does since 1.1.0.

    Args:
        result: A result carrying ``flat_samples``, or ``chain`` when
            ``burn_fraction`` is given.
        residual_fn: Needed to recompute chi2 after any change of values;
            without it ``chisqr`` is copied from ``result``.
        drop: Parameters to stop treating as free.  They keep their current
            value (the median, or the snapped value if ``snap``) and lose
            their error bar.
        snap: Round the values jointly with :func:`snap_jointly` in gaussian
            mode, using the sample covariance and never calling the model:
            each parameter is rounded inside its conditional uncertainty given
            those already rounded, and the rounding is kept only if its total
            cost stays within ``2 * snap_dchi2_budget`` (after up to three
            halvings of the interval); otherwise the medians are kept.
            Rounding starts from the sample with the highest log-probability
            (``result.lnprob``, or ``result.chain_lnprob`` when the burn-in is
            re-sliced); without log-probabilities it starts from the medians.
        snap_reference: Published values snapping should prefer.
        snap_dchi2_budget: Total chi2 the rounding may spend; see
            :attr:`RetrievalConfig.snap_dchi2_budget`.
        burn_fraction: Re-apply burn-in.  Requires the *unflattened* chain, so
            it is only honoured when ``result.chain`` exists; with flat samples
            alone the original burn-in cannot be undone.
        thin: Re-thin the flat samples by this stride.
        verbose: Print the before/after table.

    Returns:
        A new :class:`RetrievalResult`; the input is left untouched.
    """
    if result.flat_samples is None and result.chain is None:
        raise ValueError("post_process_mcmc needs flat_samples or chain")
    lnp = None if result.lnprob is None else np.asarray(result.lnprob)

    if burn_fraction is not None and result.chain is not None:
        chain_arr = np.asarray(result.chain)
        n_steps = chain_arr.shape[0]
        burn = min(
            max(0, int(round(float(burn_fraction) * n_steps))), max(0, n_steps - 1)
        )
        kept = chain_arr[burn:]
        flat = kept.reshape(-1, chain_arr.shape[-1])
        lnp = (
            None
            if result.chain_lnprob is None
            else np.asarray(result.chain_lnprob)[burn:].reshape(-1)
        )
    else:
        assert result.flat_samples is not None
        flat = np.asarray(result.flat_samples)
        if burn_fraction is not None and verbose:
            print(
                "  [post] burn_fraction ignored: flat samples have already had "
                "burn-in removed; re-run from the full chain to change it"
            )
    if thin is not None and thin > 1:
        flat = flat[::thin]
        lnp = None if lnp is None else lnp[::thin]

    params = Parameters({k: replace(v) for k, v in result.params.items()})
    names = list(result.var_names)
    med = np.median(flat, axis=0)
    sd = np.std(flat, axis=0)
    for k, m, e in zip(names, med, sd):
        params[k].value = params[k].clipped(float(m))
        params[k].stderr = float(e)

    rep = clean_report(params, snap_reference)
    snap_joint = None
    if snap:
        # Joint, in gaussian mode: the chain gives a covariance, and this
        # function does not call the model.  Rounding each parameter inside
        # its own marginal interval would walk off a correlated ridge.
        #
        # Round from the highest-posterior sample, not from the medians: on a
        # correlated ridge the medians can lie well off the best fit.  Without
        # log-probabilities there is no best sample, and the medians are used.
        best = _best_sample(flat, lnp)
        start = params
        if best is not None:
            start = Parameters({k: replace(v) for k, v in params.items()})
            for k, v in zip(names, best[0]):
                start[k].value = start[k].clipped(float(v))
        snapped, snap_joint = snap_jointly(
            start,
            np.cov(flat, rowvar=False),
            reference=snap_reference,
            dchi2_budget=snap_dchi2_budget,
        )
        snap_joint["start"] = (
            "best MCMC sample" if best is not None else "posterior median"
        )
        if snap_joint["accepted"]:
            params = snapped  # otherwise keep the medians
        if verbose:
            print(format_snap_report(snap_joint), flush=True)

    for k in drop or ():
        if k in params:
            params[k].vary = False
            params[k].stderr = None

    chisqr = result.chisqr
    ndata = result.ndata
    if residual_fn is not None:
        r = np.asarray(residual_fn(params.values_dict))
        chisqr = float(r @ r)
        ndata = int(r.size)

    var_names = params.free_names
    nvarys = len(var_names)
    keep = [i for i, k in enumerate(names) if k in var_names]
    out = RetrievalResult(
        params=params,
        var_names=var_names,
        chisqr=chisqr,
        redchi=chisqr / max(ndata - nvarys, 1),
        ndata=ndata,
        nvarys=nvarys,
        covar=(np.cov(flat[:, keep], rowvar=False) if len(keep) > 1 else None),
        flat_samples=flat[:, keep] if keep else None,
        lnprob=lnp,
        acceptance_fraction=result.acceptance_fraction,
        val_stats=dict(result.val_stats),
        method=(result.method + ",post") if result.method else "post",
        timings=dict(result.timings),
        snap=rep,
        snap_joint=snap_joint,
    )
    if verbose:
        print(
            f"  {'param':6s} {'posterior':>12s} {'stderr':>10s} "
            f"{'snapped':>12s}  status"
        )
        for k in names:
            r_ = rep[k]
            tidy = _tidy_value(out, k, r_["value"])
            status = (
                "fixed"
                if k not in var_names
                else ("snapped" if snap and tidy != r_["value"] else "kept")
            )
            print(
                f"  {k:6s} {r_['value']:12.5g} "
                f"{(r_['stderr'] or float('nan')):10.4g} "
                f"{tidy:12.5g}  {status}"
            )
        print(
            f"  chi2 {result.chisqr:.6e} -> {chisqr:.6e}   "
            f"red-chi2 {out.redchi:.4f}"
        )
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


#: LaTeX specials that corrupt a document rather than raising an error.  ``%``
#: comments out the rest of the line, so an unescaped caption containing it
#: swallows the ``\label`` that follows; METRIC_SPECS labels such as
#: "RMS relative error (%)" contain it.
_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


#: One pass, so replacements cannot re-escape each other.  Replacing
#: sequentially is wrong: the backslash rule emits ``\textbackslash{}``, whose
#: braces the later ``{``/``}`` rules then escape, turning a lone backslash into
#: ``\textbackslash\{\}`` -- which renders as "\{}" rather than "\".
_LATEX_RE = re.compile("|".join(re.escape(k) for k in _LATEX_SPECIALS))


def _latex_escape(text) -> str:
    """Escape text destined for LaTeX prose, captions or table cells."""
    return _LATEX_RE.sub(lambda m: _LATEX_SPECIALS[m.group()], str(text))


def _tidy_value(result: "RetrievalResult", name: str, fallback: float) -> float:
    """The tidy value safe to publish for ``name``.

    Prefers the joint-snapping result when there is one: ``snap[k]["clean"]``
    is computed from the *marginal* interval, and on correlated parameters a
    table of those is a table of values that do not fit together.  Falls back
    to the marginal one when no joint snap ran, which is the only thing
    available then, and to the fitted value when neither exists.
    """
    joint = result.snap_joint
    if joint and joint.get("accepted"):
        for r in joint.get("rows") or ():
            if r.get("name") == name:
                return float(r["value"])
    return float(result.snap.get(name, {}).get("clean", fallback))


def _latex_num(v, fmt: str = ".5g") -> str:
    """Format a number for maths mode, turning 1.0136e+05 into 1.0136x10^{5}."""
    txt = format(float(v), fmt)
    if "e" not in txt and "E" not in txt:
        return txt
    mant, _, exp = txt.lower().partition("e")
    return rf"{mant}\times 10^{{{int(exp)}}}"


def _latex_label(name: str, mapping: Optional[Dict[str, str]] = None) -> str:
    """LaTeX label for a parameter, escaping the underscore if unmapped."""
    if mapping and name in mapping:
        return mapping[name]
    if "_" in name:
        head, tail = name.split("_", 1)
        return rf"${head}_{{\mathrm{{{tail}}}}}$"
    if len(name) > 1 and name[0].isalpha() and name[1:].isdigit():
        return rf"${name[0]}_{{{name[1:]}}}$"
    return rf"${name}$"


def generate_latex_summary(
    result: "RetrievalResult",
    path,
    medium_name: str = "",
    latex_mapping: Optional[Dict[str, str]] = None,
    stored: Optional[Dict[str, float]] = None,
) -> None:
    """Write a self-contained LaTeX section summarising the fit.

    Pure text, so it needs no optional dependency.
    """
    from pathlib import Path

    lines = [
        rf"\section{{Retrieved parameters{': ' + medium_name if medium_name else ''}}}",
        "",
        rf"Fit to {result.ndata} points with {result.nvarys} free parameters, "
        rf"$\chi^2 = {result.chisqr:.4g}$, "
        rf"$\chi^2_\nu = {result.redchi:.4g}$.",
        "",
        r"\begin{tabular}{lrrr" + ("r" if stored else "") + "}",
        r"\hline",
        (
            r"Parameter & Value & $\sigma$ & Tidy"
            + (r" & Stored" if stored else "")
            + r" \\"
        ),
        r"\hline",
    ]
    for k in result.var_names:
        p = result.params[k]
        e = "--" if p.stderr is None else f"{p.stderr:.3g}"
        clean = _tidy_value(result, k, p.value)
        row = (
            f"{_latex_label(k, latex_mapping)} & {p.value:.5g} & {e} " f"& {clean:.5g}"
        )
        if stored:
            sv = stored.get(k)
            row += f" & {'--' if sv is None else f'{sv:.5g}'}"
        lines.append(row + r" \\")
    lines += [r"\hline", r"\end{tabular}", ""]

    for name, st in (result.val_stats or {}).items():
        lines += [
            rf"Out-of-sample validation (\texttt{{{name.replace('_', '-')}}}): "
            rf"$N = {st.get('N')}$, $\chi^2_\nu = {st.get('redchi', 0):.4g}$, "
            rf"RMSE $= {st.get('rmse', 0):.3g}$.",
            "",
        ]
    Path(path).write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Stratified validation reporting
# ---------------------------------------------------------------------------
#
# A single held-out chi2 answers "does the fit generalise" with one number, which
# is rarely the question worth asking.  When a kernel is fitted on one slice of a
# dataset -- one duration, one intensity -- what matters is *which direction* it
# fails in, and whether two directions interact.  These helpers cross-tabulate an
# already-computed residual by two categorical axes, so the residual is evaluated
# once and sliced many ways rather than recomputed per stratum.
#
# The axes are supplied by the caller as ``[(label, boolean mask), ...]``.
# Nothing here knows what a Keldysh parameter or an optical cycle is; that stays
# with the physics layer, which keeps this reusable for any pair of axes.


#: Metrics offered by :func:`residual_metrics`, as ``key -> (display label,
#: format spec)``.  A ``None`` format means "choose adaptively".
#: Every relative-error metric is reported in **percent** -- one unit for every
#: table, so a reader never has to check whether a cell is a fraction.
METRIC_SPECS: Dict[str, Tuple[str, Optional[str]]] = {
    "N": ("count", "d"),
    "chisqr": (r"chi2", None),
    "redchi": (r"reduced chi2", None),
    "rms_rel_pct": ("RMS relative error (%)", ".1f"),
    "rms_rel_pct_worst20": ("RMS rel. error, worst 20% of pulses (%)", ".1f"),
    "rms_rel_pct_worst10": ("RMS rel. error, worst 10% of pulses (%)", ".1f"),
    "rmse": ("RMSE", ".3e"),
    "median_abs_rel": ("median |rel. error| (%)", ".1f"),
    "p90_abs_rel": ("p90 |rel. error| (%)", ".1f"),
    "max_abs_rel": ("max |rel. error| (%)", ".1f"),
    "bias_rel": ("mean signed rel. error (%)", "+.1f"),
}


def residual_metrics(
    r: np.ndarray, sigma: np.ndarray, target: Optional[np.ndarray] = None
) -> Optional[Dict]:
    """Summary metrics for one slice of a sigma-normalised residual.

    Args:
        r: ``(model - target)/sigma``.
        sigma: The same sigma, so absolute errors can be recovered.
        target: Needed only for the relative-error metrics.

    Returns:
        A dict keyed by :data:`METRIC_SPECS`, or ``None`` for an empty slice.
        ``redchi`` uses ``dof = N``: no parameter was fitted to held-out points,
        so subtracting ``nvarys`` would be wrong here.
    """
    r = np.asarray(r)
    n = int(r.size)
    if n == 0:
        return None
    sigma = np.asarray(sigma)
    chi2 = float(np.sum(r**2))
    abs_err = r * sigma
    out = dict(
        N=n, chisqr=chi2, redchi=chi2 / n, rmse=float(np.sqrt(np.mean(abs_err**2)))
    )
    if target is not None:
        rel_pct = 100.0 * abs_err / np.asarray(target)
        # The interpretable twin of reduced chi2.  When sigma is a fixed
        # fraction of the target -- as it is here, 1% -- the residual *is* the
        # relative error in units of that fraction, so this is exactly
        # sqrt(redchi) in percent.  Computed from rel directly so it stays
        # correct for any other sigma convention.  Every relative metric is in
        # percent (see METRIC_SPECS).
        worst = np.sort(np.abs(rel_pct))  # ascending; the tail is the worst
        out.update(
            rms_rel_pct=float(np.sqrt(np.mean(rel_pct**2))),
            # RMS over the worst 20% / 10% of pulses in this slice: the tail a
            # single RMS averages away, and the first number to look at when
            # deciding whether a stratum is usable.
            rms_rel_pct_worst20=float(
                np.sqrt(np.mean(worst[-max(1, int(np.ceil(0.2 * n))) :] ** 2))
            ),
            rms_rel_pct_worst10=float(
                np.sqrt(np.mean(worst[-max(1, int(np.ceil(0.1 * n))) :] ** 2))
            ),
            median_abs_rel=float(np.median(np.abs(rel_pct))),
            p90_abs_rel=float(np.percentile(np.abs(rel_pct), 90)),
            max_abs_rel=float(np.max(np.abs(rel_pct))),
            bias_rel=float(np.mean(rel_pct)),
        )
    return out


def anova_oneway(
    row_groups: Sequence[Tuple[str, np.ndarray]],
    r: np.ndarray,
    sigma: np.ndarray,
    target: np.ndarray,
) -> Optional[Dict]:
    """One-way ANOVA of the signed relative error across strata.

    Answers one question: *does the systematic error depend on this axis?*
    The groups partition the pulses (overlapping strata are a different tool);
    the response is the signed relative error in percent.  A small p-value says
    the between-stratum differences in mean error are larger than the
    within-stratum scatter explains -- i.e. the model fails *differently* along
    this axis, which no single pooled RMS can show.

    The usual ANOVA caveats apply and matter here: the test compares *means*,
    so it is a statement about bias, not about spread, and the within-group
    variances are visibly unequal across strata (the F-test is only
    approximate under that heteroscedasticity).  Treat p as a ranking of which
    axes matter, not as a precise significance level.

    Args:
        row_groups: ``[(name, boolean mask), ...]`` -- should partition the
            pulses; groups with fewer than 2 members are dropped.
        r: ``(model - target)/sigma``.
        sigma: Same convention as :func:`residual_metrics`.
        target: Targets, for the relative error.

    Returns:
        ``dict`` with ``ss_between``, ``ss_within``, ``df_between``,
        ``df_within``, ``F``, ``p``, and per-group ``(name, N, mean)`` rows --
        or ``None`` when fewer than two usable groups remain.  ``p`` needs
        ``scipy.stats`` and is NaN if scipy is not installed.
    """
    rel = 100.0 * np.asarray(r) * np.asarray(sigma) / np.asarray(target)
    parts = []
    for name, mask in row_groups:
        x = rel[np.asarray(mask)]
        x = x[np.isfinite(x)]
        if x.size >= 2:
            parts.append((name, x))
    if len(parts) < 2:
        return None

    all_x = np.concatenate([x for _, x in parts])
    grand = float(np.mean(all_x))
    ss_between = float(sum(x.size * (np.mean(x) - grand) ** 2 for _, x in parts))
    ss_within = float(sum(np.sum((x - np.mean(x)) ** 2) for _, x in parts))
    df_b = len(parts) - 1
    df_w = int(all_x.size - len(parts))
    F = (ss_between / df_b) / max(ss_within / df_w, 1e-300)
    try:
        from scipy.stats import f as f_dist

        p = float(f_dist.sf(F, df_b, df_w))
    except ImportError:  # pragma: no cover - scipy is not a runtime dependency
        p = float("nan")
    return dict(
        ss_between=ss_between,
        ss_within=ss_within,
        df_between=df_b,
        df_within=df_w,
        F=float(F),
        p=p,
        groups=[(name, int(x.size), float(np.mean(x))) for name, x in parts],
    )


def format_anova(result: Optional[Dict], axis: str) -> str:
    """Render :func:`anova_oneway` as a compact aligned text block."""
    if result is None:
        return f"  ANOVA by {axis}: fewer than two usable strata"
    lines = [f"  ANOVA of signed relative error (%) by {axis}"]
    for name, n, mean in result["groups"]:
        lines.append(f"    {name:<22s} N={n:<5d} mean {mean:+7.1f} %")
    lines.append(
        f"    F({result['df_between']}, {result['df_within']}) = "
        f"{result['F']:.1f},  p = {result['p']:.2e}"
        + ("   <-- bias depends on this axis" if result["p"] < 0.01 else "")
    )
    return "\n".join(lines)


@dataclass
class CrossTable:
    """Residual metrics cross-tabulated by two categorical axes.

    Cells are ``None`` where a combination has no pulses, which is information
    rather than an error -- an empty cell says the dataset never probed that
    corner, and a metric printed there would invite a conclusion the data cannot
    support.
    """

    row_label: str
    col_label: str
    rows: List[str]
    cols: List[str]
    #: ``cells[(row, col)]`` -> metric dict or ``None``.
    cells: Dict[Tuple[str, str], Optional[Dict]]
    row_margin: Dict[str, Optional[Dict]]
    col_margin: Dict[str, Optional[Dict]]
    total: Optional[Dict]

    def value(self, row: str, col: str, metric: str):
        m = self.cells.get((row, col))
        return None if m is None else m.get(metric)

    def to_dict(self) -> Dict:
        """JSON-safe form, for saving alongside a result."""
        return dict(
            row_label=self.row_label,
            col_label=self.col_label,
            rows=list(self.rows),
            cols=list(self.cols),
            cells={
                f"{r}|{c}": self.cells.get((r, c)) for r in self.rows for c in self.cols
            },
            row_margin=self.row_margin,
            col_margin=self.col_margin,
            total=self.total,
        )


def cross_tabulate(
    r: np.ndarray,
    sigma: np.ndarray,
    target: Optional[np.ndarray],
    row_groups: Sequence[Tuple[str, np.ndarray]],
    col_groups: Sequence[Tuple[str, np.ndarray]],
    row_label: str = "rows",
    col_label: str = "cols",
) -> CrossTable:
    """Build a :class:`CrossTable` from two lists of ``(label, mask)``.

    Masks are boolean arrays over the residual.  They need not partition it and
    may overlap; each cell is simply the conjunction of its row and column mask.
    """
    cells = {}
    for rn, rm in row_groups:
        for cn, cm in col_groups:
            sel = np.asarray(rm) & np.asarray(cm)
            cells[(rn, cn)] = residual_metrics(
                r[sel], sigma[sel], None if target is None else target[sel]
            )

    def marg(mask):
        sel = np.asarray(mask)
        return residual_metrics(
            r[sel], sigma[sel], None if target is None else target[sel]
        )

    everything = np.zeros(np.asarray(r).shape, dtype=bool)
    for _, rm in row_groups:
        everything |= np.asarray(rm)
    return CrossTable(
        row_label=row_label,
        col_label=col_label,
        rows=[n for n, _ in row_groups],
        cols=[n for n, _ in col_groups],
        cells=cells,
        row_margin={n: marg(m) for n, m in row_groups},
        col_margin={n: marg(m) for n, m in col_groups},
        total=marg(everything),
    )


def _choose_fmt(values: Sequence[float]) -> str:
    """One format for a whole table, from the range it has to cover.

    Chosen per table rather than per cell: ``624.6`` sitting next to ``1,091``
    in the same column is harder to compare than either form used throughout,
    because the decimal points no longer line up.
    """
    vals = [abs(float(v)) for v in values if v is not None and np.isfinite(v)]
    vals = [v for v in vals if v != 0.0]
    if not vals:
        return ".3f"
    hi, lo = max(vals), min(vals)
    if hi >= 1e5 or lo < 1e-3:
        return ".3e"
    if hi >= 1e3:
        return ",.0f"
    if hi >= 10:
        return ".1f"
    return ".3f"


def _fmt_metric(v, fmt: Optional[str], empty: str = "--") -> str:
    """Format one cell; ``fmt=None`` falls back to a per-value choice."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return empty if v is None else ("inf" if v == v else "nan")
    if fmt is not None:
        # A count arrives as a float from any array-backed path (the heatmap
        # builds a float matrix so empty cells can be NaN), and "d" rejects
        # floats outright.
        if fmt.endswith(("d", "n")):
            return format(int(round(float(v))), fmt)
        return format(v, fmt)
    return format(v, _choose_fmt([v]))


def format_cross_table(
    table: CrossTable,
    metric: str = "redchi",
    fmt: Optional[str] = None,
    title: Optional[str] = None,
    note: Optional[str] = None,
    indent: int = 2,
    ascii_only: bool = False,
    margins: bool = True,
) -> str:
    """Render a :class:`CrossTable` as an aligned text table.

    Column widths are computed from the content, so numbers line up on their
    last digit and the eye can scan a row or a column without counting.  The
    margins are separated by a rule rather than merely appended, because a total
    that looks like another category is a reliable way to misread a table.

    Args:
        metric: Key from :data:`METRIC_SPECS`.
        fmt: Override the format; ``None`` uses the metric's own, and a metric
            with no declared format is rendered adaptively.
        ascii_only: Use ``-``/``|`` instead of box-drawing characters.
    """
    if metric not in METRIC_SPECS:
        raise KeyError(f"unknown metric {metric!r}; " f"have {sorted(METRIC_SPECS)}")
    nice, default_fmt = METRIC_SPECS[metric]
    fmt = default_fmt if fmt is None else fmt
    hz, vt, cross = ("-", "|", "+") if ascii_only else ("─", "│", "┼")
    pad = " " * indent
    tot = "all" if margins else None

    if fmt is None:
        # Every number that will appear, so one format covers the whole table.
        pool = [table.value(rn, cn, metric) for rn in table.rows for cn in table.cols]
        pool += [(m or {}).get(metric) for m in table.row_margin.values()]
        pool += [(m or {}).get(metric) for m in table.col_margin.values()]
        pool.append((table.total or {}).get(metric))
        fmt = _choose_fmt([v for v in pool if v is not None])

    body = [
        [_fmt_metric(table.value(rn, cn, metric), fmt) for cn in table.cols]
        for rn in table.rows
    ]
    if margins:
        for i, rn in enumerate(table.rows):
            m = table.row_margin.get(rn)
            body[i].append(_fmt_metric(None if m is None else m.get(metric), fmt))
        last = [
            _fmt_metric((table.col_margin.get(cn) or {}).get(metric), fmt)
            for cn in table.cols
        ]
        last.append(_fmt_metric((table.total or {}).get(metric), fmt))

    heads: List[str] = list(table.cols) + ([tot] if margins and tot else [])
    w_lab = max(
        [len(table.row_label)]
        + [len(r) for r in table.rows]
        + ([len(tot)] if margins and tot else [])
    )
    widths = []
    for j, h in enumerate(heads):
        col = [len(row[j]) for row in body] + [len(h)]
        if margins:
            col.append(len(last[j]))
        widths.append(max(col) + 2)

    out = []
    if title:
        out.append(f"{pad}{title}")
    elif metric != "N":
        out.append(f"{pad}{nice}")
    if note:
        out.append(f"{pad}  {note}")

    def rule(ch=hz):
        left = ch * (w_lab + 1)
        mid = ch * (sum(widths[: len(table.cols)]) + 1)
        if margins:
            return f"{pad}{left}{cross}{mid}{cross}{ch * widths[-1]}"
        return f"{pad}{left}{cross}{mid}"

    def line(label, vals):
        left = f"{pad}{label:<{w_lab}s} "
        # One trailing space so values never abut the closing divider; the rule
        # accounts for it, so every divider stays in the same column.
        mid = (
            "".join(f"{v:>{w}s}" for v, w in zip(vals[: len(table.cols)], widths)) + " "
        )
        if margins:
            return f"{left}{vt}{mid}{vt}{vals[-1]:>{widths[-1]}s}"
        return f"{left}{vt}{mid}"

    out.append(line(table.row_label, heads))
    out.append(rule())
    for rn, vals in zip(table.rows, body):
        out.append(line(rn, vals))
    if margins:
        out.append(rule())
        out.append(line(tot, last))
    out.append(
        f"{pad}  ({table.col_label} across, {table.row_label} down; "
        f"'--' = no pulses in that cell)"
    )
    return "\n".join(out)


def format_validation_report(
    table: CrossTable,
    metrics: Sequence[str] = (
        "N",
        "rms_rel_pct",
        "redchi",
        "median_abs_rel",
        "bias_rel",
    ),
    in_sample_redchi: Optional[float] = None,
    ascii_only: bool = False,
) -> str:
    """Several :func:`format_cross_table` views of the same table, stacked.

    One metric per table rather than several per cell: a cell holding three
    numbers has to be decoded, whereas three aligned tables can each be scanned
    at a glance.  ``N`` comes first because it decides which other cells mean
    anything.
    """
    notes = {
        "N": "how many held-out pulses fall in each cell",
        "redchi": (
            None
            if in_sample_redchi is None
            else f"in-sample reduced chi2 was {in_sample_redchi:.4g}"
        ),
        "rms_rel_pct": (
            "sqrt(reduced chi2) when sigma is 1% of target: the "
            "same information, in units anyone can act on"
        ),
        "bias_rel": (
            "a consistent sign within a cell is a systematic error, " "not scatter"
        ),
    }
    parts = []
    for m in metrics:
        parts.append(
            format_cross_table(
                table,
                m,
                title=METRIC_SPECS[m][0],
                note=notes.get(m),
                ascii_only=ascii_only,
            )
        )
    return "\n\n".join(parts)


def generate_validation_latex(
    table: CrossTable,
    path,
    metric: str = "redchi",
    fmt: Optional[str] = None,
    caption: str = "",
    label: str = "tab:validation",
) -> None:
    """Write the cross table as a standalone LaTeX ``tabular``.

    Pure text, like :func:`generate_latex_summary`, so it needs no optional
    dependency.
    """
    from pathlib import Path

    if metric not in METRIC_SPECS:
        raise KeyError(f"unknown metric {metric!r}")
    nice, default_fmt = METRIC_SPECS[metric]
    fmt = default_fmt if fmt is None else fmt
    ncol = len(table.cols) + 2
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{_latex_escape(caption) if caption else _latex_escape(nice)}}}",
        rf"  \label{{{label}}}",
        r"  \begin{tabular}{l" + "r" * (ncol - 2) + "|r}",
        r"    \hline",
        (
            "    "
            + _latex_escape(table.row_label)
            + " & "
            + " & ".join(_latex_escape(c) for c in table.cols)
            + r" & all \\"
        ),
        r"    \hline",
    ]
    for rn in table.rows:
        vals = [
            _fmt_metric(table.value(rn, cn, metric), fmt, empty="--")
            for cn in table.cols
        ]
        m = table.row_margin.get(rn)
        vals.append(_fmt_metric(None if m is None else m.get(metric), fmt, empty="--"))
        lines.append(f"    {_latex_escape(rn)} & " + " & ".join(vals) + r" \\")
    lines.append(r"    \hline")
    vals = [
        _fmt_metric((table.col_margin.get(cn) or {}).get(metric), fmt, empty="--")
        for cn in table.cols
    ]
    vals.append(_fmt_metric((table.total or {}).get(metric), fmt, empty="--"))
    lines += [
        "    all & " + " & ".join(vals) + r" \\",
        r"    \hline",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    Path(path).write_text("\n".join(lines))


def generate_validation_heatmap(
    table: CrossTable,
    path,
    metric: str = "redchi",
    log_scale: Optional[bool] = None,
    cmap: str = "viridis",
) -> None:
    """Heatmap of one metric over the cross table.

    Empty cells are left blank rather than drawn as zero.  Same optional
    dependency caveat as :func:`generate_corner_plot`.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - optional extra
        raise ImportError(
            "generate_validation_heatmap needs `matplotlib`: " "pip install matplotlib"
        ) from e

    M = np.full((len(table.rows), len(table.cols)), np.nan)
    for i, rn in enumerate(table.rows):
        for j, cn in enumerate(table.cols):
            v = table.value(rn, cn, metric)
            if v is not None:
                M[i, j] = v
    finite = M[np.isfinite(M)]
    if log_scale is None:
        # Log scale when the largest cell exceeds 5x the *median*, so that a
        # single extreme cell does not compress every other cell into one
        # shade.  A max/min ratio can stay small in exactly that case.
        log_scale = bool(
            finite.size > 1
            and np.all(finite > 0)
            and finite.max() / max(float(np.median(finite)), 1e-300) > 5.0
        )
    norm = matplotlib.colors.LogNorm() if log_scale else None

    fig, ax = plt.subplots(
        figsize=(1.35 * len(table.cols) + 3.0, 0.75 * len(table.rows) + 2.4)
    )
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(table.cols)), [str(c) for c in table.cols])
    ax.set_yticks(range(len(table.rows)), [str(r) for r in table.rows])
    ax.set_xlabel(table.col_label)
    ax.set_ylabel(table.row_label)
    ax.set_title(METRIC_SPECS[metric][0])
    fmt = METRIC_SPECS[metric][1]
    for i in range(len(table.rows)):
        for j in range(len(table.cols)):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "--", ha="center", va="center", color="0.5")
                continue
            # Label in the colour that stays readable against the cell.
            rgba = im.cmap(im.norm(M[i, j]))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(
                j,
                i,
                _fmt_metric(M[i, j], fmt),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if lum < 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, label=METRIC_SPECS[metric][0])
    fig.tight_layout()
    fig.savefig(str(path), bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_latex_report(
    result: "RetrievalResult",
    path,
    medium_name: str = "",
    figures: Optional[Sequence[Tuple[str, str]]] = None,
    cross_tables: Optional[Sequence[Tuple[str, "CrossTable", str]]] = None,
    latex_mapping: Optional[Dict[str, str]] = None,
    stored: Optional[Dict[str, float]] = None,
    notes: Optional[Sequence[str]] = None,
    standalone: bool = True,
) -> None:
    r"""One compilable document: the fit, the posterior, and whether to trust it.

    Writes the fitted values and uncertainties (with tidy and, optionally,
    stored values), the parameter correlation matrix, the given posterior
    figures, the held-out validation tables and any caveats into one
    ``.tex`` file, as the v1 pipeline's report did.

    Args:
        result: A completed :class:`RetrievalResult`.
        path: Output ``.tex``.
        figures: ``[(caption, filename), ...]`` included in order.  Filenames
            are written as given, so keep them relative to the ``.tex``.
        cross_tables: ``[(caption, table, metric), ...]`` for the validation
            section.
        stored: Previously published values, for a comparison column.
        notes: Free-text caveats appended verbatim -- the place to record that a
            chain is short or a stratum is out of domain.
        standalone: Emit a full document; ``False`` gives a fragment to
            ``\input`` into a larger one.
    """
    from pathlib import Path

    L: List[str] = []
    if standalone:
        L += [
            r"\documentclass[11pt,a4paper]{article}",
            r"\usepackage[margin=2.2cm]{geometry}",
            r"\usepackage[T1]{fontenc}",  # else < and > become inverted marks
            r"\usepackage{graphicx,booktabs,amsmath}",
            r"\graphicspath{{./}}",
            rf"\title{{GASFIR retrieval{': ' + medium_name if medium_name else ''}}}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
        ]

    # --- the fit ---------------------------------------------------------
    rms = np.sqrt(result.redchi) if result.redchi > 0 else float("nan")
    L += [
        r"\section{Fit}",
        "",
        rf"{result.ndata} points, {result.nvarys} free parameters, "
        rf"phases \texttt{{{result.method.replace('_', '-')}}}. "
        rf"$\chi^2 = {_latex_num(result.chisqr)}$, "
        rf"$\chi^2_\nu = {_latex_num(result.redchi)}$",
        rf"(RMS relative error {rms:.1f}\% when $\sigma$ is 1\% of target).",
        "",
    ]
    if result.timings:
        secs = ", ".join(f"{k} {v:.0f}\\,s" for k, v in result.timings.items())
        L += [rf"Wall time: {secs}.", ""]

    L += [
        r"\begin{tabular}{lrrr" + ("r" if stored else "") + "}",
        r"\toprule",
        (
            r"Parameter & Value & $\sigma$ & Tidy"
            + (r" & Stored" if stored else "")
            + r" \\"
        ),
        r"\midrule",
    ]
    for k in result.var_names:
        p_ = result.params[k]
        e = "--" if p_.stderr is None else f"{p_.stderr:.3g}"
        clean = _tidy_value(result, k, p_.value)
        row = (
            f"{_latex_label(k, latex_mapping)} & {p_.value:.5g} & {e} " f"& {clean:.5g}"
        )
        if stored:
            sv = stored.get(k)
            row += f" & {'--' if sv is None else f'{sv:.5g}'}"
        L.append(row + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", ""]

    # --- correlations: the reason to distrust a narrow error bar ---------
    if result.covar is not None and len(result.var_names) > 1:
        sd = np.sqrt(np.diag(result.covar))
        C = result.covar / np.outer(sd, sd)
        names = list(result.var_names)
        L += [
            r"\subsection{Parameter correlations}",
            "",
            r"\begin{tabular}{l" + "r" * len(names) + "}",
            r"\toprule",
            " & " + " & ".join(_latex_label(n, latex_mapping) for n in names) + r" \\",
            r"\midrule",
        ]
        for i, n in enumerate(names):
            L.append(
                _latex_label(n, latex_mapping)
                + " & "
                + " & ".join(f"{C[i, j]:.3f}" for j in range(len(names)))
                + r" \\"
            )
        L += [r"\bottomrule", r"\end{tabular}", ""]
        iu = np.triu_indices(len(names), 1)
        if iu[0].size:
            w = int(np.argmax(np.abs(C[iu])))
            a, b = names[iu[0][w]], names[iu[1][w]]
            v = C[iu][w]
            L += [
                rf"Strongest pair: {_latex_label(a, latex_mapping)}--"
                rf"{_latex_label(b, latex_mapping)} at ${v:+.3f}$."
                + (
                    r"  A magnitude above 0.95 means the two are not "
                    r"separately identifiable from this data: the quoted "
                    r"uncertainties describe a valley, not a point."
                    if abs(v) > 0.95
                    else ""
                ),
                "",
            ]

    # --- posterior figures ------------------------------------------------
    if figures:
        L += [r"\section{Posterior}", ""]
        for caption, fname in figures:
            caption = _latex_escape(caption)
            L += [
                r"\begin{figure}[htbp]",
                r"  \centering",
                rf"  \includegraphics[width=\linewidth]{{{fname}}}",
                rf"  \caption{{{caption}}}",
                r"\end{figure}",
                "",
            ]
        if result.acceptance_fraction is not None:
            L += [rf"Acceptance fraction " rf"{result.acceptance_fraction:.3f}.", ""]

    # --- held-out performance --------------------------------------------
    if cross_tables:
        L += [r"\section{Held-out validation}", ""]
        for caption, table, metric in cross_tables:
            tmp = Path(path).with_suffix(f".{metric}.tmp")
            # Not escaped here: generate_validation_latex owns that, and
            # escaping twice turns the "\" of "\%" into "\textbackslash{}".
            generate_validation_latex(
                table, tmp, metric=metric, caption=caption, label=f"tab:val-{metric}"
            )
            L += [tmp.read_text(), ""]
            tmp.unlink(missing_ok=True)
    for name, st in (result.val_stats or {}).items():
        if not isinstance(st, dict) or "redchi" not in st:
            continue
        L += [
            rf"\texttt{{{_latex_escape(str(name))}}}: $N = {st.get('N')}$, "
            rf"$\chi^2_\nu = {st['redchi']:.4g}$, RMS relative error "
            rf"{np.sqrt(st['redchi']):.1f}\%.",
            "",
        ]

    if notes:
        L += [r"\section{Caveats}", r"\begin{itemize}"]
        L += [rf"  \item {n}" for n in notes]  # notes are author-written LaTeX
        L += [r"\end{itemize}", ""]

    if standalone:
        L.append(r"\end{document}")
    Path(path).write_text("\n".join(L))


def generate_corner_plot(
    result: "RetrievalResult",
    path,
    latex_mapping: Optional[Dict[str, str]] = None,
    truths: Optional[Dict[str, float]] = None,
) -> None:
    """Corner plot of the posterior.

    Needs ``corner`` and ``matplotlib``, from the ``plots`` extra (also in
    ``retrieval``); they are not core dependencies.  Raises an ImportError
    naming them if either is missing.  Uses the Agg backend.
    """
    if result.flat_samples is None:
        raise ValueError("no samples to plot")
    try:
        import corner
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - optional extra
        raise ImportError(
            "generate_corner_plot needs `corner` and `matplotlib`: "
            "pip install corner matplotlib"
        ) from e

    labels = [_latex_label(k, latex_mapping) for k in result.var_names]
    tr = None if truths is None else [truths.get(k) for k in result.var_names]
    fig = corner.corner(
        np.asarray(result.flat_samples),
        labels=labels,
        truths=tr,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
    )
    fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)


def generate_trace_plot(
    chain: np.ndarray,
    var_names: Sequence[str],
    path,
    latex_mapping: Optional[Dict[str, str]] = None,
) -> None:
    """Walker trajectories per parameter, for judging mixing by eye.

    Takes the *unflattened* ``(n_steps, n_walkers, n_dim)`` chain -- a trace
    plot of flattened samples would be meaningless.  Same optional-dependency
    caveat as :func:`generate_corner_plot`.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - optional extra
        raise ImportError(
            "generate_trace_plot needs `matplotlib`: pip install matplotlib"
        ) from e

    chain = np.asarray(chain)
    if chain.ndim != 3:
        # Enforced rather than merely documented: a 2-D array is almost always
        # flattened samples, and indexing shape[2] would fail obscurely.
        raise ValueError(
            f"trace plot needs the unflattened (n_steps, n_walkers, n_dim) "
            f"chain; got shape {chain.shape}. Flattened samples have no "
            f"per-walker trajectory to draw."
        )
    n_dim = chain.shape[2]
    fig, axes = plt.subplots(n_dim, 1, figsize=(9, 2.0 * n_dim), sharex=True)
    axes = np.atleast_1d(axes)  # type: ignore[call-overload]
    for j in range(n_dim):
        axes[j].plot(chain[:, :, j], alpha=0.25, lw=0.5)
        axes[j].set_ylabel(_latex_label(var_names[j], latex_mapping))
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data and fit against wavelength, for field-resolved scans (solids)
# ---------------------------------------------------------------------------


def scan_curves(
    values: Dict[str, float],
    fields_VA: Sequence[float],
    wavelengths_nm: Sequence[float],
    fwhm_cycles: float = 1.0,
    cep: float = 0.0,
    return_electron_density: bool = True,
    n_buckets: int = 4,
    dT_target: float = 1e-3,
) -> np.ndarray:
    """The model on a field x wavelength grid, per atom like ``a0`` and ``Y``.

    What :func:`generate_points_plot` draws as lines.  Each (field,
    wavelength) pair is one pulse; the wavelengths are split into
    ``n_buckets`` shared grids so a short pulse is not evaluated on the
    longest one's window.

    Args:
        values: Kernel parameters, e.g. ``result.params.values_dict``.
        fields_VA: Peak fields, V/A.
        wavelengths_nm: Central wavelengths, nm.
        fwhm_cycles: Pulse FWHM in optical cycles.
        cep: Carrier-envelope phase, rad.
        return_electron_density: The bare rate integral (uncapped ``n_e``),
            as fitted for solids, instead of ``1 - exp(-integral)``.
        n_buckets: Shared grids to split the wavelengths into.
        dT_target: Accuracy target of the automatic ``dT``, as in
            :func:`~gasfir.datasets.build_dataset`.  Pass the fit's own
            value, so the curves are evaluated as the fit was.

    Returns:
        ``(len(fields_VA), len(wavelengths_nm))``.
    """
    import pandas as pd

    from .datasets import build_dataset
    from .kernel import KernelParams
    from .observables import ionization_probability_batch
    from .units import AtomicUnits

    params = KernelParams(
        **{k: float(v) for k, v in values.items() if k in KernelParams._fields}
    )
    wl = np.asarray(wavelengths_nm, dtype=float)
    out = np.empty((len(fields_VA), len(wl)))
    for idx in np.array_split(np.argsort(wl), min(n_buckets, len(wl))):
        rows = [
            dict(
                wavel=wl[j],
                intens=float(
                    AtomicUnits.field_au_to_intensity_Wcm2(AtomicUnits.VA_to_au(e0))
                ),
                cep=cep,
                FWHM_OC=fwhm_cycles,
                Y=0.0,
                i_field=i,
                i_wl=j,
            )
            for i, e0 in enumerate(fields_VA)
            for j in idx
        ]
        table = pd.DataFrame(rows)
        ds = build_dataset(table, dT_target=dT_target)
        y = ionization_probability_batch(
            ds.fields,
            ds.grid,
            params,
            return_electron_density=return_electron_density,
        )
        out[table.i_field.to_numpy(), table.i_wl.to_numpy()] = np.asarray(y)
    return out


def generate_points_plot(
    fit,
    path,
    held_out=None,
    excluded=None,
    curves: Optional[Dict[str, Any]] = None,
    cell: Optional[Cell] = None,
    title: Optional[str] = None,
) -> None:
    """Data and fit against wavelength, coloured by peak field.

    Fitted points are open black circles, held-out points are filled in
    their field's colour, and points excluded from both (e.g. below a noise
    floor) are grey crosses, so the figure shows at a glance what the fit saw.

    Args:
        fit: DataFrame of the fitted points: ``wavel`` (nm), ``E0`` (V/A),
            ``Y`` (per atom).
        path: Output file; the format follows the suffix.
        held_out: Validation points, same columns; optional.
        excluded: Points left out of fit and validation; optional.
        curves: ``{"fields_VA", "wavelengths_nm", "Y"}``, ``Y`` from
            :func:`scan_curves`; one line per field.
        cell: Plot ``n_e`` per nm^3, converted from per atom through the
            cell, instead of ``Y`` per atom.
        title: Figure title.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as e:  # pragma: no cover - optional extra
        raise ImportError(
            "generate_points_plot needs `matplotlib`: pip install matplotlib"
        ) from e

    # Y per atom -> n_e per nm^3 (1 nm = 1 / 0.0529177 bohr).
    scale = (
        1.0
        if cell is None
        else convert_units(1.0, cell, "per_atom", "per_bohr3") / 0.0529177210903**3
    )
    sets = [s for s in (fit, held_out, excluded) if s is not None and len(s)]
    fields = [float(e) for s in sets for e in s.E0]
    if curves is not None:
        fields += [float(e) for e in curves["fields_VA"]]
    norm = matplotlib.colors.Normalize(min(fields), max(fields))
    cmap = plt.get_cmap("tab20b")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    handles = []
    if curves is not None:
        x = np.asarray(curves["wavelengths_nm"]) / 1e3
        for e0, y in zip(curves["fields_VA"], np.asarray(curves["Y"])):
            # A log axis cannot draw a model that has rounded to <= 0, and a
            # line dropped to the bottom edge would read as data.
            ax.plot(x, np.where(y > 0, y * scale, np.nan), color=cmap(norm(e0)), lw=1)
        handles.append(Line2D([], [], color="0.5", lw=1, label="GASFIR fit"))
    if held_out is not None and len(held_out):
        ax.scatter(
            held_out.wavel / 1e3,
            held_out.Y * scale,
            c=cmap(norm(held_out.E0.to_numpy(float))),
            s=18,
            zorder=3,
        )
        handles.append(Line2D([], [], marker="o", ls="", color="0.5", label="Held out"))
    if excluded is not None and len(excluded):
        ax.scatter(
            excluded.wavel / 1e3,
            excluded.Y * scale,
            marker="x",
            color="0.45",
            s=26,
            zorder=3,
        )
        handles.append(
            Line2D([], [], marker="x", ls="", color="0.45", label="Excluded")
        )
    ax.scatter(
        fit.wavel / 1e3,
        fit.Y * scale,
        facecolors="none",
        edgecolors="k",
        s=34,
        zorder=4,
    )
    handles.append(
        Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="Fitted")
    )

    ax.set_yscale("log")
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel(r"$n_e$ (nm$^{-3}$)" if cell is not None else "Y per atom")
    ax.legend(handles=handles, fontsize=7, loc="lower left")
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label=r"Field $E_0$ (V/$\AA$)")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(str(path), bbox_inches="tight", dpi=150)
    plt.close(fig)
