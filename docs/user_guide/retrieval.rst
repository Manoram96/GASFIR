Fitting
=======

Three phases
------------

.. code-block:: python

   from gasfir.retrieval import Parameters, RetrievalConfig, retrieve

   params = Parameters()
   params.add("E_g", 0.5, vary=False)
   params.add("a0", 6.5, vary=True, min=1e-6, max=100.0)
   params.add("a1", 3.5, vary=True, min=1e-6, max=20.0)
   params.add("a2", 3.4, vary=True, min=-5.0, max=20.0)

   result = retrieve(residual_fn, params, RetrievalConfig(verbose=True),
                     phases="global,local,mcmc")

``global`` -- **CMA-ES**, derivative-free, over the unit box, restarted from
fresh starting points.  Its job is to find the right basin, not a precise
minimum.

``local`` -- **Levenberg-Marquardt**, Gauss-Newton with a finite-difference
Jacobian.  Does most of the actual descent.

``mcmc`` -- **Goodman-Weare** affine-invariant ensemble sampling (emcee's
algorithm, vectorised in JAX).  Gives the uncertainties, the correlations, and
the corner plot.

What to expect from each phase
------------------------------

The numbers in this section come from the hydrogen test problem used
throughout development: the 51-pulse TDSE slice (800 nm grid at one intensity,
duration and CEP) with 5 free parameters.  They are indicative of the shape of
a run, not guarantees for another medium.

==============  =================  ====================================================
phase           cost               what it achieves
==============  =================  ====================================================
CMA-ES          ~200 evals/start   :math:`\chi^2` 4.9e5 -> 1.1e5, then stalls
LM              ~40-60 iterations  1.1e5 -> 9.2e3, a further 12x
sampling        a few 100 steps    error bars, correlations, a slightly better optimum
==============  =================  ====================================================

**The global phase is repeated, not long.**  By default it runs **16 searches**
(``1 + cma_restarts = 15``) **from independent starting points sampled in the
bounds, each with its own seed, and keeps the best.**  On a valley with
several minima, a single run can settle in the wrong one, and running it
longer only refines the minimum it is already in.  Each restart is an
independent chance to land in the best basin, so repeating the search is what
gives confidence that the minimum found is the global one: a wide search box
costs restarts, not evaluations per restart.  If the bounds are well known and the starting point is close, reduce
``cma_restarts`` (4, or even 0); the cheaper and better fix is always to
narrow the box -- the per-atom bounds for ``a0``, the gap window for ``E_g``.

CMA-ES stalling at the end of each start is not a misconfiguration: once it
has found the basin, more evaluations do not improve :math:`\chi^2`.  The stop
rule ends a stalled search early, and the least-squares phase then does the
real descent.

Sampling
--------

The third phase samples the posterior around the LM optimum with
``max(32, 4 n)`` walkers (Goodman-Weare stretch move), seeded from the Laplace
covariance when the local phase produced one.  It is gradient-free on purpose:
a reverse-mode gradient of this objective costs ~32 residual evaluations
(``benchmarks/RESULTS_argon_step1.md``), so one NUTS trajectory would cost on
the order of a thousand ensemble sweeps.  Walkers are evaluated in batches of
``mcmc_walker_chunk`` (one at a time on a CPU, where a single evaluation
already uses every core).

What it produces, and what each output is for:

* **Error bars** -- ``result.params[k].stderr`` is filled from the posterior
  width.  The likelihood is scaled so that the Laplace step and the sampler
  describe the *same* posterior; without that, the two phases report error
  bars differing by :math:`\sqrt{\chi^2_\nu}`.
* **Correlations and the corner plot** (``corner.png``, from
  :func:`~gasfir.retrieval.generate_corner_plot`) -- the 2-D marginals are the
  main scientific output of the phase.  Which pairs are degenerate, whether a
  parameter is bounded by data or by its box, and whether the optimum sits on
  a ridge are all visible here and invisible in 1-D error bars.  Read it
  before the numbers: a 1-D scan cuts *across* a correlated ridge and will
  mislead.
* **The trace plot** (``trace.png``) -- walkers against step index, the
  burn-in check.
* **Convergence is measured, not assumed.**  The integrated autocorrelation
  time :math:`\tau` is estimated per parameter; the chain is extended in
  segments until it is at least :math:`50\tau` long with :math:`\tau` stable
  to 5% (``mcmc_n_tau``, ``mcmc_tau_rtol``, up to ``mcmc_max_segments``), and
  burn-in and thinning are then taken from :math:`\tau` rather than from fixed
  fractions.  A chain that fails to converge warns and says to resume.
* **Checkpointing.**  Sampling is the long phase, so the chain is flushed to
  ``chain_<medium>.h5`` every 25 steps.  An interrupted run keeps its chain;
  ``mcmc_resume=True`` continues it, and
  :func:`~gasfir.retrieval.post_process_mcmc` re-slices burn-in and thinning
  afterwards without re-sampling.
* **Rounding to tidy values** (optional, ``snap_values=True``).  Each
  parameter is rounded inside its uncertainty *given the ones already
  rounded*, and the rest are re-fitted to follow
  (:func:`~gasfir.retrieval.snap_jointly`).  Rounding starts from the best
  point found -- the optimum sampling started from, or the chain's
  highest-posterior sample, whichever has the lower :math:`\chi^2` -- and not
  from the posterior medians: on a correlated ridge the medians can lie well
  off the best fit.  If the rounding costs too much :math:`\chi^2`, nothing
  is rounded and the medians are reported.

Statistical tests on the *validation* residuals -- per-stratum RMS, worst-10%
and worst-20% tails, and the one-way ANOVA that asks whether the bias depends
on duration, Keldysh regime or wavelength -- live on the :doc:`validation`
page.

The Jacobian: finite differences
--------------------------------

LM needs a Jacobian, and this is the one place where automatic differentiation
is *not* the default.  A two-point finite-difference Jacobian needs one extra
residual evaluation per free parameter and no more memory than the residual
itself.  Forward-mode AD carries a derivative copy of the kernel's working
memory alongside each evaluation: column by column it needs twice the memory,
and with all parameters at once ``1 + n_free`` times, which on the largest
grids does not fit on a typical workstation.  The extra memory also forces
smaller pulse batches, so AD is slower as well.  Both AD modes remain
available (``lm_jacobian_mode="columnwise"`` or ``"batched"``) for machines
with more memory per core.

The finite-difference step is also not scipy's default:

.. code-block:: python

   RetrievalConfig(lm_fd_step=1e-6)     # not sqrt(eps) ~ 1.5e-8

With fast-math on, the residual is not accurate to machine precision, and a
finite difference divides that rounding noise by the step.  The step therefore
balances noise against truncation error, which puts it well above
``sqrt(eps)``.  ``benchmarks/compare_jacobian_modes.py`` sweeps the step
against the AD Jacobian on your machine.  If you turn fast-math off
(``GASFIR_NO_FAST_MATH=1``), the noise drops and a smaller step becomes
optimal again.

Bounds, and how strictly they hold
----------------------------------

A hard bound asserts a value is *impossible*, which is rarely what is meant.
``Parameter.taper`` makes strictness a dial: ``0`` is a hard wall, a width ``w``
makes going ``w`` past the edge cost 1 in :math:`\chi^2`, and ``inf`` ignores the
bound entirely.

.. code-block:: python

   from gasfir.retrieval import apply_bound_taper

   # 5% of each box width past the edge costs 1 in chi2 -- but keep the physical
   # limits hard, whatever the rest does.
   params = apply_bound_taper(params, 0.05, only=["log10_a0", "a2"])

Keep hard: ``a1 > 0`` (a ``0/0``), ``a4 >= -1.5`` (the decay/growth boundary),
and ``a3``'s floor (``exp()`` overflow).  With a soft ``a3`` floor, CMA-ES
heads for large negative ``a3`` together with large ``a1``, where most
evaluations overflow.

.. _calibration:

Memory, and calibrating it
--------------------------

Every batching decision scales with one constant, the working bytes per kernel
element.  On an unfamiliar machine, measure it before committing to a long run:

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H --calibrate

The figure comes from XLA's own ``memory_analysis``, not from sampling RSS.

Sampling the process's memory use (RSS) does not work here: XLA reuses its
buffers between calls, so the high-water mark barely moves.

.. note::

   Calibration only ever **raises** the estimate, never lowers it.
   ``memory_analysis`` covers one compiled program, while the planner predicts
   the peak memory of the whole process, which can be many times larger, so
   the measurement is a lower bound.

On a cluster, cgroup limits are honoured.  SLURM often enforces ``--mem`` through
a cgroup *without* exporting ``SLURM_MEM_PER_NODE``, and the psutil fallback then
reports the node's free memory: a job limited to 8 GB on a 512 GB node would
budget from 512 GB.

Reproducibility
---------------

.. warning::

   ``cma_seed`` must be **non-zero**.  cma documents "``None`` and ``0`` equate to
   ``time``", so a seed of 0 silently makes the run irreproducible.  Passing 0
   warns.  Restart seeds are derived from ``cma_seed``, so one seed pins the
   whole multi-start phase.

Runs are also not bit-reproducible across differing memory conditions: the pulse
chunk changes with the detected budget, which reorders the summation, and
fast-math permits reassociation.  Expect agreement to rounding level, not to
the last bit.

.. note::

   CMA-ES needs **at least two free parameters**.  At one, cma's bound-transform
   initialisation intermittently raises ``not yet initialized (dimension
   needed)``.  ``run_global_search`` refuses rather than failing at random; use ``phases="local"`` for a 1-D fit.
