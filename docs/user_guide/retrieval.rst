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
bounds, each with its own seed, and keeps the best.**  This is deliberate and
measured: on a multimodal test valley with a six-decade ``a0`` bound, a single
3000-evaluation run found the better basin in 17% of trials, and spending ten
times the budget on *one* run did not help at all -- it returned the same
median :math:`\chi^2` as the short run.  The same budget spent on restarts
moved the median onto the good basin; 15 restarts reached it in 92% of trials.
So repetition is what buys confidence that the global minimum found is the
true one, and a wide search box costs restarts, not evaluations per restart.
If the bounds are well known and the starting point is close, reduce
``cma_restarts`` (4, or even 0); the cheaper and better fix is always to
narrow the box -- the per-atom bounds for ``a0``, the gap window for ``E_g``.

CMA-ES stalling at the end of each start is not a misconfiguration.  With the
plateau rule disabled and three times the budget it returns the identical
:math:`\chi^2` to seven digits.  The stop rule ends a stalled search early;
the least-squares phase then does the real descent.

Sampling
--------

The third phase samples the posterior around the LM optimum with
``max(32, 4 n)`` walkers (Goodman-Weare stretch move), seeded from the Laplace
covariance when the local phase produced one.  It is gradient-free on purpose:
a reverse-mode gradient of this objective costs ~32 residual evaluations, so
one NUTS trajectory would cost on the order of a thousand ensemble sweeps.
Walkers are the parallel axis, and ``vmap`` takes them directly.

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

Statistical tests on the *validation* residuals -- per-stratum RMS, worst-10%
and worst-20% tails, and the one-way ANOVA that asks whether the bias depends
on duration, Keldysh regime or wavelength -- live on the :doc:`validation`
page.

The Jacobian: finite differences, measured
------------------------------------------

LM needs a Jacobian, and this is the one place where automatic differentiation
is *not* the default, because it was measured and lost.  On the largest
hydrogen bucket (6.34M grid elements; one residual evaluation = 904 ms), a
two-point finite-difference Jacobian costs 5.0 s; forward-mode AD column by
column costs 16.7 s and doubles peak memory (3.24 GB against 1.62 GB), because
it holds a tangent copy of the working set and the tangent width also shrinks
the pulse chunk.  Batching all tangents at once needs 9.7 GB for a single
pulse and cannot run on a 16 GB machine at all.  Both AD modes remain
available (``lm_jacobian_mode="columnwise"`` or ``"batched"``) and are useful
on hardware with more memory per core; the default is simply the measured
winner here.

The finite-difference step is also not scipy's default:

.. code-block:: python

   RetrievalConfig(lm_fd_step=1e-6)     # not sqrt(eps) ~ 1.5e-8

With fast-math on, the residual carries up to ~1.4e-6 relative noise, so the
optimal step balances that noise against truncation error.  Swept against the
AD Jacobian as ground truth, the error minimum sits at ``h = 1e-6``;
``sqrt(eps)`` lands 73x worse.  If you turn fast-math off
(``GASFIR_NO_FAST_MATH=1``), the noise floor drops and a smaller step becomes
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
and ``a3``'s floor (``exp()`` overflow).  Softening ``a3`` sent 56% of CMA-ES
evaluations non-finite, because the search went straight to ``a3 ~ -8.7`` with
``a1 ~ 50``.

.. _calibration:

Memory, and calibrating it
--------------------------

Every batching decision scales with one constant, the working bytes per kernel
element.  On an unfamiliar machine, measure it before committing to a long run:

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H --calibrate

The figure comes from XLA's own ``memory_analysis``, not from sampling RSS.

.. warning::

   An RSS-difference version of this measured **0.4 B/element** against a true
   ~256, because XLA pools its buffers: the second call to a probe reuses the
   first's allocation and the high-water mark never moves.  The planner then
   concluded a 5-tangent ``jacfwd`` over every pulse would fit in 0.0 GB.

   Calibration therefore only ever **raises** the estimate, never lowers it.
   ``memory_analysis`` covers one executable, while the planner predicts peak
   *process* memory -- 297 MB against 4.8 GB, measured -- so the measurement is a
   lower bound by construction.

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
fast-math permits reassociation.  Expect agreement to ~6 significant figures, not
to the last bit.

.. note::

   CMA-ES needs **at least two free parameters**.  At one, cma's bound-transform
   initialisation is unreliable -- 3 of 15 runs raised ``not yet initialized
   (dimension needed)`` and the rest succeeded.  ``run_global_search`` refuses
   rather than failing intermittently; use ``phases="local"`` for a 1-D fit.
