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

``global`` -- **CMA-ES**, derivative-free, over the unit box.  Gets into the right
region.

``local`` -- **Levenberg-Marquardt**, Gauss-Newton with a finite-difference
Jacobian.  Does most of the descent.

``mcmc`` -- **Goodman-Weare** affine-invariant ensemble sampling, emcee's
algorithm vectorised in JAX.  Gives the uncertainties and, more usefully, the
correlations.

.. note::

   The pipeline is **derivative-free except for LM**, which uses finite
   differences.  Automatic differentiation is available (``lm_jacobian_mode`` of
   ``"columnwise"`` or ``"batched"``) but is not the default, because it is slower
   *and* hungrier here -- see :ref:`fd-vs-ad`.

What to expect from each phase
------------------------------

Measured on the 51-pulse hydrogen set, 5 free parameters:

==============  ===========  =====================================================
phase           cost         what it achieves
==============  ===========  =====================================================
CMA-ES          ~200 evals   :math:`\chi^2` 4.9e5 -> 1.1e5, then **stalls**
LM              ~40-60 iter  1.1e5 -> 9.2e3, a further **12x**
sampling        400 steps    correlations, and a slightly better optimum still
==============  ===========  =====================================================

CMA-ES stalling is not a misconfiguration.  With the plateau rule disabled and
three times the budget it returns *identical* :math:`\chi^2` to seven digits --
512 consecutive evaluations with no improvement.  Every plateau window from 20 to
80 generations lands on the same value.  So the v1 stopping rule is right, and
the least-squares step is doing the real work rather than polishing.

.. _fd-vs-ad:

Why finite differences beat autodiff here
-----------------------------------------

Measured per Jacobian, on the largest bucket (6.34M elements, one residual =
904 ms):

=================  =============  ============  ===========  =========
mode               per Jacobian   x residual    live copies  peak
=================  =============  ============  ===========  =========
``fd`` (2-point)   **5000 ms**    5.53          1            **1.62 GB**
``columnwise``     16701 ms       18.47         2            3.24 GB
``batched``        --             --            1 + n = 6    9.73 GB
=================  =============  ============  ===========  =========

Finite differences are **3.34x faster** and use a fifth of the memory.  Forward
mode holds ``1 + n_tangents`` copies of the working set, and the tangent width
*also* narrows the pulse chunk, so AD pays twice.  ``batched`` cannot be measured
on a 16 GB machine at all: it needs 9.7 GB for a *single* pulse and cannot chunk
below one.

The step size is not scipy's default:

.. code-block:: python

   RetrievalConfig(lm_fd_step=1e-6)     # not sqrt(eps) ~ 1.5e-8

Swept against the AD Jacobian, the error minimum is at ``h = 1e-6``, with
round-off (:math:`\propto 1/h`) below it and truncation (:math:`\propto h`) above.
scipy's ``sqrt(eps)`` measures **73x worse**, because the residual carries up to
1.4e-6 relative error from fast-math rather than being accurate to machine
epsilon.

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
   warns.

Runs are also not bit-reproducible across differing memory conditions: the pulse
chunk changes with the detected budget, which reorders the summation, and
fast-math permits reassociation.  Expect agreement to ~6 significant figures, not
to the last bit.

.. note::

   CMA-ES needs **at least two free parameters**.  At one, cma's bound-transform
   initialisation is unreliable -- 3 of 15 runs raised ``not yet initialized
   (dimension needed)`` and the rest succeeded.  ``run_global_search`` refuses
   rather than failing intermittently; use ``phases="local"`` for a 1-D fit.

Chains are checkpointed
-----------------------

Sampling is the long phase.  It writes progress every 25 steps to
``chain_<medium>.h5``, so a run that is interrupted still leaves a usable chain,
and the burn-in fraction can be reconsidered afterwards without re-sampling.
