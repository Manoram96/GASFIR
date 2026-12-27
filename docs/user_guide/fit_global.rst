Global search (CMA-ES)
======================

The first phase, ``"global"`` in ``phases=``, searches the whole box of every
free parameter for the region of the lowest :math:`\chi^2`.  It does not need
a good starting point, and it does not need derivatives.  It is run by
:func:`~gasfir.retrieval.run_global_search`, which :func:`~gasfir.retrieval.fit`
and :func:`~gasfir.retrieval.retrieve` call for you.

How it works
------------

CMA-ES (covariance matrix adaptation evolution strategy) evaluates a population
of points drawn from a Gaussian, keeps the best of them, and moves and
reshapes the Gaussian towards them.  Over the generations the Gaussian learns
the shape of the valley, including correlations between parameters such as
``a0`` and ``a4``.  The parameters are scaled so that every box becomes the
unit interval, and the first Gaussian has a width of 0.3 of it
(``cma_sigma0``).

A run stops when the best :math:`\chi^2` improves by less than 0.1 %
(``cma_plateau_thr``) over the last 50 or more generations
(``cma_plateau_window``), or when it has used ``cma_maxfevals`` evaluations
(3000 by default).  With five free parameters a run takes several hundred
evaluations.

Restarts
--------

On a surface with several minima a single run can settle in the wrong one,
and running it longer only refines that minimum.  So the search is repeated
rather than run long: by default 16 runs (``1 + cma_restarts``, with
``cma_restarts = 15``), each from an independent starting point drawn
uniformly in the boxes and with its own seed.  The best result goes on to the
next phase.  With ``verbose=True`` each restart prints its :math:`\chi^2` and
its best point, which shows how many of them found the same basin.

A wide box therefore costs restarts, not evaluations per restart.  If the
boxes are well known and the starting point is close, reduce
``cma_restarts`` to 4, or 0.  Narrowing the boxes is cheaper still.

Settings
--------

All settings are fields of :class:`~gasfir.retrieval.RetrievalConfig`:

===============================  =============================================
field                            effect
===============================  =============================================
``cma_restarts`` (15)            extra runs from fresh starting points
``cma_maxfevals`` (3000)         evaluation budget of each run
``cma_seed`` (42)                seed of the first run; the restarts' seeds are
                                 derived from it.  Must be non-zero.
``cma_sigma0`` (0.3)             first step, as a fraction of each box
``cma_plateau_thr`` (0.001)      relative improvement below which a run stops;
                                 ``<= 0`` spends the whole budget
``cma_plateau_window`` (None)    generations the improvement is measured over;
                                 ``None`` gives ``max(50, budget // 50)``
``cma_popsize_factor`` (1.0)     multiplies the population ``4 + 3 ln n``
``cma_restart_from``             ``"sample"`` starts each restart at a random
                                 point of the boxes; ``"best"`` at the best
                                 point so far
``cma_log_params`` (empty)       parameters whose restart points are drawn
                                 log-uniformly
===============================  =============================================

Bounds, and how strictly they hold
----------------------------------

The search stays inside the boxes.  :func:`~gasfir.retrieval.fit` uses
:data:`~gasfir.retrieval.FIT_BOUNDS` unless ``bounds=`` changes them.  Three
of the default limits are numerical, and should stay hard:

* ``a1 > 0``: at ``a1 = 0`` the kernel is singular at ``T = 0``;
* ``a4 >= -1.5``: below it the pre-exponential grows with ``T``
  (:doc:`parameters`);
* the floor of ``a3``: the exponent is proportional to ``a1 a3``, so a large
  negative product overflows ``exp()``.  With a soft floor, CMA-ES heads for
  large negative ``a3`` together with large ``a1``, where most evaluations
  overflow.

Other limits are often guesses.  With :func:`~gasfir.retrieval.retrieve` a
bound can be made soft: ``Parameter.taper`` sets how much it costs to cross
it.  ``0`` is a hard wall, a width ``w`` makes going ``w`` past the edge cost 1
in :math:`\chi^2`, and ``inf`` ignores the bound.

.. code-block:: python

   from gasfir.retrieval import apply_bound_taper

   # 5% of each box width past the edge costs 1 in chi2.  Other parameters
   # keep hard bounds.
   params = apply_bound_taper(params, 0.05, only=["a0", "a2"])

Reproducibility
---------------

.. warning::

   ``cma_seed`` must be non-zero.  The ``cma`` package treats a seed of
   ``None`` or ``0`` as "use the time", so a seed of 0 silently makes the run
   irreproducible.  Passing 0 warns.

With the same seed, a run is reproducible to rounding level, not to the last
bit: the number of pulses evaluated together depends on the memory available,
which changes the order of summation, and fast-math allows reordering too.

.. note::

   CMA-ES needs at least two free parameters.  At one, ``cma`` intermittently
   fails to initialize, so :func:`~gasfir.retrieval.run_global_search` refuses.
   Use ``phases="local"`` for a one-parameter fit.
