Least-squares fit (Levenberg--Marquardt)
========================================

The second phase, ``"local"`` in ``phases=``, starts from the best point of the
global search and descends to the minimum of its basin.  It is run by
:func:`~gasfir.retrieval.run_local_polish`.  Without the global phase it
starts from the starting values, which is enough when they are already close,
for example when refitting a published set to similar data.

How it works
------------

Levenberg--Marquardt (LM) is the standard method for minimizing a sum of
squares.  Each step solves a linearized problem built from the Jacobian, the
derivative of every residual with respect to every free parameter, and blends
a Gauss--Newton step with a gradient step.  The steps stay inside the boxes; a
parameter that ends on an edge is reported as such.

The fit stops when :math:`\chi^2` improves by less than a relative ``1e-8``
(``lm_tol``), when the projected gradient falls below ``lm_gtol``, or after
``lm_max_iter`` iterations (120).

Error bars from the curvature
-----------------------------

At the minimum, the Jacobian gives the curvature of :math:`\chi^2`, and its
inverse is the covariance of the fitted parameters (the Laplace
approximation, :func:`~gasfir.retrieval.laplace_covariance`).  The covariance
is scaled by :math:`\chi^2_\nu` (``scale_covar=True``), as lmfit and
``scipy.optimize.curve_fit`` do by default: the 1 % default uncertainty is a
guess, and the scaling makes the error bars reflect the actual misfit.

With ``phases="global,local"`` these are the reported error bars.  They assume
the minimum is a quadratic bowl.  On a curved or flat valley, such as the
``a0``--``a4`` degeneracy, they can be far off; sampling (:doc:`fit_sampling`)
does not make that assumption.

The Jacobian: finite differences
--------------------------------

By default the Jacobian comes from finite differences, not automatic
differentiation.  A two-point finite difference needs one extra residual
evaluation per free parameter and no more memory than the residual itself.
Forward-mode AD carries a derivative copy of the kernel's working memory
alongside each evaluation: column by column it needs twice the memory, and
with all parameters at once ``1 + n_free`` times, which on the largest grids
does not fit on a typical workstation.  The extra memory also forces smaller
pulse batches, so AD is slower as well.  Both AD modes remain available
(``lm_jacobian_mode="columnwise"`` or ``"batched"``) for machines with more
memory.

The finite-difference step is not scipy's default:

.. code-block:: python

   RetrievalConfig(lm_fd_step=1e-6)     # not sqrt(eps) ~ 1.5e-8

With fast-math on, the residual is not accurate to machine precision, and a
finite difference divides that rounding noise by the step.  The step
therefore balances noise against truncation error, which puts it well above
``sqrt(eps)``.  ``benchmarks/compare_jacobian_modes.py``, in the source
repository, compares steps against the AD Jacobian on your machine.  With
fast-math off (``GASFIR_NO_FAST_MATH=1``) the noise drops and a smaller step
becomes better.

Settings
--------

===============================  =============================================
field                            effect
===============================  =============================================
``lm_max_iter`` (120)            iteration limit
``lm_tol`` (1e-8)                relative :math:`\chi^2` improvement to stop at
``lm_gtol`` (1e-8)               projected-gradient tolerance
``lm_jacobian_mode`` ("fd")      ``"fd"``, ``"columnwise"``, ``"batched"`` or
                                 ``"auto"`` (chosen from the memory available)
``lm_fd_step`` (1e-6)            relative finite-difference step
``scale_covar`` (True)           scale the covariance by :math:`\chi^2_\nu`
===============================  =============================================

When sampling follows and ``output_dir`` is set, the result of this phase is
saved as ``<medium_name>_local_result.json`` before sampling starts, so a
crash during sampling does not lose it (:ref:`resuming-a-chain`).
