Fitting parameters
==================

End to end
----------

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H \
       --calibrate --cma-evals 600 \
       --phases global,local,mcmc --mcmc-steps 400 --val-buckets 32

That runs the whole pipeline and writes everything to
``benchmarks/validation_H/``: the corner plot, the walker traces, the chain, the
cross-tables in text and LaTeX, and a compilable report.

Doing it by hand
----------------

.. code-block:: python

   import jax, jax.numpy as jnp
   from gasfir_jax import KernelParams, ionization_probability_batch
   from gasfir_jax.datasets import build_dataset
   from gasfir_jax.retrieval import Parameters, RetrievalConfig, retrieve

   ds = build_dataset(table, dt=2.0, dT="auto")

   @jax.jit
   def residual(values):
       p = KernelParams(E_g=0.5, **{k: v for k, v in values.items() if k != "E_g"})
       model = ionization_probability_batch(ds.fields, ds.grid, p,
                                           chunk_size="auto")
       return (model - ds.target) / ds.sigma

   params = Parameters()
   params.add("a5", 1.0, vary=False)
   params.add("a6", 1.0, vary=False)
   params.add("a0", 6.5, vary=True, min=1e-6, max=100.0)
   params.add("a2", 3.4, vary=True, min=-5.0, max=20.0)
   params.add("a3", 3.2, vary=True, min=-5.0, max=20.0)

   result = retrieve(residual, params,
                     RetrievalConfig(medium_name="H", verbose=True,
                                     max_grid_elements=ds.grid.n_T * ds.grid.n_t),
                     phases="global,local,mcmc")

Note ``a1`` and ``a4`` held fixed above.  That is legacy's choice, and it is the
well-conditioned problem: freeing them gives a better fit but introduces the
:math:`\log a_0`-:math:`a_4` degeneracy at correlation 0.98, after which ``a0``
alone means nothing (see :doc:`../user_guide/parameters`).

``max_grid_elements`` lets the planner make a memory-based decision instead of a
conservative guess -- it cannot see inside an opaque ``residual``.

Fitting on a log scale
----------------------

``a0`` is a pure amplitude spanning decades.  CMA-ES normalises to the unit cube,
so ``a0 = 100`` inside a linear ``[1e-6, 1e4]`` box sits at 0.01, and most of the
initial population clips against the wall -- the wide box is decorative rather
than free.  Fit :math:`\log_{10} a_0` instead and convert back:

.. code-block:: python

   params.add("log10_a0", 0.8, vary=True, min=-6.0, max=2.0)
   # inside the residual:  a0 = 10.0 ** values["log10_a0"]

Error bars convert as :math:`\sigma_{a_0} = a_0 \ln 10 \; \sigma_{\log_{10}a_0}`.

Reading the result
------------------

.. code-block:: python

   print(result.chisqr, result.redchi)
   for k in result.var_names:
       p = result.params[k]
       print(f"{k:10s} {p.value:12.6g} +/- {p.stderr:.4g}")

   # the correlations matter more than the widths
   import numpy as np
   sd = np.sqrt(np.diag(result.covar))
   print(result.covar / np.outer(sd, sd))

.. warning::

   A narrow error bar on a strongly correlated parameter describes a *valley*, not
   a point.  Check the correlation matrix before quoting any single value, and
   prefer the corner plot: it shows the degenerate directions directly, which a
   1-D scan holding the others fixed cannot.

Resuming, and re-scoring
------------------------

The chain is checkpointed, and the optimum is saved, so neither has to be
recomputed to ask a new question of it:

.. code-block:: bash

   # re-score a stored fit against a changed held-out set -- minutes, not hours
   python benchmarks/scan_retrieval.py --medium H --validate-only
