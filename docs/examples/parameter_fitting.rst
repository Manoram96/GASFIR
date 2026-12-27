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

``table`` is a pandas DataFrame of pulses and measured yields, as in
:doc:`basic_usage`.

.. code-block:: python

   import jax
   from gasfir import KernelParams, ionization_probability_batch
   from gasfir.datasets import build_dataset
   from gasfir.retrieval import Parameters, RetrievalConfig, retrieve

   ds = build_dataset(table, dt=2.0, dT="auto")

   @jax.jit
   def residual(values):
       p = KernelParams(E_g=0.5, **{k: v for k, v in values.items() if k != "E_g"})
       model = ionization_probability_batch(ds.fields, ds.grid, p,
                                           chunk_size="auto")
       return (model - ds.target) / ds.sigma

   params = Parameters()
   params.add("a1", 3.5, vary=False)
   params.add("a4", -0.5, vary=False)
   params.add("a0", 6.5, vary=True, min=0.1, max=1e4)
   params.add("a2", 3.4, vary=True, min=-5.0, max=20.0)
   params.add("a3", 3.2, vary=True, min=-5.0, max=20.0)

   result = retrieve(residual, params,
                     RetrievalConfig(medium_name="H", verbose=True,
                                     max_grid_elements=ds.grid.n_T * ds.grid.n_t),
                     phases="global,local,mcmc")

This fits a probability, as for an atom.  Solid data are fitted to the
electron density per atom, :math:`n_e = \int \Gamma\,\mathrm{d}t`, with ``a0``
and the target both per atom.  The residual builds a bare ``KernelParams``,
which carries no cell, so for a solid pass ``return_electron_density=True`` to
``ionization_probability_batch``.

``a1`` and ``a4`` are held fixed above, as they are in the published parameter
sets, because that keeps the problem well conditioned.  Freeing them gives a
better fit, but ``a4`` and :math:`\log a_0` then trade off almost perfectly
against each other, so ``a0`` can no longer be quoted on its own.  See
:doc:`../user_guide/parameters` for what each parameter does.

``max_grid_elements`` lets the planner make a memory-based decision instead of a
conservative guess -- it cannot see inside an opaque ``residual``.

Fitting on a log scale
----------------------

``a0`` is a pure amplitude spanning decades.  CMA-ES normalises to the unit cube,
so ``a0 = 100`` inside the linear ``[0.1, 1e4]`` box above sits at 0.01, and most
of the initial population clips against the wall -- the wide box is decorative
rather than free.  Fit :math:`\log_{10} a_0` over the same range instead, and
convert back inside the residual:

.. code-block:: python

   @jax.jit
   def residual(values):
       values = dict(values)
       values["a0"] = 10.0 ** values.pop("log10_a0")
       p = KernelParams(E_g=0.5, **{k: v for k, v in values.items() if k != "E_g"})
       model = ionization_probability_batch(ds.fields, ds.grid, p,
                                           chunk_size="auto")
       return (model - ds.target) / ds.sigma

   params = Parameters()
   params.add("a1", 3.5, vary=False)
   params.add("a4", -0.5, vary=False)
   params.add("log10_a0", 0.8, vary=True, min=-1.0, max=4.0)
   params.add("a2", 3.4, vary=True, min=-5.0, max=20.0)
   params.add("a3", 3.2, vary=True, min=-5.0, max=20.0)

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

Resuming a chain
----------------

With ``output_dir`` set, the local optimum is saved before sampling starts, and
the chain is checkpointed while it runs.  A run that crashed, or stopped before
the chain converged, can pick up from both:

.. code-block:: python

   from gasfir.retrieval import load_result

   start = load_result("fit_H/H_local_result.json").params

   config = RetrievalConfig(medium_name="H", output_dir="fit_H",
                            mcmc_resume=True)
   result = retrieve(residual, start, config, phases="local,mcmc")

Keep ``local`` in the phases.  Starting from the optimum it converges in a few
steps, and the sampler needs the scale it computes: the noise is widened by
:math:`\sqrt{\chi^2_\nu}` when ``scale_covar`` is on, and without that step the
continued chain would sample a different posterior from the one it started.
Resuming needs the HDF5 chain writer (``h5py``, in the ``inference`` extra); the
``.npz`` fallback checkpoints but cannot resume.

Re-scoring a stored fit
-----------------------

The optimum is saved, so asking a new question of it does not mean refitting:

.. code-block:: bash

   # re-score a stored fit against a changed held-out set
   python benchmarks/scan_retrieval.py --medium H --validate-only
