Sampling (MCMC)
===============

The third phase, ``"mcmc"`` in ``phases=``, gives the uncertainties.  It is run
by :func:`~gasfir.retrieval.run_mcmc`.  It explores the parameter values that
fit the data about as well as the optimum, and reports their spread and
correlations.  After it, the reported values are the posterior medians and the
error bars their widths.

How it works
------------

The sampler is Goodman and Weare's affine-invariant ensemble sampler, the
algorithm of the ``emcee`` package, written in JAX.  An ensemble of walkers,
``max(32, 4 n)`` for ``n`` free parameters, starts in a small cloud around the
least-squares optimum, shaped by its covariance.  At each step every walker
proposes a move along the line to another walker and accepts it with the
usual Metropolis probability.  Because the moves follow the spread of the
ensemble itself, the sampler adapts to correlated and badly scaled parameters
without tuning.

It uses no gradients, on purpose.  A gradient of this objective costs about
32 residual evaluations (``benchmarks/RESULTS_argon_step1.md`` in the source
repository), so a gradient-based sampler such as NUTS would spend about 1000
evaluations on one 32-step trajectory, as much as 30 steps of 32 walkers.
Walkers are evaluated in batches of ``mcmc_walker_chunk``: one at a time on a
CPU, where a single evaluation already uses every core, and more on a GPU.

What it produces, and what each output is for:

* Error bars: ``result.params[k].stderr`` is filled from the posterior
  width.  The likelihood is scaled so that the Laplace step and the sampler
  describe the *same* posterior; without that, the two phases report error
  bars differing by :math:`\sqrt{\chi^2_\nu}`.
* Correlations: :func:`~gasfir.retrieval.generate_publication_corner` draws
  the corner plot of the chain, with the adopted values and the correlation
  matrix beside it.  Degenerate parameter pairs, parameters limited by their
  bounds rather than by the data, and an optimum on a ridge show up in its
  2-D marginals, not in 1-D error bars.
* Burn-in: :func:`~gasfir.retrieval.generate_trace_plot` draws the walkers
  against step index.  :func:`~gasfir.retrieval.fit` writes both plots and a
  LaTeX summary to ``output_dir`` (:ref:`fit-outputs`); after
  :func:`~gasfir.retrieval.retrieve`, call
  :func:`~gasfir.retrieval.write_fit_report` on the result.
* Convergence: the integrated autocorrelation
  time :math:`\tau` is estimated per parameter; the chain is extended in
  segments until it is at least :math:`50\tau` long with :math:`\tau` stable
  to 5% (``mcmc_n_tau``, ``mcmc_tau_rtol``, up to ``mcmc_max_segments``), and
  burn-in and thinning are then taken from :math:`\tau` rather than from fixed
  fractions.  A chain that fails to converge warns and says to resume.
* Checkpointing: when ``output_dir`` is set, the chain is written to
  ``chain_<medium_name>.h5`` every 25 steps (``.npz`` if h5py is not
  installed).  An interrupted run keeps its chain; ``mcmc_resume=True``
  continues an HDF5 chain (an ``.npz`` chain cannot be resumed), and
  :func:`~gasfir.retrieval.post_process_mcmc` re-slices burn-in and thinning
  afterwards without re-sampling.
* Rounding to tidy values (optional, ``snap_values=True``):  Each
  parameter is rounded inside its uncertainty *given the ones already
  rounded*, and the rest are re-fitted to follow
  (:func:`~gasfir.retrieval.snap_jointly`).  Rounding starts from the best
  point found -- the optimum sampling started from, or the chain's
  highest-posterior sample, whichever has the lower :math:`\chi^2` -- and not
  from the posterior medians: on a correlated ridge the medians can lie well
  off the best fit.  If the rounding costs too much :math:`\chi^2`, nothing
  is rounded and the medians are reported.

The boxes and the sampler
-------------------------

By default the sampler ignores the boxes (``mcmc_unbounded=True``).  To a
sampler a bound is a prior: a hard edge says the value is impossible beyond
it, which cuts the posterior and makes the error bar too small.  The boxes
guide the global search and the least-squares fit; the sampler then explores
whatever the data allow around their optimum.  Evaluations that give no
finite result are still rejected.  ``mcmc_unbounded=False`` keeps the walkers
inside the boxes.

Settings
--------

===============================  =============================================
field                            effect
===============================  =============================================
``mcmc_nwalkers`` (None)         walkers; ``None`` gives ``max(32, 4 n)``
``mcmc_nsteps`` (3000)           steps per segment
``mcmc_extend_chain`` (True)     add segments until converged; ``False`` runs
                                 exactly ``mcmc_nsteps``
``mcmc_n_tau`` (50)              converged when the chain is this many
                                 autocorrelation times long ...
``mcmc_tau_rtol`` (0.05)         ... and the time changes by less than this
``mcmc_max_segments`` (8)        segment limit
``mcmc_seed`` (0)                seed of the sampler
``mcmc_resume`` (False)          continue the chain in ``output_dir``
``mcmc_unbounded`` (True)        sample outside the boxes
``snap_values`` (False)          round the reported values (see above)
===============================  =============================================

.. _resuming-a-chain:

Resuming a chain
----------------


With ``output_dir`` set, the least-squares optimum is saved before sampling
starts, and the chain is checkpointed while it runs.  A run that crashed, or
stopped before the chain converged, can pick up from both:

.. code-block:: python

   from gasfir.retrieval import RetrievalConfig, fit, load_result

   best = load_result("fit_H/H_diabatic_local_result.json").params
   config = RetrievalConfig(output_dir="fit_H", mcmc_resume=True, verbose=True)
   result = fit(pulses, Y, "H_diabatic", config=config,
                start={k: p.value for k, p in best.items()},
                phases="local,mcmc")

Keep ``local`` in the phases.  Starting from the optimum it converges in a few
steps, and the sampler needs the scale it computes: the noise is widened by
:math:`\sqrt{\chi^2_\nu}` when ``scale_covar`` is on, and without that step the
continued chain would sample a different posterior from the one it started.
Resuming needs the HDF5 chain writer (``h5py``, in the ``inference`` extra); the
``.npz`` fallback checkpoints but cannot resume.
