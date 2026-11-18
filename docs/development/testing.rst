Testing
=======

.. code-block:: bash

   pytest tests/ -q                       # everything
   pytest tests/ -m "not slow"            # what CI gates on
   pytest tests/ --cov --cov-report=term-missing

Two tests skip by design on macOS: one needs ``/dev/shm``, and one asserts the
error message you get *without* matplotlib.

Coverage
--------

The last command above prints branch coverage per module.  CI fails below 70 %
overall: a floor against regression, not a target.  The modules that sit lowest
do so for a reason.  ``keldysh`` and ``quasistatic`` are mostly asymptotic
formulae, checked through a handful of limits rather than line by line, and
much of ``pulses`` is envelope shapes that no current dataset uses.
``retrieval`` is the module to watch, since it is the one that changes most.

How the suite is organised
--------------------------

By *concern*, not by module:

=================================  ====================================================
file                               what it pins
=================================  ====================================================
``test_infrastructure``            failures that are silent and look like physics,
                                   such as a float32 downgrade.
``test_units``                     every conversion, twice: round trip *and* a
                                   published value.  A round trip alone passes a
                                   pair of mutually consistent errors.
``test_normalization``             per-atom ``a0``, and that a supercell of the
                                   same material gives the same published value.
``test_parameter_sets``            the published sets, and that their ``a0`` values
                                   sit on one comparable scale.
``test_pulses``                    pulse classes, their diagnostics, and the
                                   pump--probe setups.
``test_polarization``              ``n_pol`` 1/2/3 agreeing where they must.
``test_keldysh``                   the tunnelling and multiphoton limits, the ADK
                                   exponent, and that the GASFIR closed form
                                   reduces to Keldysh at ``beta = 0``.
``test_quasistatic``               quasi-static and monochromatic rates, ADK and
                                   Tong--Lin.
``test_grids``                     index arithmetic, the ``valid`` mask, lattice
                                   exactness, spectral ``dT``.
``test_quadrature``                the oscillatory integrator against analytic
                                   results.
``test_stark_consistency``         the grid kernel against closed-form
                                   quasi-static moments, at ``alpha_pol != 0``.
``test_gradients``                 that derivatives exist, are finite, and match
                                   central differences.
``test_datasets``                  table to ``Dataset``, and the sigma floor.
``test_cma_restarts``              that restarts make a wide parameter box usable.
``test_jacobian_modes``            all three Jacobian modes against an analytic
                                   Jacobian; FD at a cliff and at a bound.
``test_bound_taper``               hard walls, soft tapers, and that a stricter
                                   taper really does hold the fit closer to the
                                   bound.
``test_mcmc_convergence``          that sampling continues until the chain is long
                                   enough by its autocorrelation time.
``test_mcmc_progress``             progress reporting and chain checkpointing,
                                   including that a crash still leaves a chain.
``test_snap_jointly``              rounding fitted values jointly, so the rounded
                                   point stays on a correlated ridge.
``test_snap_start``                that rounding after sampling starts from the
                                   best point, not from the posterior medians.
``test_validation_report``         metrics, cross-tabulation, both renderers.
``test_report_plots``              corner/trace/LaTeX, and a real ``pdflatex`` run.
``test_points_plot``               the data-and-fit figure for scans.
``test_resources_calibration``     the memory model and cgroup detection.
``test_compilation_cache``         that the cache is off by default and bounded.
``test_xla_loop_threshold``        the XLA small-loop threshold under jax 0.12, and
                                   that older jax and your own value are left alone.
=================================  ====================================================

Two things the suite deliberately does not do
---------------------------------------------

**No golden reference data.**  The port was first checked against v1 output
stored as reference files; those were retired once the property tests above
covered the same ground.  Frozen output can only say "the same as before", and
it goes stale the moment a convention changes on purpose.

**No unseeded randomness.**  Every stochastic test pins its seed.  Note that
``cma_seed = 0`` does **not** pin anything: cma treats 0 as "seed from the
clock", so use any non-zero seed.  ``retrieve`` warns when it sees 0.

Writing a test that will still be useful
----------------------------------------

Prefer an assertion that would fail for the *right* reason.  Some examples from
this suite where the first attempt did not:

* comparing ``keldysh_f`` either side of its series/exact branch switch shows a
  difference even with no seam, because the two probe points differ in
  ``gamma`` and ``f`` has a slope there.  Subtract the slope times the probe
  spacing, then assert.  Done that way, the test exposed wrong series
  coefficients whose seam had first been put down to rounding.
* a bilinear test residual made a one-sided difference *algebraically exact* at any
  step, so a huge ``h`` looked better than a small one and a step-size bug would
  have passed.  It needed a cubic term to have curvature at all.
* ``Grid.indices`` clips out-of-window entries rather than wrapping, so a
  bracketing identity holds only where ``valid`` -- which is the mask's whole
  purpose.
