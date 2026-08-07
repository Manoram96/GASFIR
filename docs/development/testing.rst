Testing
=======

.. code-block:: bash

   pytest tests/ -q                       # 363 tests, ~35 s
   pytest tests/ -m "not slow"            # what CI gates on
   pytest tests/ --cov --cov-report=term-missing

Two tests skip by design on macOS: one needs ``/dev/shm``, and one asserts the
error message you get *without* matplotlib.

Where coverage stands
---------------------

74 % branch, 76 % line.  Per module, branch coverage:

=========================  ========
module                     coverage
=========================  ========
``units``                  100 %
``__init__``               100 %
``datasets``                97 %
``grids``                   95 %
``kernel``                  92 %
``quadrature``              86 %
``_compilation_cache``      78 %
``resources``               77 %
``retrieval``               72 %
``observables``             71 %
``pulses``                  63 %
``keldysh``                 56 %
``quasistatic``             50 %
=========================  ========

The three at the bottom are not neglect.  ``keldysh`` and ``quasistatic`` are
mostly asymptotic formulae that are exercised through a handful of limits rather
than line by line, and much of ``pulses`` is envelope shapes that no current
dataset uses.  ``retrieval`` at 72 % is the number to watch, since it is the
module that actually changes.

CI enforces a floor of 70 %, deliberately below the current figure: it is a
ratchet against regression, not a target.

For context, legacy's own suite is at 26%, with ``retrieval.py`` (847
statements), ``kernels_circ.py`` and ``josn_handler.py`` entirely untested.  The
gaps above are ours to justify, not a deficit against it.

How the suite is organised
--------------------------

By *concern*, not by module:

=================================  ====================================================
file                               what it pins
=================================  ====================================================
``test_units``                     every conversion, twice: round trip *and* a
                                   published value.  A round trip alone passes a
                                   pair of mutually consistent errors.
``test_keldysh``                   the tunnelling and multiphoton limits, the ADK
                                   exponent, and that the GASFIR closed form
                                   reduces to Keldysh at ``beta = 0``.
``test_grids``                     index arithmetic, the ``valid`` mask, lattice
                                   exactness, spectral ``dT``.
``test_quadrature``                the oscillatory integrator against analytic
                                   results.
``test_stark_consistency``         the grid kernel against closed-form
                                   quasi-static moments, at ``alpha_pol != 0``.
``test_polarization``              ``n_pol`` 1/2/3 agreeing where they must.
``test_gradients``                 that derivatives exist, are finite, and match
                                   central differences.
``test_datasets``                  table to ``Dataset``, and the sigma floor.
``test_jacobian_modes``            all three Jacobian modes against an analytic
                                   Jacobian; FD at a cliff and at a bound.
``test_bound_taper``               hard walls, soft tapers, and that the dial is
                                   a dial.
``test_mcmc_progress``             progress reporting and chain checkpointing,
                                   including that a crash still leaves a chain.
``test_validation_report``         metrics, cross-tabulation, both renderers.
``test_report_plots``              corner/trace/LaTeX, and a real ``pdflatex`` run.
``test_resources_calibration``     the memory model and cgroup detection.
``test_compilation_cache``         that the cache is off by default and bounded.
=================================  ====================================================

Two things the suite deliberately does not do
---------------------------------------------

**No golden reference data.**  It existed, did its job -- the port was verified
against legacy across five pulse configurations and five parameter sets -- and was
retired with its 229 MB.  It was reconfirmed independently afterwards: legacy's own
numba code on the hydrogen set agrees with this port to 3-4 significant figures in
:math:`\chi^2` across a 4x grid-resolution difference.

**No unseeded randomness.**  Every stochastic test pins its seed, and note that
``cma_seed = 0`` does **not** pin anything -- cma treats 0 as a time seed.  A test
using it failed one run in three, and because the failure moved around it was
bisected against unrelated changes twice before the traceback was read.

Writing a test that will still be useful
----------------------------------------

Prefer an assertion that would fail for the *right* reason.  Some examples from
this suite where the first attempt did not:

* comparing ``keldysh_f`` either side of its series/exact branch switch looked like
  a 2e-6 discontinuity, but that is ``df/dgamma`` times the probe step.  The seam
  is 6.7e-11.  Subtract the slope, then assert.
* a bilinear test residual made a one-sided difference *algebraically exact* at any
  step, so a huge ``h`` looked better than a small one and a step-size bug would
  have passed.  It needed a cubic term to have curvature at all.
* ``Grid.indices`` clips out-of-window entries rather than wrapping, so a
  bracketing identity holds only where ``valid`` -- which is the mask's whole
  purpose.
