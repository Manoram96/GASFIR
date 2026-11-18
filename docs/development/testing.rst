Testing
=======

Running the Test Suite
----------------------

Run the fast tests, which is what CI runs on every merge request::

    pytest -m "not slow"

Run all tests, including the slow ones::

    pytest

With coverage report::

    pytest -m "not slow" --cov --cov-report=term-missing

Run a specific file::

    pytest tests/test_pulses.py -v

Tests that take more than a few seconds are marked ``@pytest.mark.slow``.

On macOS the test that needs ``/dev/shm`` is skipped, and the test of the
error message without matplotlib is skipped whenever matplotlib is installed.

Test Structure
--------------

.. list-table::
   :header-rows: 1

   * - File
     - Contents
   * - ``test_infrastructure.py``
     - float64 and complex128 throughout, jit-compatibility, grid validation
   * - ``test_units.py``
     - unit conversions, as round trips and against published values
   * - ``test_normalization.py``
     - per-atom normalization of ``a0``; a supercell gives the same value
   * - ``test_parameter_sets.py``
     - the published parameter sets
   * - ``test_pulses.py``
     - pulse classes and the pump--probe setups (TIPTOE, NPS)
   * - ``test_polarization.py``
     - linear, in-plane and 3-D polarization agree where they should
   * - ``test_keldysh.py``
     - Keldysh rates: tunnelling and multiphoton limits, ADK exponent
   * - ``test_quasistatic.py``
     - quasi-static and monochromatic rates, ADK, Tong--Lin
   * - ``test_grids.py``
     - the time grid, its index arithmetic and the automatic ``dT``
   * - ``test_quadrature.py``
     - the oscillatory integrator against analytic results
   * - ``test_stark_consistency.py``
     - the kernel against closed-form quasi-static results at ``alpha_pol != 0``
   * - ``test_gradients.py``
     - derivatives are finite and match finite differences
   * - ``test_datasets.py``
     - building datasets from tables
   * - ``test_cma_restarts.py``, ``test_jacobian_modes.py``, ``test_bound_taper.py``
     - the global search, the local fit and the parameter bounds
   * - ``test_mcmc_convergence.py``, ``test_mcmc_progress.py``
     - MCMC stopping rule, progress output and chain checkpoints
   * - ``test_snap_jointly.py``, ``test_snap_start.py``
     - rounding the fitted parameters after sampling
   * - ``test_validation_report.py``, ``test_report_plots.py``, ``test_points_plot.py``
     - validation reports and figures
   * - ``test_resources_calibration.py``
     - the memory model used to size batches
   * - ``test_compilation_cache.py``
     - the optional compilation cache
   * - ``test_xla_loop_threshold.py``
     - the XLA setting that keeps compiled loops parallel under jax 0.12

Writing Tests
-------------

Test against analytic results, known limits and invariants rather than stored
reference output.  Seed every random test.  Note that ``cma`` treats
``cma_seed = 0`` as "seed from the clock", so use a non-zero seed.

CI Coverage
-----------

The GitLab CI pipeline runs the fast tests with coverage on every merge
request and on every push to ``main``, and fails below 70 % coverage.  On
``main`` it also runs them on Python 3.11 and 3.12, and runs the slow tests.
Coverage reports are published as CI artefacts.
