Contributing
============

Setup
-----

.. code-block:: bash

   conda env create -f environment.yml && conda activate gasfir_jax
   pip install -e ".[dev,docs]"
   pre-commit install --hook-type pre-commit --hook-type pre-push

The hooks run ``black``, ``isort`` and ``flake8`` on commit, using the versions
pinned in ``[dev]``, so a clean local commit is guaranteed to pass the CI lint
stage.

The four checks
---------------

.. code-block:: bash

   black --check src tests benchmarks
   isort --check-only src tests benchmarks
   flake8 src tests benchmarks
   mypy

To fix formatting: ``black src tests benchmarks && isort src tests benchmarks``.
A failure there is a *formatting* problem, not a broken-code problem.

What CI runs
------------

``.gitlab-ci.yml`` in four stages: **lint** (the four checks above, on its own so
a formatting slip fails in seconds rather than after JAX installs), **test**
(``pytest -m "not slow"`` with a 70 % branch-coverage floor, a 3.11/3.12 matrix
and the slow tests on the default branch, plus ``bandit``), **build** (wheel,
``twine check``, and the docs under ``-W``), and **publish** (tag-gated, manual
for PyPI).

Two things worth knowing before you edit it:

* The docs are built with ``-W`` here *and* with ``fail_on_warning: true`` in
  ``.readthedocs.yaml``.  Keep the two in step, or a build that passes CI will
  still fail on Read the Docs.
* ``[dev]`` pulls in ``[inference]`` and ``[plots]`` so that the lazy-import
  branches -- ``cma``, ``h5py``, ``matplotlib``, ``corner`` -- actually execute
  in CI.  A test that skips is not a test, and the job asserts the imports
  succeed before running anything.

House style
-----------

**Comments say why, not what.**  The code already says what.  A comment earns its
place by recording a decision, a measurement, or a trap.

**Record the measurement.**  Several constants here exist because something was
measured -- ``lm_fd_step = 1e-6`` because a sweep put the error minimum there,
``BAKE_INDEX_MAX_ELEMENTS`` because index baking stops paying above it.  Put the
number in the docstring.  A constant with no stated basis cannot be revisited.

**Prefer a property to a reference.**  The equivalence suite against legacy was
retired once it had done its job: frozen data can only say "the same as before",
never "correct", and it goes stale the moment a convention deliberately changes.
Closed forms, known limits and invariants do not.

**Do not optimise without measuring.**  Two changes that looked certain -- a
sparse T-grid and a ``t``-blocking refactor -- were bit-exact, cut the element
count, and produced *zero* speedup, because cost tracks the *valid* elements and
the masked ones were already free. Measure in-process with before/after
baselines; cross-process wall clock on a drifting machine is unusable.

Adding a test
-------------

Fast and property-based by preference.  Analytic residuals run in milliseconds,
need no reference data, and can be run beside a live fit without competing for the
machine -- which matters, because a long run here is hours and anything else on
the box can OOM it.

Mark anything slower:

.. code-block:: python

   @pytest.mark.slow
   def test_full_pipeline():
       ...

Then ``pytest -m "not slow"`` stays the default loop, as it is in CI.
