Installation
============

.. code-block:: bash

   conda env create -f environment.yml
   conda activate gasfir_jax
   pip install -e ".[dev]"

Or, into an existing environment:

.. code-block:: bash

   pip install -e ".[dev,docs]"

Requirements
------------

Python 3.11 or newer, ``jax >= 0.4.35`` and ``numpy``.  The optional extras:

``dev``
   ``pytest``, ``pytest-cov``, ``black``, ``isort``, ``flake8``, ``mypy``, and
   ``scipy``.  scipy is a *test* dependency only -- it is the reference for the
   quadrature checks and is never imported by the package.

``docs``
   Sphinx and the theme used to build this site.

``inference``
   ``matplotlib`` and ``corner``, needed only for the corner and trace plots and
   the heatmaps.  Without them the retrieval still runs and still writes its
   LaTeX tables; the plot helpers raise an :class:`ImportError` naming what to
   install.

Float64 is required
-------------------

The kernel integrates an oscillatory phase whose real part can span fourteen
orders of magnitude before cancelling.  Float32 does not survive that.  The
package sets ``jax_enable_x64`` on import, and:

.. warning::

   Do **not** install ``jax-metal`` on Apple silicon.  It cannot do float64, so
   the model silently computes noise.  Apple-silicon laptops run CPU-only, which
   is fine -- one pulse on a 1M-element grid already saturates every core.

For a CUDA node, swap ``jax`` for ``jax[cuda12]`` in ``environment.yml``.

Verifying the install
---------------------

.. code-block:: bash

   pytest tests/ -q          # 262 tests, ~2 min
   python -c "import gasfir_jax; print(gasfir_jax.detect().describe())"

The second line prints what the execution planner believes about the machine --
devices, cores and the memory budget it will plan against:

.. code-block:: text

   cpu: 1 device(s) x 1 process(es), 10 cores, 3.9 GB budget (psutil available memory)

On a cluster that line is worth reading before submitting anything, because the
memory figure drives every batching decision.  See :doc:`user_guide/retrieval`
and :ref:`calibration`.
