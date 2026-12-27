Installation
============

GASFIR requires Python 3.11 or newer.

From PyPI (``pip``)
-------------------

Core package (ionization rates and probabilities, pulse shapes, pump--probe /
TIPTOE / NPS, published parameter sets, and atomic database):

.. code-block:: bash

   pip install gasfir

With parameter fitting, MCMC sampling, and diagnostic plots:

.. code-block:: bash

   pip install "gasfir[retrieval]"

On an NVIDIA GPU node (CUDA 12):

.. code-block:: bash

   pip install "gasfir[retrieval]" "jax[cuda12]"

From the Git repository (source / development)
----------------------------------------------

Clone the repository and install in editable mode into an existing Python >= 3.11
environment:

.. code-block:: bash

   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir
   pip install -e ".[dev,docs]"

Or create a dedicated Conda environment from ``environment.yml`` first:

.. code-block:: bash

   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir
   conda env create -f environment.yml
   conda activate gasfir
   pip install -e ".[dev,docs]"

Dependencies and optional extras
--------------------------------

**Core** (installed automatically with ``pip install gasfir``):

* ``jax >= 0.4.35, < 0.13``.  Each new jax minor version is checked before the
  upper limit moves.  Under jax 0.12, gasfir sets one XLA option when it is
  imported, without which compiled loops run on a single CPU core and
  pump--probe scans, batch fits and MCMC are about 5x slower on a CPU (see
  :doc:`examples/performance`).
* ``numpy >= 1.26.4, < 3``

**Optional extras**:

``inference``
   ``cma``, ``h5py``, ``psutil``, and ``pandas`` -- required by the three-phase
   retrieval pipeline, HDF5 chain checkpointing, and dataset table builders.

``plots``
   ``matplotlib`` and ``corner`` -- required only for corner plots, walker trace
   plots, and validation heatmaps.  Without them the retrieval still runs and still
   writes its LaTeX tables; the plot helpers raise an :exc:`ImportError` naming
   what to install.

``retrieval``
   Convenience bundle installing both ``inference`` and ``plots``
   (``pip install "gasfir[retrieval]"``).

``dev``
   ``gasfir[inference,plots]`` plus ``pytest``, ``pytest-cov``, ``black``,
   ``isort``, ``flake8``, ``mypy``, ``pre-commit``, and ``scipy``.  The tests use
   ``scipy`` as a reference for the quadrature.  The package imports it only
   for the p-value of the validation ANOVA, which is NaN without it.

``docs``
   Sphinx, ``sphinx-rtd-theme``, ``sphinx-copybutton``, and ``myst-parser``.

Float64 is required
-------------------

The kernel integrates an oscillatory phase whose real part can span fourteen
orders of magnitude before cancelling.  Float32 does not survive that.  The
package sets ``jax_enable_x64`` on import.

.. warning::

   Do **not** install ``jax-metal`` on Apple silicon.  It cannot do float64, so
   the model silently computes noise.  Apple-silicon laptops run CPU-only, which
   is fine -- one pulse on a 1M-element grid already saturates every core.

For a CUDA node, install ``jax[cuda12]`` (and ensure the GPU has full-rate
float64 throughput, e.g. NVIDIA A100 / H100).

Verifying the install
---------------------

Verify the core package and inspect the hardware execution plan:

.. code-block:: bash

   python -c "import gasfir; print(gasfir.__version__); print(gasfir.detect().describe())"

The second line prints what the execution planner detects on the machine --
devices, cores, and the memory budget it will plan against:

.. code-block:: text

   cpu: 1 device(s) x 1 process(es), 10 cores, 3.9 GB budget (psutil available memory)

On a cluster that line is worth reading before submitting anything, because the
memory figure drives every batching decision.  See :doc:`user_guide/retrieval`
and :ref:`calibration`.

If you installed from source with ``[dev]``, run the test suite:

.. code-block:: bash

   pytest tests/ -m "not slow" -q
