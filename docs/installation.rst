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

The core package needs only:

* ``jax >= 0.4.35, < 0.12.1``.  Each new jax release, patch releases included,
  is tested before the upper limit moves.  jax 0.12.1 and 0.12.2 run GASFIR
  about twice as slowly as 0.12.0.1, so they are left out.
* ``numpy >= 1.26.4, < 3``

When imported, GASFIR adds XLA's fast-math flags to ``XLA_FLAGS``
(``GASFIR_NO_FAST_MATH=1`` turns this off).  Under jax 0.12 it also sets one
XLA option without which compiled loops run on a single CPU core, making
pump--probe scans, fits and MCMC about 5 times slower on a CPU
(:doc:`examples/performance`).

The optional extras:

``inference``
   ``cma``, ``h5py``, ``psutil``, and ``pandas`` -- required by the three-phase
   retrieval pipeline, HDF5 chain checkpointing, and dataset table builders.

``plots``
   ``matplotlib`` and ``corner`` -- needed only for the corner plot, the trace
   plot and the error map.  Without them the fit still runs and still writes
   its LaTeX summary; the plot functions raise an :exc:`ImportError` naming
   what to install.

``retrieval``
   Convenience bundle installing both ``inference`` and ``plots``
   (``pip install "gasfir[retrieval]"``).

``dev``
   ``gasfir[inference,plots]`` plus ``pytest``, ``pytest-cov``, ``black``,
   ``isort``, ``flake8``, ``mypy``, ``pre-commit``, and ``scipy``.  The tests use
   ``scipy`` as a reference for the quadrature.  The package uses it, when
   installed, for the ANOVA p-value (NaN without it) and for cubic
   interpolation in the error map (linear without it).

``docs``
   Sphinx, ``sphinx-rtd-theme``, ``sphinx-copybutton``, and ``myst-parser``.

Float64 is required
-------------------

The kernel takes differences of large cumulative field integrals and divides
them by small excursion times :math:`T`, which loses all precision in float32.
GASFIR sets ``jax_enable_x64`` on import.

.. warning::

   Do not install ``jax-metal`` on Apple silicon.  It has no float64, so the
   results are wrong without any warning.  On Apple silicon GASFIR runs on the
   CPU, where one pulse already uses every core.

On a CUDA node, install ``jax[cuda12]``.  The GPU needs full-rate float64, as
on the NVIDIA A100 or H100; most consumer GPUs compute float64 much more
slowly.

Verifying the install
---------------------

Print the version, and the devices, cores and memory budget GASFIR detects:

.. code-block:: bash

   python -c "import gasfir; print(gasfir.__version__); print(gasfir.detect().describe())"

.. code-block:: text

   2.1.0
   cpu: 1 device(s) x 1 process(es), 10 cores, 3.9 GB budget (psutil available memory)

On a cluster, check the memory budget: it sets how many pulses are evaluated
at once (:ref:`calibration`).

If you installed from source with ``[dev]``, run the test suite:

.. code-block:: bash

   pytest -m "not slow"
