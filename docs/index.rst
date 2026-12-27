GASFIR
======

|pipeline| |coverage| |pypi| |python| |docs| |doi| |license|

**General Approximator for Strong Field Ionization Rates** (Agarwal, Scrinzi &
Yakovlev, *Phys. Rev. A* **113**, L021101, 2026).

**Source code:** https://gitlab.mpcdf.mpg.de/gaf/gasfir

.. |pipeline| image:: https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/pipeline.svg
   :target: https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines
   :alt: Pipeline status
.. |coverage| image:: https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/coverage.svg
   :target: https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines
   :alt: Test coverage
.. |pypi| image:: https://img.shields.io/pypi/v/gasfir.svg
   :target: https://pypi.org/project/gasfir/
   :alt: PyPI version
.. |python| image:: https://img.shields.io/badge/python-3.11+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python 3.11+
.. |docs| image:: https://readthedocs.org/projects/gasfir/badge/?version=latest
   :target: https://gasfir.readthedocs.io/en/latest/
   :alt: Documentation status
.. |doi| image:: https://img.shields.io/badge/DOI-10.1103%2Fvxgm--kdtt-blue
   :target: https://doi.org/10.1103/vxgm-kdtt
   :alt: DOI 10.1103/vxgm-kdtt
.. |license| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
   :alt: MIT license

GASFIR computes sub-cycle ionization rates and total ionization probabilities for a
laser pulse in gases and solids by integrating an oscillatory kernel over a
two-dimensional grid of ionization moment :math:`t` and excursion half-time :math:`T`.
Version 2.0 is written in JAX, so results can be differentiated with respect to
the pulse (intensity, CEP, and, on a fixed grid, FWHM and delay) and to the
medium parameters (``a0`` to ``a6``, ``m_eff``, ``alpha_pol``), and the same
code runs on CPUs and GPUs.

Linear, elliptical and three-dimensional polarization share one code path,
which also handles anisotropic effective-mass and polarizability tensors.
:class:`~gasfir.pulses.TIPTOE` and :class:`~gasfir.pulses.NPS` compute
pump--probe delay scans.  :mod:`gasfir.retrieval` fits the medium parameters to
data in three phases: a CMA-ES global search, a Levenberg--Marquardt fit, and
ensemble MCMC sampling for the uncertainties.

On a CPU and on the same grid, an evaluation of the 51-pulse benchmark takes
1093 ms against 1652 ms in GASFIR 1.x.  The default ``dT`` is half that of 1.x,
so with default settings it takes 2254 ms
(``benchmarks/RESULTS_v1_speedup.md``).
An NVIDIA A100 GPU evaluates a 100-pulse batch 444 times faster than one CPU
core (``benchmarks/RESULTS_raven.md``).

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   user_guide/getting_started
   user_guide/pulses
   user_guide/parameters

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/differentiation
   examples/tiptoe
   examples/comparing_mediums
   examples/batching
   examples/polarization

.. toctree::
   :maxdepth: 2
   :caption: Fitting

   user_guide/retrieval
   user_guide/validation
   examples/basic_usage
   examples/parameter_fitting
   examples/performance

.. toctree::
   :maxdepth: 2
   :caption: Theory

   theory/model
   theory/keldysh

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index

.. toctree::
   :maxdepth: 2
   :caption: Development

   development/contributing
   development/testing
   development/releasing
   changelog

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
