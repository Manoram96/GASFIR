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
Version 2.0 is built on JAX so the entire computation is end-to-end differentiable
and vectorized, allowing a fit or waveform retrieval to take exact derivatives,
batch over pulses or pump--probe delays, and run unchanged on CPUs and GPUs.

Key capabilities
----------------

**Derivatives with respect to the pulse and medium.**
``dP/d(intensity, CEP, FWHM, delay)`` and ``dP/d(a0..a6, m_eff, alpha_pol)`` are
available via automatic differentiation for pulse characterization, TIPTOE, and NPS
inversion.

**One model for every polarization.** Linear (``n_pol=1``), in-plane
(``n_pol=2``), and full 3-D (``n_pol=3``) are the same bilinear-form code path,
with support for anisotropic inverse effective-mass and Stark polarizability
tensors.

**Precomputed pump--probe, TIPTOE, and NPS.** :class:`~gasfir.pulses.PumpProbe`,
:class:`~gasfir.pulses.TIPTOE`, and :class:`~gasfir.pulses.NPS` precompute the shared grid and
field integrals across an entire delay scan with bandgap-aware Nyquist delay
sampling, evaluating differential ionization yields or orthogonal drift currents
in vectorized, memory-budgeted batches.

**Parameter retrieval and validation.** The three-phase retrieval pipeline
(CMA-ES global search, Levenberg--Marquardt local polish, and Goodman--Weare
ensemble MCMC) runs end to end with stratified validation reporting.  On the
same grid it evaluates about 1.5x faster than GASFIR v1.x on CPU
(``benchmarks/RESULTS_v1_speedup.md``), and an NVIDIA A100 GPU runs a 100-pulse
batch 444x faster than a single CPU core (``benchmarks/RESULTS_raven.md``).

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
