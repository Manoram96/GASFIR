GASFIR
======

|pipeline| |coverage| |pypi| |python| |docs| |doi| |zenodo| |license|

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
   :alt: Paper DOI 10.1103/vxgm-kdtt
.. |zenodo| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.25691991.svg
   :target: https://doi.org/10.5281/zenodo.25691991
   :alt: Software DOI 10.5281/zenodo.25691991
.. |license| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
   :alt: MIT license

GASFIR generalizes the strong-field approximation to give sub-cycle, diabatic
ionization rates :math:`\Gamma(t)` for atoms, molecules and solids.  A medium
is described by a few parameters (:doc:`user_guide/parameters`), obtained by
fitting the model to ionization probabilities computed for known pulses, for
example by solving the time-dependent Schrödinger equation (TDSE) or by
time-dependent density-functional theory (TDDFT).  :doc:`theory/model` derives
the model.

The package includes the published parameter sets
(:ref:`list <published-parameter-sets>`), and you can fit your own to your
data or simulations (:doc:`user_guide/retrieval`).  A parameter set, combined
with a freely defined pulse (:doc:`user_guide/pulses`), lets you compare media
under identical fields (:doc:`examples/comparing_mediums`) and predict
experimental signals such as TIPTOE and NPS delay scans
(:doc:`examples/tiptoe`).

What GASFIR can do
------------------

* **Rates and probabilities.**  The sub-cycle rate :math:`\Gamma(t)` and the
  ionization probability of a pulse; for solids, the excited electron density
  per atom (:doc:`user_guide/getting_started`).
* **Pulses.**  Few-cycle :math:`\cos^N` pulses, flat-top and flat-spectrum
  (sinc) pulses, sampled or measured fields, and coherent sums such as
  two-colour fields (:doc:`user_guide/pulses`).
* **Polarization and crystals.**  Linear, elliptical, circular and
  three-dimensional fields, polarization along any crystal direction, and
  anisotropic effective-mass and polarizability tensors, all in one code path
  (:doc:`examples/polarization`).
* **Pump--probe.**  :class:`~gasfir.pulses.TIPTOE` and
  :class:`~gasfir.pulses.NPS` delay scans, with the delay step chosen from the
  pulse spectra (:doc:`examples/tiptoe`).
* **Derivatives.**  GASFIR is written in JAX, so ``jax.grad`` differentiates
  every result with respect to the pulse (intensity, CEP and, on a fixed grid,
  FWHM and delay), the medium parameters (``a0`` to ``a6``, ``m_eff``,
  ``alpha_pol``) and even the samples of a measured field
  (:doc:`examples/differentiation`).
* **Many pulses and media at once.**  Batches of pulses are evaluated in one
  call, on CPUs or GPUs (:doc:`examples/batching`,
  :doc:`examples/comparing_mediums`).
* **Fitting.**  :mod:`gasfir.retrieval` fits a parameter set to data in three
  phases: a CMA-ES global search, a Levenberg--Marquardt fit, and ensemble
  MCMC sampling for the uncertainties (:doc:`user_guide/retrieval`,
  :doc:`user_guide/validation`).
* **Connection to other theories.**  The reduction of GASFIR to Keldysh's
  exponent, its quasi-static and cycle-averaged limits, and how its Coulomb
  parameter ``a4`` relates to ADK (:doc:`theory/keldysh`).

Performance
-----------

On a MacBook Air (Apple M4), with ``H_diabatic`` and the default settings,
calls of :func:`~gasfir.observables.probability_from_pulse` in one session take:

==========================================================  ===========  ===========
pulse                                                       first call   repeat call
==========================================================  ===========  ===========
800 nm, 3 cycles, 1e14 W/cm² (the first call of a session)  0.67 s       --
the same pulse at another intensity or CEP                  115 ms       115 ms
400 nm, 2 cycles                                            0.75 s       14 ms
800 nm, 1 cycle (same duration as the 400 nm pulse)         14 ms        14 ms
1200 nm, 3 cycles                                           0.62 s       0.25 s
==========================================================  ===========  ===========

Most of a first call is spent compiling the kernel for the size of the grid.
A pulse that needs a grid of the same size, such as one that differs only in
intensity or CEP, reuses the compiled kernel; a longer or shorter pulse is
compiled once more.  A fit, which evaluates the same pulses many times, pays
the compilation once.

On the MPCDF Raven cluster, a batch of 100 two-cycle pulses (400--1200 nm,
argon) takes 49.2 s on one CPU core, 24.7 s on two, and 0.111 s on one NVIDIA
A100 GPU, 444 times faster than one core (``benchmarks/RESULTS_raven.md``).

Contents
--------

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
