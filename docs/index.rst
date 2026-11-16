GASFIR
======

**General Approximator for Strong Field Ionization Rates** (Agarwal, Scrinzi &
Yakovlev, *Phys. Rev. A* **113**, L021101, 2026).

GASFIR computes sub-cycle ionization rates and total ionization probabilities for a
laser pulse in gases and solids by integrating an oscillatory kernel over a
two-dimensional grid of ionization moment ``t`` and excursion half-time ``T``.
Version 2.0 is built on JAX so the entire path is differentiable and vectorised,
allowing a fit or waveform retrieval to take exact derivatives, batch over pulses
or pump--probe delays, and run unchanged on a CPU or an accelerator.

Key capabilities
----------------

**Derivatives with respect to the pulse and medium.**
``dP/d(intensity, CEP, FWHM, delay)`` and ``dP/d(a0..a6, m_eff, alpha_pol)`` are
available by autodiff, which is what pulse characterisation, TIPTOE, and NPS
inversion need.

**One model for every polarization.** Linear (``n_pol=1``), in-plane
(``n_pol=2``), and full 3-D (``n_pol=3``) are the same bilinear-form code path,
with support for anisotropic inverse effective-mass and Stark polarizability
tensors (see :doc:`divergences`).

**Precomputed pump--probe, TIPTOE, and NPS.** :class:`~gasfir.PumpProbe`,
:class:`~gasfir.TIPTOE`, and :class:`~gasfir.NPS` precompute the shared grid and
field integrals across an entire delay scan with bandgap-aware Nyquist delay
sampling, evaluating differential ionization yields or orthogonal drift currents
in one vectorised pass.

**Validated and fast.** On the hydrogen TDSE benchmark set, v2.0 and v1.x agree in
:math:`\chi^2` to 3--4 significant figures across a 4x difference in grid
resolution.  The retrieval pipeline (CMA-ES, least squares, ensemble sampling) runs
end to end and is 2.87x faster per evaluation on CPU (and 444x faster on an A100
GPU than 1 CPU core).  :doc:`divergences` lists every deliberate mathematical and
numerical improvement over v1.x.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   user_guide/getting_started
   user_guide/pulses
   user_guide/parameters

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
   theory/coulomb

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   performance
   divergences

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
