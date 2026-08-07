GASFIR-JAX
==========

Differentiable strong-field ionization rates: a JAX rewrite of `GASFIR
<https://gitlab.mpcdf.mpg.de/gaf/gasfir>`_ (Agarwal, Scrinzi & Yakovlev, *Phys.
Rev. A* **113**, L021101, 2026).

The model computes an ionization probability for a laser pulse by integrating an
oscillatory kernel over a two-dimensional grid of ionization moment ``t`` and
excursion half-time ``T``.  This rewrite makes that whole path differentiable
and vectorised, so a fit can take exact derivatives, batch over pulses, and run
unchanged on a CPU or an accelerator.

What it is for
--------------

Two things legacy GASFIR cannot do:

**Derivatives with respect to the pulse.** ``dP/d(intensity, CEP, FWHM, delay)``
is available by autodiff, which is what pulse characterisation and TIPTOE
inversion need.  Legacy has no way to express it.

**One model for every polarization.** Linear, in-plane and full 3-D are the same
code path with ``n_pol`` set differently, rather than two source files that had
drifted apart (see :doc:`divergences`).

Where it stands
---------------

The kernel path is validated against legacy: on the hydrogen TDSE set, legacy's
own numba implementation and this port agree in :math:`\chi^2` to 3-4 significant
figures across a 4x difference in grid resolution.  The retrieval pipeline
(CMA-ES, least squares, ensemble sampling) runs end to end and is 2.87x faster
per evaluation than legacy.

Not everything is ported.  :doc:`divergences` lists every deliberate difference,
including three places where legacy contradicted itself and this port had to pick
a side.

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
