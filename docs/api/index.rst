API reference
=============

Generated from the docstrings in the source, so it cannot drift from the code.
Several modules document *measured* quantities -- memory cost per kernel element,
finite-difference error floors, per-phase timings -- and those numbers live beside
the code that produced them for exactly that reason.

The package is layered.  Reading in this order matches how a calculation flows:

``units``
   Atomic-unit conversions.  Every input crosses this.

``pulses``
   A pulse, and the field integrals precomputed from it.

``grids``
   The ``(T, t)`` grid, its index arithmetic, and how ``dT`` is chosen.

``kernel``
   The GASFIR integrand itself.

``observables``
   Kernel to rate to probability, batched over pulses.

``datasets``
   A table of pulses to a ready-to-fit ``Dataset``.

``retrieval``
   CMA-ES, least squares, sampling, and the reporting built on them.

``resources``
   How wide to batch, and on which axis.

``keldysh``
   Keldysh theory and the GASFIR generalisation of it.

``quasistatic``
   The static and quasi-static limits, and ADK.

``quadrature``
   The oscillatory integrator.

.. toctree::
   :maxdepth: 1

   units
   pulses
   grids
   kernel
   observables
   datasets
   retrieval
   resources
   keldysh
   quasistatic
   quadrature
