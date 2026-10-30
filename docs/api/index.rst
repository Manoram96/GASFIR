API reference
=============

Generated from the docstrings in the source, so it cannot drift from the code.
Several modules document *measured* quantities -- memory cost per kernel element,
finite-difference error floors, per-phase timings -- and those numbers live beside
the code that produced them for exactly that reason.

The package is layered.  Reading in this order matches how a calculation flows:

``units``
   Atomic-unit and SI conversions.  Every input crosses this.

``atomic_data``
   NIST periodic-table ionization potentials, static polarizabilities, and target
   lookup coherent with ``parameter_sets``.

``normalization``
   Crystal unit cells (:class:`~gasfir.normalization.Cell`) and per-atom /
   per-cell / per-volume conversions for ``a0``.

``parameter_sets``
   Published parameter sets for atoms and solids, with per-atom ``a0`` and direct
   conversion to :class:`~gasfir.kernel.KernelParams`.

``pulses``
   Pulse envelopes (:class:`~gasfir.pulses.CosNPulse`,
   :class:`~gasfir.pulses.FlatTopPulse`,
   :class:`~gasfir.pulses.FlatFrequencyPulse` / :class:`~gasfir.pulses.SincPulse`,
   :class:`~gasfir.pulses.DataPulse`, :class:`~gasfir.pulses.SumOfPulses`),
   pump--probe setups (:class:`~gasfir.pulses.PumpProbe`,
   :class:`~gasfir.pulses.TIPTOE`, :class:`~gasfir.pulses.NPS`), and the field
   integrals precomputed from them.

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
   The static and quasi-static limits, and ADK / Tong--Lin.

``quadrature``
   The oscillatory integrator and differentiable Simpson rules.

.. toctree::
   :maxdepth: 1

   units
   atomic_data
   normalization
   parameter_sets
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
