API reference
=============

Generated from the docstrings in the source.  :doc:`toplevel` lists the
names that can be imported from ``gasfir`` directly.

The package is layered.  Reading in this order matches how a calculation flows:

:doc:`units`
   Atomic-unit and SI conversions.  Every input crosses this.

:doc:`atomic_data`
   NIST periodic-table ionization potentials, static polarizabilities, and target
   lookup coherent with ``parameter_sets``.

:doc:`normalization`
   Crystal unit cells (:class:`~gasfir.normalization.Cell`) and per-atom /
   per-cell / per-volume conversions for ``a0``.

:doc:`parameter_sets`
   Published parameter sets for atoms and solids, with per-atom ``a0`` and direct
   conversion to :class:`~gasfir.kernel.KernelParams`.

:doc:`pulses`
   Pulse envelopes (:class:`~gasfir.pulses.CosNPulse`,
   :class:`~gasfir.pulses.FlatTopPulse`,
   :class:`~gasfir.pulses.FlatFrequencyPulse` / :class:`~gasfir.pulses.SincPulse`,
   :class:`~gasfir.pulses.DataPulse`, :class:`~gasfir.pulses.SumOfPulses`),
   pump--probe setups (:class:`~gasfir.pulses.PumpProbe`,
   :class:`~gasfir.pulses.TIPTOE`, :class:`~gasfir.pulses.NPS`), and the field
   integrals precomputed from them.

:doc:`grids`
   The ``(T, t)`` grid, its index arithmetic, and how ``dT`` is chosen.

:doc:`kernel`
   The GASFIR integrand itself.

:doc:`observables`
   Kernel to rate to probability, batched over pulses.

:doc:`datasets`
   A table of pulses to a ready-to-fit ``Dataset``.

:doc:`retrieval`
   CMA-ES, least squares, sampling, and the reporting built on them.

:doc:`resources`
   How wide to batch, and on which axis.

:doc:`keldysh`
   Keldysh theory and the GASFIR generalisation of it.

:doc:`quasistatic`
   The static and quasi-static limits, and ADK / Tong--Lin.

:doc:`quadrature`
   The oscillatory integrator and differentiable Simpson rules.

.. toctree::
   :maxdepth: 1

   toplevel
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
