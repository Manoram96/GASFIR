API reference
=============

Generated from the docstrings in the source.  :doc:`toplevel` lists the
names that can be imported from ``gasfir`` directly.

The modules, roughly from the inputs of a calculation to fitting:

:doc:`units`
   Conversions between atomic units and laboratory units (nm, W/cm², fs).

:doc:`atomic_data`
   Ionization potentials from the NIST tables and static polarizabilities.
   :func:`~gasfir.atomic_data.get_ionization_potential` also accepts the names
   of the published parameter sets and returns their stored ``E_g``.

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
   Reading a table of pulses and yields into pulses and targets
   (:func:`~gasfir.datasets.load_yields`, :func:`~gasfir.datasets.build_dataset`).

:doc:`retrieval`
   Fitting (:func:`~gasfir.retrieval.fit`): CMA-ES, least squares and MCMC
   sampling, validation on held-out pulses, and the report (corner and trace
   plots, error map, LaTeX summary).

:doc:`resources`
   Detecting devices, cores and memory, and choosing how many pulses to
   evaluate at once (:doc:`../examples/performance`).

:doc:`keldysh`
   Keldysh theory and the GASFIR rate for a monochromatic field
   (:doc:`../theory/keldysh`).

:doc:`quasistatic`
   The static and quasi-static limits, and ADK / Tong--Lin.

:doc:`quadrature`
   An integrator for oscillatory integrands (:func:`~gasfir.quadrature.integrate_oscillating`) and differentiable Simpson rules.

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
