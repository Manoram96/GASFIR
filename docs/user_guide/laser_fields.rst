Laser Fields
============

GASFIR represents laser pulses as objects derived from the abstract base class
:class:`gasfir.Pulse`. Two concrete implementations are provided:

* :class:`gasfir.CosNPulse` — linearly polarized cos\ :sup:`N` envelope pulse.
* :class:`gasfir.EllipticalCosNPulse` — elliptically polarized cos\ :sup:`N` envelope pulse.

Creating a Pulse
----------------

The convenience factory :func:`gasfir.create_pulse` is the recommended entry point::

    from gasfir import create_pulse

    # create_pulse(wavelength_nm, intensity_W_per_cm2, CEP_rad, duration_optical_cycles)
    laser = create_pulse(800, 1e14, 0, 30)

Constructing Directly
---------------------

For full control over pulse parameters use the class constructors directly::

    from gasfir import CosNPulse, AtomicUnits

    laser = CosNPulse(
        wavelength_nm=800,
        intensity=1e14,
        cep=0.0,
        n_cycles=30,
        N=2,       # power of the cos envelope
    )

Accessing Field Properties
--------------------------

All :class:`~gasfir.Pulse` objects expose cached accessors::

    import numpy as np

    t = laser.get_tgrid(dt=0.25)          # time grid in atomic units
    E = laser.get_electric_field(t)        # electric field
    A = laser.get_vector_potential(t)      # vector potential

Results are cached internally by grid hash, so repeated calls with the same
grid are free.

Units
-----

All internal quantities are in **atomic units** unless stated otherwise.
Use the :class:`gasfir.AtomicUnits` class for unit conversions::

    from gasfir import AtomicUnits

    t_fs = t * AtomicUnits.fs          # convert from a.u. to femtoseconds
    E_SI = E * AtomicUnits.Volts_per_meter  # convert to V/m
