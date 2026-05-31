Ionization Calculations
=======================

GASFIR provides three methods for computing strong-field ionization observables.
All methods accept a :class:`~gasfir.Pulse` object and a parameter dictionary.

Non-Adiabatic Ionization Probability
-------------------------------------

:func:`~gasfir.get_diabatic_ionization_probability` integrates the time-dependent
ionization rate over the full pulse envelope::

    from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

    laser = create_pulse(800, 1e14, 0, 30)
    params = get_parameters("Hydrogen_SFA")

    prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)

Time-Resolved Rate
------------------

:func:`~gasfir.get_diabatic_ionization_rate` returns the instantaneous ionization
rate on a user-supplied time grid::

    from gasfir import get_diabatic_ionization_rate
    import numpy as np

    t = laser.get_tgrid(dt=0.25)
    rate = get_diabatic_ionization_rate(t_grid=t, laser_field=laser, param_dict=params)

Quasi-Static Limit
------------------

For validation against tunnel-ionization benchmarks::

    from gasfir import get_quasi_static_rate_for_field
    import numpy as np

    fields = np.linspace(0.01, 0.2, 50)   # field amplitudes in atomic units
    qs_rate = get_quasi_static_rate_for_field(fields, params)

Batch Processing
----------------

When fitting to many pulses, pre-compute the expensive part once and reuse it::

    from gasfir import precompute_pulse_batch, get_diabatic_ionization_probability_vec

    pulses = [create_pulse(800, I, 0, 30) for I in intensities]
    precomputed = precompute_pulse_batch(pulses, dt=2, dT=0.5)
