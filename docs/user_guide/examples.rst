Examples Overview
=================

Worked examples are collected in the :doc:`/examples/basic_usage`,
:doc:`/examples/advanced_usage`, :doc:`/examples/parameter_fitting`, and
:doc:`/examples/performance_optimization` pages.

A minimal end-to-end example::

    from gasfir import (
        create_pulse,
        get_parameters,
        get_diabatic_ionization_probability,
        get_quasi_static_rate_for_field,
    )
    import numpy as np

    laser = create_pulse(800, 1e14, 0, 30)
    params = get_parameters("He_Hacc5_QS")

    # Non-adiabatic probability
    prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
    print(f"P_NA = {prob:.4e}")

    # Quasi-static rate over a field range
    fields = np.linspace(0.01, 0.15, 100)
    rates = get_quasi_static_rate_for_field(fields, params)
