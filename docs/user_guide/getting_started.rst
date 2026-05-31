Getting Started
===============

Installation
------------

Install GASFIR from PyPI::

    pip install gasfir

For development (includes testing and linting tools)::

    pip install gasfir[dev]

For building documentation::

    pip install gasfir[docs]

Basic Workflow
--------------

Every GASFIR calculation follows three steps:

1. **Create a laser pulse** with :func:`gasfir.create_pulse`.
2. **Load or build a parameter dict** with :func:`gasfir.get_parameters`.
3. **Compute the ionization observable** (rate, probability, etc.).

.. code-block:: python

    from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

    # 800 nm, 1e14 W/cm², CEP = 0, 30 optical cycles
    laser = create_pulse(800, 1e14, 0, 30)

    params = get_parameters("Hydrogen_SFA")
    prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
    print(f"Ionization probability: {prob:.6f}")

Available Parameter Sets
------------------------

List all built-in parameter sets::

    from gasfir import get_parameters
    print(get_parameters())  # returns a list of names

See :doc:`parameters` for a full table and description of each set.
