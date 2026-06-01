gasfir — public API
===================

All symbols below are importable directly from ``gasfir``::

    from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters

Ionization calculations
-----------------------

.. autofunction:: gasfir.get_diabatic_ionization_probability

.. autofunction:: gasfir.get_diabatic_ionization_rate

.. autofunction:: gasfir.get_diabatic_ionization_probability_vec

.. autofunction:: gasfir.get_probability_quasi_static_limit

.. autofunction:: gasfir.get_rate_quasi_static_limit

.. autofunction:: gasfir.get_quasi_static_rate_for_field

.. autofunction:: gasfir.precompute_pulse_batch

Pulse creation
--------------

.. autofunction:: gasfir.create_pulse

.. autofunction:: gasfir.OptCyc_au

.. autofunction:: gasfir.ret_pulse_from_pandas_table

Parameters
----------

.. autofunction:: gasfir.get_parameters

.. autofunction:: gasfir.get_ionization_potential

Classes
-------

.. autoclass:: gasfir.Pulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.CosNPulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.DataPulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.TIPTOE
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.EllipticalCosNPulse
   :members:
   :undoc-members:
   :show-inheritance:

The :class:`gasfir.AtomicUnits` unit-conversion helper is documented on the
:doc:`utils` page.
