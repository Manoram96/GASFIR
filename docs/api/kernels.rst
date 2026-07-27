gasfir.kernels — kernel internals
===================================

.. note::

   End users should call the public functions in :mod:`gasfir` rather than
   importing from this module directly.

Linear polarisation
--------------------

.. automodule:: gasfir.kernels
   :members: get_diabatic_ionization_probability, get_diabatic_ionization_rate,
             get_quasi_static_rate_for_field, get_probability_quasi_static_limit,
             get_rate_quasi_static_limit, precompute_pulse_batch
   :undoc-members:
   :show-inheritance:

Elliptical / circular polarisation
------------------------------------

.. automodule:: gasfir.kernels_circ
   :members: get_diabatic_ionization_probability, get_diabatic_ionization_rate,
             get_quasi_static_rate_for_field, get_probability_quasi_static_limit,
             get_rate_quasi_static_limit
   :undoc-members:
   :show-inheritance:
