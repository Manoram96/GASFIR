gasfir (core)
=============

.. automodule:: gasfir
   :members:
   :undoc-members:
   :show-inheritance:

Ionization Calculations
-----------------------

.. autofunction:: gasfir.get_diabatic_ionization_probability

.. autofunction:: gasfir.get_diabatic_ionization_rate

.. autofunction:: gasfir.get_diabatic_ionization_probability_vec

.. autofunction:: gasfir.get_probability_quasi_static_limit

.. autofunction:: gasfir.get_rate_quasi_static_limit

.. autofunction:: gasfir.get_quasi_static_rate_for_field

.. autofunction:: gasfir.precompute_pulse_batch

.. autofunction:: gasfir.ret_gasfir_P_for_dataFrame

Pulse Creation
--------------

.. autofunction:: gasfir.create_pulse

.. autofunction:: gasfir.OptCyc_au

.. autofunction:: gasfir.ret_pulse_from_pandas_table

Parameter Store
---------------

.. autofunction:: gasfir.get_parameters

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

.. autoclass:: gasfir.EllipticalCosNPulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.AtomicUnits
   :members:
   :undoc-members:
   :show-inheritance:

----

gasfir.fitting  *(requires* ``gasfir[retrieval]`` *)*
=====================================================

.. note::

   Import directly from the submodule::

      from gasfir.fitting import ret_residual_function, residual_P

.. automodule:: gasfir.fitting
   :members:
   :undoc-members:
   :show-inheritance:

----

gasfir.retrieval  *(requires* ``gasfir[retrieval]`` *)*
=======================================================

.. note::

   Import directly from the submodule::

      from gasfir.retrieval import RetrievalConfig, retrieve

.. automodule:: gasfir.retrieval
   :members:
   :undoc-members:
   :show-inheritance:
