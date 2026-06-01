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

Atomic Data
-----------

.. autofunction:: gasfir.get_ionization_potential

.. automodule:: gasfir._atomic_data
   :members: get_ionization_potential, list_elements, IONIZATION_POTENTIALS_eV
   :undoc-members:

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

Pipeline entry point
~~~~~~~~~~~~~~~~~~~~

.. autofunction:: gasfir.retrieval.retrieve

.. autoclass:: gasfir.retrieval.RetrievalConfig
   :members:
   :undoc-members:

.. autoclass:: gasfir.retrieval.RetrievalResult
   :members:
   :undoc-members:

Individual phases
~~~~~~~~~~~~~~~~~

.. autofunction:: gasfir.retrieval.run_global_search

.. autofunction:: gasfir.retrieval.run_local_polish

.. autofunction:: gasfir.retrieval.run_mcmc

Output & reporting
~~~~~~~~~~~~~~~~~~

.. autofunction:: gasfir.retrieval.generate_publication_corner

.. autofunction:: gasfir.retrieval.generate_trace_plot

.. autofunction:: gasfir.retrieval.generate_latex_summary

.. autofunction:: gasfir.retrieval.compare_to_stored

Post-processing
~~~~~~~~~~~~~~~

.. autofunction:: gasfir.retrieval.post_process_mcmc

Utilities
~~~~~~~~~

.. autofunction:: gasfir.retrieval.setup_parameters

.. autofunction:: gasfir.retrieval.get_cleanest_value

.. autofunction:: gasfir.retrieval.make_emcee_pool

.. autofunction:: gasfir.retrieval.save_result

.. autofunction:: gasfir.retrieval.load_result

.. autofunction:: gasfir.retrieval._cold_start_params
