gasfir.fitting and gasfir.retrieval
=====================================

.. note::

   These modules require the ``retrieval`` extras::

      pip install gasfir[retrieval]

gasfir.retrieval — automated pipeline
--------------------------------------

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

.. autofunction:: gasfir.retrieval.save_result

.. autofunction:: gasfir.retrieval.load_result

gasfir.fitting — low-level residual functions
----------------------------------------------

.. autofunction:: gasfir.fitting.residual_P

.. autofunction:: gasfir.fitting.residual_QS

.. autofunction:: gasfir.fitting.get_residuals_concat_QS_NA
