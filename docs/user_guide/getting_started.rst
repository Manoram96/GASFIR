Getting Started
===============

Installation
------------

Core package (ionization calculations, unit conversions, parameter store)::

    pip install gasfir

With fitting, retrieval pipeline, and uncertainty quantification::

    pip install gasfir[retrieval]

With all development tools::

    pip install gasfir[retrieval,dev,docs]

Using the conda environment shipped with the repository::

    conda env create -f environment.yml
    conda activate gasfir
    pip install -e ".[retrieval,dev,docs]"

Package layout
--------------

.. list-table::
   :header-rows: 1

   * - Module
     - Requires
     - Contents
   * - ``gasfir``
     - core
     - Pulse classes, kernels, parameter store, unit conversions
   * - ``gasfir.fitting``
     - ``[retrieval]``
     - Residual functions for parameter fitting
   * - ``gasfir.retrieval``
     - ``[retrieval]``
     - Full CMA-ES → LS → emcee pipeline

Basic Workflow
--------------

Every GASFIR calculation follows three steps:

1. **Create a laser pulse** with :func:`gasfir.create_pulse`.
2. **Load a parameter dict** with :func:`gasfir.get_parameters`.
3. **Compute the ionization observable**.

.. code-block:: python

    from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

    # 800 nm, γ=1 intensity for hydrogen, 6 optical cycles
    laser = create_pulse(800, 8.8e13, 0, 6)

    params = get_parameters("Hydrogen_SFA")
    prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
    print(f"P = {prob:.4e}")

Available Parameter Sets
------------------------

::

    from gasfir import get_parameters
    print(get_parameters())   # list all built-in names

See :doc:`parameters` for a full description of each set.

Parameter Fitting (retrieval extras)
--------------------------------------

After installing ``gasfir[retrieval]``::

    from gasfir.retrieval import RetrievalConfig, retrieve
    from gasfir.fitting   import ret_residual_function

See :doc:`/examples/parameter_fitting` for complete examples.
