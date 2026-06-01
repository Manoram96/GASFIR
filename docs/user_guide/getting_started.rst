Getting Started
===============

Installation
------------

Core package (ionization calculations, unit conversions, parameter store,
NIST ionization potentials)::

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
     - Pulse classes, kernels, parameter store, unit conversions,
       NIST ionization potentials
   * - ``gasfir.fitting``
     - ``[retrieval]``
     - Residual functions for parameter fitting
   * - ``gasfir.retrieval``
     - ``[retrieval]``
     - Full CMA-ES → LS → emcee pipeline, output generation,
       post-processing

Basic Workflow
--------------

Every GASFIR calculation follows three steps:

1. **Create a laser pulse** with :func:`gasfir.create_pulse`.
2. **Load a parameter dict** with :func:`gasfir.get_parameters`.
3. **Compute the ionization observable**.

.. code-block:: python

    from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

    laser  = create_pulse(800, 8.8e13, 0, 6)
    params = get_parameters("Hydrogen_SFA")
    prob   = get_diabatic_ionization_probability(pulse=laser, param_dict=params)
    print(f"P = {prob:.4e}")

Ionization Rate Models
----------------------

GASFIR provides three ionization rate models, selectable by the function you
call after creating a pulse and loading parameters:

**Diabatic probability** (recommended for most uses — accounts for
non-adiabatic corrections):

.. code-block:: python

    from gasfir import get_diabatic_ionization_probability

    prob = get_diabatic_ionization_probability(pulse=laser, param_dict=params)

**Quasi-static (QS) rate** (adiabatic limit; fastest to evaluate):

.. code-block:: python

    from gasfir import get_QS_ionization_probability

    prob_qs = get_QS_ionization_probability(pulse=laser, param_dict=params)

**Exact SFA** (strong-field approximation; most accurate for atoms in the
tunnelling–multiphoton crossover regime):

.. code-block:: python

    from gasfir import get_SFA_ionization_probability

    prob_sfa = get_SFA_ionization_probability(pulse=laser, param_dict=params)

All three functions accept the same ``pulse`` and ``param_dict`` arguments and
return a scalar probability (float).

Available Parameter Sets
------------------------

Calling :func:`gasfir.get_parameters` with no argument returns a list of all
built-in medium names, including their aliases:

.. code-block:: python

    import gasfir
    gasfir.get_parameters()  # prints table of all available materials

The full table of built-in parameter sets is shown below.  It is
auto-generated at docs build time by a ``conf.py`` hook that writes
``docs/_static/parameter_table.txt``:

.. literalinclude:: ../_static/parameter_table.txt
   :language: text

See :doc:`parameters` for a full description of each set.

NIST Ionization Potentials
--------------------------

First ionization potentials for all 118 elements are built into GASFIR::

    from gasfir import get_ionization_potential

    get_ionization_potential("Ar")      # 0.5792 a.u. (argon)
    get_ionization_potential("helium")  # 0.9036 a.u. (full name works)
    get_ionization_potential("Kr")      # 0.5145 a.u.

These values are used automatically when fitting a medium not yet in the
parameter store — you only need to provide E_g for crystals.

Batch Processing
----------------

**Intensity scan** — compute ionization probabilities over a range of
intensities:

.. code-block:: python

    import numpy as np
    from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters

    params = get_parameters("H_SFA")
    intensities = np.logspace(13, 15, 20)  # W/cm^2
    probs = [
        get_diabatic_ionization_probability(
            pulse=create_pulse(800, I, 0, 6), param_dict=params
        )
        for I in intensities
    ]

**Residual computation** — evaluate fit residuals over a dataset (useful when
implementing custom cost functions):

.. code-block:: python

    from gasfir import get_diabatic_ionization_probability
    import numpy as np

    def compute_residuals(params, data_df):
        """data_df has columns: pulses (Pulse objects), Y (measured probabilities)"""
        predicted = np.array([
            get_diabatic_ionization_probability(pulse=row.pulses, param_dict=params)
            for _, row in data_df.iterrows()
        ])
        return predicted - data_df["Y"].values

Parameter Fitting & Retrieval (``gasfir[retrieval]``)
------------------------------------------------------

The three-phase pipeline (CMA-ES → least-squares → emcee) is in
:mod:`gasfir.retrieval`::

    from gasfir.retrieval import RetrievalConfig, retrieve

    # Known medium — parameters and bounds from stored reference
    cfg = RetrievalConfig(medium_name="Hydrogen_SFA")
    result = retrieve(data_NA=data, config=cfg)

    # Atom cold start — E_g from NIST, no other guess needed
    cfg = RetrievalConfig(medium_name="Kr", cma_maxiter=5000)

    # Crystal cold start — E_g must be supplied
    cfg = RetrievalConfig(
        medium_name="MyMaterial",
        initial_params={"E_g": 0.30},
        is_crystal=True,
        ret_electron_density=True,
    )

See :doc:`/examples/parameter_fitting` for complete examples.
