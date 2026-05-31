Parameter Fitting
=================

.. note::

   Parameter fitting requires the retrieval extras::

      pip install gasfir[retrieval]

   All fitting-related imports come from :mod:`gasfir.fitting` or
   :mod:`gasfir.retrieval`, **not** from the top-level ``gasfir`` namespace.

Automated Pipeline (recommended)
---------------------------------

:func:`~gasfir.retrieval.retrieve` runs the full
CMA-ES → least-squares → emcee pipeline in one call:

.. code-block:: python

    import pandas as pd
    from gasfir import create_pulse, get_parameters
    from gasfir.retrieval import RetrievalConfig, retrieve

    data = pd.DataFrame({
        "pulses": [create_pulse(800, I, 0, 6) for I in intensities],
        "Y":      measured_probabilities,
    })

    cfg = RetrievalConfig(
        medium_name="Hydrogen_SFA",
        output_dir="results/H_SFA",
        emcee_nsteps=3000,
    )
    result = retrieve(data_NA=data, config=cfg)

    print(result.params.pretty_print())
    print(f"Reduced χ² = {result.redchi:.3f}")

Low-level: residual function + manual lmfit call
-------------------------------------------------

For custom optimisers or more control, build the residual once and call
lmfit directly:

.. code-block:: python

    import lmfit
    import pandas as pd
    from gasfir import create_pulse
    from gasfir.fitting import ret_residual_function

    data = pd.DataFrame({
        "pulses": [create_pulse(800, I, 0, 6) for I in intensities],
        "Y":      measured_probabilities,
    })

    # Pre-computes the expensive pulse integrals once
    residual = ret_residual_function(data, uncertainty_Nadiabatic=0.05)

    p = lmfit.Parameters()
    p.add("E_g", value=0.5, vary=False)
    p.add("a0",  value=5.0, min=0.01)
    p.add("a1",  value=3.5, min=0.1)
    p.add("a2",  value=2.0, min=0.0)
    p.add("a3",  value=1.0, min=0.0)
    p.add("a4",  value=0.0, vary=False)

    result = lmfit.minimize(residual, p, method="least_squares")
    lmfit.report_fit(result)

Simultaneous Fit to QS and Non-Adiabatic Data
----------------------------------------------

Pass a ``data_QS`` DataFrame to :func:`~gasfir.fitting.ret_residual_function`
to fit both datasets at once:

.. code-block:: python

    from gasfir.fitting import ret_residual_function
    import numpy as np

    qs_data = pd.DataFrame({
        "field": field_amplitudes,
        "Y":     np.log(qs_rates),
    })

    residual = ret_residual_function(
        data, uncertainty_Nadiabatic=0.05,
        data_QS=qs_data, uncertainty_QS=0.05,
    )
    result = lmfit.minimize(residual, p, method="least_squares")

Uncertainty Quantification with emcee
--------------------------------------

Use the automated pipeline with MCMC enabled (default):

.. code-block:: python

    from gasfir.retrieval import RetrievalConfig, retrieve, make_emcee_pool

    cfg = RetrievalConfig(
        medium_name="Hydrogen_SFA",
        output_dir="results/H_SFA",
        global_method="cma",       # CMA-ES global search (default)
        emcee_nsteps=3000,
    )

    # Optional: process-level parallelism for large walker counts
    pool = make_emcee_pool()
    cfg.emcee_pool = pool

    result = retrieve(data_NA=data, config=cfg)
    pool.close(); pool.join()

    # Posterior standard deviations are in params.stderr
    for name in result.var_names:
        v = result.params[name]
        print(f"  {name} = {v.value:.4g} ± {v.stderr:.2g}")
