Parameter Fitting
=================

GASFIR integrates with :mod:`lmfit` to fit kernel parameters to experimental
or ab-initio ionization data.

Fitting to Non-Adiabatic Probability Data
------------------------------------------

.. code-block:: python

    import lmfit
    import pandas as pd
    from gasfir import create_pulse, ret_residual_function

    # Build a DataFrame with pulse objects and measured probabilities
    data = pd.DataFrame({
        "pulses": [create_pulse(800, I, 0, 30) for I in intensities],
        "Y":      measured_probabilities,
    })

    # Build the residual function (pre-computes expensive part once)
    residual = ret_residual_function(data, uncertainty_Nadiabatic=0.05)

    # Set up lmfit parameters
    p = lmfit.Parameters()
    p.add("E_g", value=0.5, vary=False)
    p.add("a0", value=5.0, min=0.01)
    p.add("a1", value=3.5, min=0.1)
    p.add("a2", value=2.0, min=0.0)
    p.add("a3", value=1.0, min=0.0)
    p.add("a4", value=0.0, vary=False)

    result = lmfit.minimize(residual, p, method="least_squares")
    lmfit.report_fit(result)

Simultaneous Fit to QS and Non-Adiabatic Data
----------------------------------------------

Pass a ``data_QS`` DataFrame to concatenate both residuals:

.. code-block:: python

    qs_data = pd.DataFrame({
        "field": field_amplitudes,
        "Y":     np.log(qs_rates),   # log of measured QS rates
    })

    residual = ret_residual_function(
        data, uncertainty_Nadiabatic=0.05,
        data_QS=qs_data, uncertainty_QS=0.05,
    )
    result = lmfit.minimize(residual, p, method="least_squares")
