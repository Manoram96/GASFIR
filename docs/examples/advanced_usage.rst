Advanced Usage
==============

Batch Processing over Multiple Intensities
------------------------------------------

.. code-block:: python

    import numpy as np
    from gasfir import create_pulse, get_parameters, precompute_pulse_batch
    from gasfir.kernels import get_diabatic_ionization_probability_batch, KernelParams

    intensities = np.logspace(13, 15, 20)
    pulses = [create_pulse(800, I, 0, 30) for I in intensities]

    precomputed = precompute_pulse_batch(pulses, dt=2, dT=0.5)
    params = get_parameters("Hydrogen_SFA")
    kp = KernelParams(**{k: params[k] for k in KernelParams._fields if k in params})
    probs = get_diabatic_ionization_probability_batch(kp, precomputed)

Elliptical Polarization
-----------------------

.. code-block:: python

    from gasfir import EllipticalCosNPulse

    laser = EllipticalCosNPulse(
        wavelength_nm=800,
        intensity=1e14,
        cep=0.0,
        n_cycles=10,
        ellipticity=0.5,
    )

DataFrame-based Workflow
------------------------

.. code-block:: python

    import pandas as pd
    from gasfir import ret_gasfir_P_for_dataFrame, create_pulse, get_parameters

    df = pd.DataFrame({
        "pulses": [create_pulse(800, I, 0, 30) for I in [5e13, 1e14, 2e14]],
        "intensity": [5e13, 1e14, 2e14],
    })
    params = get_parameters("Hydrogen_SFA")
    df["P"] = ret_gasfir_P_for_dataFrame(df, params)
