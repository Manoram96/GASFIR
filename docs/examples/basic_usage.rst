Basic usage
===========

A wavelength scan
-----------------

.. code-block:: python

   import numpy as np
   from gasfir_jax import Grid, KernelParams, create_pulse, ionization_probability
   from gasfir_jax.observables import prepare

   H = KernelParams(E_g=0.5, a0=6.5145636716865285, a1=3.5,
                    a2=3.412961064100051, a3=3.1901975961759295, a4=-0.5)

   for wl in (400.0, 800.0, 1200.0):
       pulse = create_pulse(wl, 1e14, 0.0, 2.0)
       lo, hi = pulse.time_interval()
       grid = Grid(t_min=lo, t_max=hi, dt=2.0, dT=0.25)
       P = ionization_probability(prepare(pulse, grid), grid, H)
       print(f"{wl:6.0f} nm  P = {float(P):.4e}")

Each wavelength gets its own grid here.  For a fit, batch them instead -- see
below -- because one shared grid and one compiled executable is far cheaper than
one of each per pulse.

Batching a table
----------------

.. code-block:: python

   import pandas as pd
   from gasfir_jax import ionization_probability_batch
   from gasfir_jax.datasets import build_dataset

   table = pd.DataFrame({
       "wavel":   [400.0, 600.0, 800.0],
       "intens":  [1e14, 1e14, 1e14],
       "cep":     [0.0, 0.0, 0.0],
       "FWHM_OC": [2.0, 2.0, 2.0],
       "Y":       [3.0e-3, 7.0e-3, 1.1e-2],     # measured targets
   })

   ds = build_dataset(table, dt=2.0, dT="auto")
   P = ionization_probability_batch(ds.fields, ds.grid, H, chunk_size="auto")

   residual = (P - ds.target) / ds.sigma          # what a fit minimises

Group by duration first.  Pulses in a batch share a grid sized for the longest of
them, so mixing 200 nm with 1200 nm makes the short pulses pay for excursion times
they never use.  ``benchmarks/scan_retrieval.py`` sorts by FWHM and splits into
buckets for exactly this reason.

Gradients with respect to the pulse
-----------------------------------

.. code-block:: python

   import jax

   grid = Grid(t_min=-200.0, t_max=200.0, dt=2.0, dT=0.25)

   def P(intensity, cep):
       pulse = create_pulse(800.0, intensity, cep, 2.0)
       return ionization_probability(prepare(pulse, grid), grid, H)

   dP_dI, dP_dcep = jax.grad(P, argnums=(0, 1))(1e14, 0.0)

At 800 nm, 1e14, 2-cycle: ``dP/dI = 5.17e-16`` per W/cm².  ``dP/dcep`` vanishes at
CEP 0 by symmetry for an even number of cycles, which is a useful check that the
derivative is real rather than noise.

Checking convergence in dT
--------------------------

Any result should survive a finer grid.  This is the cheapest guard against a
number that is a property of the discretisation:

.. code-block:: python

   for dT in (0.25, 0.125, 0.0625):
       grid = Grid(t_min=lo, t_max=hi, dt=2.0, dT=dT)
       P = ionization_probability(prepare(pulse, grid), grid, H)
       print(f"dT = {dT:<8g} P = {float(P):.8e}")

On the fitted hydrogen optimum, refining from 0.125 to 0.03125 -- 146M to 585M
kernel elements -- moves :math:`\chi^2` by 8.5e-5.  If your number moves more than
that, it is not converged.
