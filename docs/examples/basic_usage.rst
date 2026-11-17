Basic usage
===========

A wavelength scan
-----------------

.. code-block:: python

   from gasfir import Grid, create_pulse, ionization_probability
   from gasfir.observables import prepare
   from gasfir.parameter_sets import get_parameters

   H = get_parameters("H_diabatic").kernel_params

   for wl in (400.0, 800.0, 1200.0):
       pulse = create_pulse(wl, 1e14, 0.0, 2.0)
       lo, hi = pulse.time_interval()
       grid = Grid(t_min=lo, t_max=hi, dt=2.0, dT=0.25)
       P = ionization_probability(prepare(pulse, grid), grid, H)
       print(f"{wl:6.0f} nm  P = {float(P):.4e}")

.. code-block:: text

      400 nm  P = 1.9451e-02
      800 nm  P = 1.0646e-02
     1200 nm  P = 1.1586e-02

Each wavelength gets its own grid here.  For a fit, batch them instead -- see
below -- because one shared grid and one compiled executable is far cheaper than
one of each per pulse.

Batching a table
----------------

.. code-block:: python

   import pandas as pd
   from gasfir import ionization_probability_batch
   from gasfir.datasets import build_dataset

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

The grid is built once, outside the function being differentiated, and must
cover the whole pulse; the pulse's ``time_interval()`` gives that span.

.. code-block:: python

   import jax

   pulse = create_pulse(800.0, 1e14, 0.0, 2.0)
   lo, hi = pulse.time_interval()
   grid = Grid(t_min=lo, t_max=hi, dt=2.0, dT=0.25)

   def P(intensity, cep):
       pulse = create_pulse(800.0, intensity, cep, 2.0)
       return ionization_probability(prepare(pulse, grid), grid, H)

   dP_dI, dP_dcep = jax.grad(P, argnums=(0, 1))(1e14, 0.0)

At 800 nm, 1e14 W/cm², 2 cycles: ``dP/dI = 5.169e-16`` per W/cm².  ``dP/dcep``
comes out at about 1e-16, which is zero to rounding: the probability is even in
the CEP, so its derivative vanishes at CEP 0.  That is a useful check that the
derivative is real rather than noise.

Checking convergence in dT
--------------------------

Any result should survive a finer grid.  This is the cheapest guard against a
number that is a property of the discretisation:

.. code-block:: python

   pulse = create_pulse(800.0, 1e14, 0.0, 2.0)
   lo, hi = pulse.time_interval()

   for dT in (0.25, 0.125, 0.0625):
       grid = Grid(t_min=lo, t_max=hi, dt=2.0, dT=dT)
       P = ionization_probability(prepare(pulse, grid), grid, H)
       print(f"dT = {dT:<8g} P = {float(P):.8e}")

.. code-block:: text

   dT = 0.25     P = 1.06459982e-02
   dT = 0.125    P = 1.06532943e-02
   dT = 0.0625   P = 1.06551193e-02

Each halving of ``dT`` changes ``P`` by about a quarter as much as the one
before, so ``dT = 0.25`` is good to about one part in a thousand here.  If the
change between your last two steps is larger than the precision you mean to
quote, the result is not converged.
