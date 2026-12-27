Comparing mediums efficiently
=============================

Calling :func:`~gasfir.observables.rate_from_pulse` or :func:`~gasfir.observables.probability_from_pulse`
directly is ideal when a pulse only needs to be evaluated for a single medium,
because it builds the time grid and integrates the pulse's vector potential and
electric field on the fly.

When you want to **compare multiple materials** (such as ``"Argon_SAE"`` and
``"H_diabatic"``) under the **exact same laser pulse**, recomputing the pulse's
field integrals for each medium is unnecessary work.  Instead, precompute the
grid and field integrals **once** with :class:`~gasfir.grids.Grid` and
:func:`~gasfir.observables.prepare`, and pass the cached ``fields`` to
:func:`~gasfir.observables.ionization_rate` and :func:`~gasfir.observables.ionization_probability`:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from gasfir import (
       AtomicUnits,
       Grid,
       create_pulse,
       ionization_probability,
       ionization_rate,
       prepare,
   )

   # 800 nm, 1.2e14 W/cm^2, CEP = 0, 2-cycle FWHM cos^8 pulse:
   pulse = create_pulse(800.0, 1.2e14, 0.0, 2.0, N=8)
   t_min, t_max = pulse.time_interval()
   grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)

   # 1. Precompute the pulse field integrals ONCE:
   fields = prepare(pulse, grid)

   # 2. Evaluate sub-cycle rates and probabilities for Hydrogen and Argon:
   rate_H  = ionization_rate(fields, grid, "H_diabatic")          # max 7.427823e-04 a.u.
   rate_Ar = ionization_rate(fields, grid, "Argon_SAE")           # max 1.857855e-04 a.u.
   P_H     = ionization_probability(fields, grid, "H_diabatic")   # 2.386434e-02
   P_Ar    = ionization_probability(fields, grid, "Argon_SAE")    # 4.324772e-03

   # 3. Plot the electric field and sub-cycle ionization rates:
   t_fs = AtomicUnits.au_to_fs(grid.t_grid)
   E_t  = np.asarray(pulse.electric_field(grid.t_grid))

   fig, (ax_e, ax_r) = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)
   ax_e.plot(t_fs, E_t, color="#334155")
   ax_e.set_ylabel(r"$E(t)$ (a.u.)")

   ax_r.plot(t_fs, np.asarray(rate_H) * 1e3, label=f"Hydrogen (H_diabatic, P = {P_H:.3f})")
   ax_r.plot(t_fs, np.asarray(rate_Ar) * 1e3, "--", label=f"Argon (Argon_SAE, P = {P_Ar:.3f})")
   ax_r.set_xlim(-8.0, 8.0)
   ax_r.set_xlabel("Time $t$ (fs)")
   ax_r.set_ylabel(r"Rate $\Gamma(t)$ ($10^{-3}$ a.u.)")
   ax_r.legend()

.. image:: ../_static/ar_vs_h_rates.png
   :alt: Sub-cycle ionization rates for Hydrogen (H_diabatic) and Argon (Argon_SAE) in an 800 nm, 1.2e14 W/cm^2 cos^8 pulse
   :align: center

The same caching mechanism also greatly increases efficiency when **varying or
fitting the medium parameters** (``a0..a6, m_eff, alpha_pol``) across hundreds
or thousands of optimiser steps on a fixed pulse or dataset (see :doc:`../user_guide/retrieval`
for full details on parameter fitting).

Here the four objects play distinct roles:

* **Pulse** -- defines :math:`\mathbf{A}(t)` in time.
* **Grid** (:class:`~gasfir.grids.Grid`) -- the ``(T, t)`` lattice of ionization moments
  ``t`` (spaced by ``dt``) and excursion half-times ``T`` (spaced by ``dT``).
  ``dt`` must be an integer multiple of ``dT`` so the kernel can gather field
  samples at :math:`t \pm T` by integer index offset.
* **Fields** (:func:`~gasfir.observables.prepare`) -- precomputes :math:`\mathbf{A}`,
  :math:`\mathbf{E}`, :math:`\int \mathbf{A}\,\mathrm{d}t`,
  :math:`\int A_i A_j\,\mathrm{d}t`, and :math:`\int E_i E_j\,\mathrm{d}t` on the
  dense grid once.
* **KernelParams** (:class:`~gasfir.kernel.KernelParams`) -- the medium parameters
  evaluated by the compiled ``(n_T, n_t)`` kernel hot loop.
