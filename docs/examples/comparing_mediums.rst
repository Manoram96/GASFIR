Comparing media
===============

:func:`~gasfir.observables.rate_from_pulse` and
:func:`~gasfir.observables.probability_from_pulse` build the time grid and
compute the pulse's field integrals on every call.  For one medium that is the
simplest route.

The field integrals depend only on the pulse and the grid, not on the medium.
To compare several media, such as ``"H_diabatic"`` and ``"Argon_SAE"``, in the
same pulse, build the :class:`~gasfir.grids.Grid` and compute the fields once
with :func:`~gasfir.observables.prepare`, then pass them to
:func:`~gasfir.observables.ionization_rate` and
:func:`~gasfir.observables.ionization_probability` for each medium:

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

   # 1. Compute the field integrals once:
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

Most of the cost is in the first evaluation: computing the fields and
compiling the kernel for the grid.  Every further medium on the same pulse
reuses both, so comparing the sub-cycle dynamics of different media is fast.
On a MacBook Air (Apple M4), for the pulse above, ``prepare`` takes 0.22 s and
the first ``ionization_rate`` 0.56 s, including compilation; each further
medium (Argon, helium, neon) then takes about 12 ms.

Because the fields do not depend on any medium parameter (``a0`` to ``a6``,
``m_eff``, ``alpha_pol``), a fit computes them once and reuses them at every
step (:doc:`../user_guide/retrieval`).

The calls above use four objects:

* the pulse, which defines :math:`\mathbf{A}(t)`;
* the :class:`~gasfir.grids.Grid`, the ionization moments ``t`` (spaced by
  ``dt``) and excursion half-times ``T`` (spaced by ``dT``); see
  :ref:`choosing-dt-and-dT`;
* the fields returned by :func:`~gasfir.observables.prepare`:
  :math:`\mathbf{A}`, :math:`\mathbf{E}`, :math:`\int \mathbf{A}\,\mathrm{d}t`,
  :math:`\int A_i A_j\,\mathrm{d}t` and :math:`\int E_i E_j\,\mathrm{d}t` on
  the grid;
* the medium parameters, a parameter-set name or a
  :class:`~gasfir.kernel.KernelParams`.
