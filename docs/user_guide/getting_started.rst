Getting started
===============

Sub-cycle ionization rate and probability from a pulse
------------------------------------------------------

GASFIR computes the sub-cycle ionization rate :math:`\Gamma(t)` and the total
ionization probability :math:`P = 1 - \exp\!\left(-\int \Gamma(t)\,\mathrm{d}t\right)`.
For a single pulse, :func:`~gasfir.observables.rate_from_pulse` and
:func:`~gasfir.observables.probability_from_pulse` build the time grid and the
field integrals themselves.  :func:`~gasfir.observables.ionization_rate` and
:func:`~gasfir.observables.ionization_probability` do the same when given a
pulse:

.. code-block:: python

   from gasfir import (
       AtomicUnits,
       create_pulse,
       get_parameters,
       probability_from_pulse,
       rate_from_pulse,
   )

   pulse  = create_pulse(800.0, 1e14, 0.0, 2.0)   # nm, W/cm^2, CEP (rad), FWHM (cycles)
   params = get_parameters("H_diabatic")

Called with no argument, :func:`~gasfir.parameter_sets.get_parameters` lists the available
materials; with a name it returns that published, fitted set, and
:meth:`~gasfir.parameter_sets.ParameterSet.to_kernel_params` is the explicit
conversion to the kernel's parameter pytree (done for you when you pass the
set, or just its name, to any rate function):

.. code-block:: pycon
   :class: scroll-3

   >>> get_parameters()
   {'Ar_SAE': 'argon, single-active-electron',
    'Cs_QS': 'caesium, quasi-static',
    'Diamond_TBmBJ': 'diamond, TBmBJ. ...',
    'Fr_QS': 'francium, quasi-static',
    'H_QS': 'hydrogen, quasi-static',
    'H_SFA': 'hydrogen, SFA',
    'H_diabatic': 'hydrogen, diabatic TDSE',
    'He_Hacc5': 'helium, haCC(5)',
    'K_QS': 'potassium, quasi-static',
    'Ne_Hacc4_QS': 'neon, haCC(4), quasi-static',
    'Rb_QS': 'rubidium, quasi-static',
    'SiO2_TBmBJ': 'alpha-quartz, SALMON TBmBJ TDDFT, ...',
    'SiO2_Ulmic': 'alpha-quartz, Ulmic data. ...',
    ...}
   >>> get_parameters("H_diabatic").to_kernel_params()
   KernelParams(a0=6.5146, a1=3.5, a2=3.413, E_g=0.5, a3=3.1902, a4=-0.5,
                a5=1.0, a6=1.0, m_eff=1.0, alpha_pol=0.0)

.. code-block:: python

   # 1. Sub-cycle ionization rate Gamma(t) along the pulse (1-D arrays in a.u.):
   t, rate = rate_from_pulse(pulse, params, return_time=True)
   # t.shape == (593,), spanning [-593.0, 591.0] a.u. (about +-14.3 fs)
   # rate.max() == 3.407497e-04 a.u. at t = -1 a.u., the grid point next to
   # the central field maximum (the dt = 2 grid does not sample t = 0)

   # Compare the sub-cycle ionization bursts directly with the laser field:
   t_fs = AtomicUnits.au_to_fs(t)
   E_t  = pulse.electric_field(t)

   # 2. Total ionization probability after the pulse has passed (scalar):
   P = probability_from_pulse(pulse, params)      # 1.065502e-02

You can also pass the medium name directly as a string
(``rate_from_pulse(pulse, "H_diabatic", return_time=True)`` and
``probability_from_pulse(pulse, "H_diabatic")``) or call the methods directly on
the pulse object -- and overlay the rate on the driving field:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   t, rate = pulse.ionization_rate("H_diabatic", return_time=True)
   P       = pulse.ionization_probability("H_diabatic")      # 1.065502e-02

   t_fs = AtomicUnits.au_to_fs(t)
   fig, ax_e = plt.subplots(figsize=(7.5, 3.4))
   ax_e.plot(t_fs, np.squeeze(pulse.electric_field(t)), color="#64748b")
   ax_e.set_xlabel("Time $t$ (fs)"); ax_e.set_ylabel(r"$E(t)$ (a.u.)")

   ax_r = ax_e.twinx()
   ax_r.plot(t_fs, np.asarray(rate) * 1e3, color="#2563eb")
   ax_r.set_ylabel(r"$\Gamma(t)$ ($10^{-3}$ a.u.)")
   ax_e.set_title(f"P = {float(P):.3e}")

.. image:: ../_static/gs_rate_vs_field.png
   :alt: Electric field and sub-cycle ionization rate of a 2-cycle 800 nm pulse in hydrogen, with the total ionization probability printed
   :align: center

The ionization bursts follow the field maxima.  A quasi-static model would
underpredict how many electrons are freed during the weaker half-cycles, and a
cycle-averaged rate cannot resolve this sub-cycle structure by definition.

Pulse options at a glance
-------------------------

:doc:`pulses` describes each pulse class.  In short:

* :func:`~gasfir.pulses.create_pulse` (:class:`~gasfir.pulses.CosNPulse`): a
  :math:`\cos^N` envelope (``N = 8`` by default) from wavelength, peak
  intensity, CEP and intensity FWHM in optical cycles.
* :func:`~gasfir.pulses.create_flattop_pulse`
  (:class:`~gasfir.pulses.FlatTopPulse`): a plateau with cubic
  (:math:`3q^2 - 2q^3`) ramps.
* :class:`~gasfir.pulses.FlatFrequencyPulse` (alias
  :class:`~gasfir.pulses.SincPulse`): a Tukey-windowed sinc field, i.e. a flat
  spectrum up to ``bandwidth_au``.
* :class:`~gasfir.pulses.DataPulse`: a sampled vector potential on a uniform
  time grid, interpolated with cubic Hermite splines.
* :class:`~gasfir.pulses.SumOfPulses` and
  :class:`~gasfir.pulses.PolarizedPulse`: coherent sums with per-pulse delays,
  CEP shifts and polarization vectors.
* :class:`~gasfir.pulses.PumpProbe`, :class:`~gasfir.pulses.TIPTOE` and
  :class:`~gasfir.pulses.NPS`: delay scans.

Pulses can be linearly, elliptically or circularly polarized, and in a solid
they can point along any crystal direction; see
:doc:`../examples/polarization`.
