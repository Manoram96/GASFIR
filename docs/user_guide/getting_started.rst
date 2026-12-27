Getting started
===============

Sub-cycle ionization rate and probability from a pulse
------------------------------------------------------

GASFIR computes the sub-cycle ionization rate :math:`\Gamma(t)` and the total
ionization probability
:math:`P = 1 - \exp\!\left(-\int \Gamma(t)\,\mathrm{d}t\right)`.
For a single pulse,

.. code-block:: python

   from gasfir import create_pulse

   pulse = create_pulse(800.0, 1e14, 0.0, 2.0)   # nm, W/cm^2, CEP (rad), FWHM (cycles)

with parameters

.. code-block:: python

   from gasfir import get_parameters

   params = get_parameters("H_diabatic")
   # A published parameter set; the list of sets is at the end of this page.
   # The rate functions also accept the name itself: rate_from_pulse(pulse, "H_diabatic")

GASFIR gives the ionization rate and probability as

.. code-block:: python

   from gasfir import probability_from_pulse, rate_from_pulse

   t, rate = rate_from_pulse(pulse, params, return_time=True)   # a.u.
   P = probability_from_pulse(pulse, params)                    # 1.065502e-02

The rate and the probability can also be obtained in other ways, all giving
the same values:

.. code-block:: python

   import numpy as np
   from gasfir import ionization_probability, ionization_rate, simpson

   # as methods of the pulse
   t, rate = pulse.ionization_rate(params, return_time=True)
   P = pulse.ionization_probability(params)

   # the general functions, given a pulse
   t, rate = ionization_rate(pulse, params, return_time=True)
   P = ionization_probability(pulse, params)

   # the probability from the rate: P = 1 - exp(-integral of the rate)
   P = 1 - np.exp(-simpson(rate, t))

.. note::

   For a solid, the published parameter sets are fitted to the excited
   electron density per atom, :math:`n_e = \int \Gamma(t)\,\mathrm{d}t`, not
   to :math:`1 - \exp(-n_e)`.  The probability functions therefore return
   :math:`n_e` when given a solid parameter set or its name, for example
   ``probability_from_pulse(pulse, "SiO2_Ulmic")``.  ``return_electron_density``
   overrides this either way.

The rate plotted over the electric field of the pulse:

.. code-block:: python

   import matplotlib.pyplot as plt
   from gasfir import AtomicUnits

   t_fs = AtomicUnits.au_to_fs(t)
   fig, ax_e = plt.subplots(figsize=(7.5, 3.4))
   ax_e.plot(t_fs, pulse.get_electric_field(t), color="#64748b")
   ax_e.set_xlabel("Time $t$ (fs)"); ax_e.set_ylabel(r"$E(t)$ (a.u.)")

   ax_r = ax_e.twinx()
   ax_r.plot(t_fs, rate * 1e3, color="#2563eb")
   ax_r.set_ylabel(r"$\Gamma(t)$ ($10^{-3}$ a.u.)")
   ax_e.set_title(f"P = {float(P):.3e}")

.. image:: ../_static/gs_rate_vs_field.png
   :alt: Electric field and sub-cycle ionization rate of a 2-cycle 800 nm pulse in hydrogen, with the total ionization probability printed
   :align: center

The ionization bursts follow the field maxima.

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
* :class:`~gasfir.pulses.DataPulse`: :math:`A(t)` or :math:`E(t)` sampled on a
  uniform time grid, interpolated with cubic Hermite splines.
* :class:`~gasfir.pulses.SumOfPulses` and
  :class:`~gasfir.pulses.PolarizedPulse`: coherent sums with per-pulse delays,
  CEP shifts and polarization vectors.
* :class:`~gasfir.pulses.PumpProbe`, :class:`~gasfir.pulses.TIPTOE` and
  :class:`~gasfir.pulses.NPS`: delay scans.

For elliptical and circular polarization, and for pulses along a crystal
direction, see :doc:`../examples/polarization`.

.. _published-parameter-sets:

Published parameter sets
------------------------

Called with no argument, ``get_parameters()`` lists the published parameter
sets; :doc:`parameters` gives their values.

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
