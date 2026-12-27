Pump--probe example: TIPTOE
===========================

In TIPTOE, a strong pump ionizes the medium and a weak, collinear probe
perturbs the ionization.  The change in yield as a function of the pump--probe
delay follows the probe's electric field, which is how the measurement samples
a waveform.  :class:`~gasfir.pulses.TIPTOE` computes this signal for a whole
delay scan in one call:

.. code-block:: python

   from gasfir import TIPTOE, create_pulse

   pump   = create_pulse(800.0, 1e14, 0.0, 2.0)   # strong ionizing pump
   probe  = create_pulse(800.0, 1e10, 0.0, 4.0)   # weak perturbing probe

   tiptoe = TIPTOE(pump, probe)
   delays = tiptoe.return_delay_array(oversample=8)
   signal = tiptoe.signal("H_diabatic", delays)

* ``delays`` is a 1-D NumPy array of pump--probe delays :math:`\tau` (in atomic
  units of time) spanning the overlap window of the two pulses, with
  ``oversample`` points per probe period.  A weak probe enters the signal
  linearly, so the signal contains mainly the probe's frequencies (plus a weak
  second harmonic), and the probe's period sets the step.  ``return_delay_array(fast=False, E_g=...)``
  (or ``params=...``) samples at the fastest of pump, probe and band gap
  instead, which gives several times more delays.  It is needed only when the
  probe is strong enough to act nonlinearly.  Without ``E_g`` or ``params`` the
  band gap is not used.
* ``signal`` is a 1-D JAX array of the same length containing the differential
  ionization probability
  :math:`\Delta P(\tau) = P(\mathrm{pump} + \mathrm{probe}(\tau)) - P(\mathrm{pump})`
  at each delay :math:`\tau`.  ``tiptoe.probabilities("H_diabatic", delays)``
  returns the total probability :math:`P(\tau)` instead.

:class:`~gasfir.pulses.NPS` is used the same way, with the probe polarized
perpendicular to the pump; its signal is the residual drift current
:math:`J_{\mathrm{probe}}(\tau)` along the probe (see :doc:`../user_guide/pulses`).

The signal follows the probe field at the pump maximum,
:math:`E_{\mathrm{probe}}(-\tau)`.  Over the central oscillations below, the
two have a correlation coefficient of 0.9997; the figure plots them on separate
axes:

.. code-block:: python

   import numpy as np

   sel     = delays[np.abs(delays) <= 400.0]        # central probe oscillations
   signal  = tiptoe.signal("H_diabatic", sel)
   tau     = np.linspace(-400.0, 400.0, 801)          # the field, drawn smoothly
   E_probe = probe.electric_field(-tau)

.. image:: ../_static/gs_tiptoe.png
   :alt: TIPTOE differential ionization yield as a function of pump-probe delay, overlaid with the probe electric field it tracks
   :align: center

.. note::

   The full delay array has 389 delays here.  Each delay needs its own field
   precompute, so the scan is split into chunks that fit the memory budget
   (``GASFIR_MEM_BUDGET`` overrides the detected budget, ``GASFIR_DELAY_CHUNK``
   sets the chunk).  Restricting the delay window, as above, is the cheapest
   way to a quick look.
