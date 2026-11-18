Pump--probe example: TIPTOE
===========================

:class:`~gasfir.TIPTOE` sets up a collinear pump--probe scan and computes the
delay-dependent differential ionization yield in one vectorised call:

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
  linearly, so the signal contains only the probe's frequencies and the
  probe's period sets the step.  ``TIPTOE(pump, probe, fast=False)`` samples
  at the fastest of pump, probe and band gap instead -- several times more
  delays, needed only when the probe is strong enough to act nonlinearly.
* ``signal`` is a 1-D JAX array of the same length containing the differential
  ionization probability
  :math:`\Delta P(\tau) = P(\mathrm{pump} + \mathrm{probe}(\tau)) - P(\mathrm{pump})`
  at each delay :math:`\tau`, which tracks the probe electric field oscillations.
  (Calling ``tiptoe.probabilities("H_diabatic", delays)`` returns the total
  probability :math:`P(\tau)` instead, and :class:`~gasfir.NPS` analogously outputs
  the orthogonal residual drift current :math:`J_{\mathrm{probe}}(\tau)`.)

That tracking is the whole point of TIPTOE -- plotted against the probe field
at the pump maximum, :math:`E_{\mathrm{probe}}(-\tau)`, the two curves lie on top
of each other:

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

   The full Nyquist delay array samples against :math:`E_g` and spans the whole
   overlap window -- 3399 delays here.  Each delay carries a full field
   precompute, so the scan is **chunked against the machine's memory budget**
   automatically (``GASFIR_MEM_BUDGET`` overrides the detected budget,
   ``GASFIR_DELAY_CHUNK`` forces the chunk).  Restricting and striding the
   delay window, as above, is still the cheapest way to a quick look.
