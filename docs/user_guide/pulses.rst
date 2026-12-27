Pulses
======

The common case
---------------

:func:`~gasfir.pulses.create_pulse` takes the four numbers an experiment quotes:

.. code-block:: python

   from gasfir import create_pulse

   pulse = create_pulse(
       wavelength_nm=800.0,
       intensity_Wcm2=1e14,
       cep=0.0,              # radians
       fwhm_cycles=2.0,      # intensity FWHM, in optical cycles
   )
   t_min, t_max = pulse.time_interval()

The envelope is :math:`\cos^N` with ``N = 8`` by default (argument ``N``); its
width is set so that the intensity FWHM matches ``fwhm_cycles``.  ``time_interval()`` returns the window outside which the field
has decayed, which is what a :class:`~gasfir.grids.Grid` needs.

Every pulse class also provides physical diagnostics:
``pulse.keldysh_parameter(Ip)`` (accepting ``Ip`` in atomic units or a target /
element name such as ``"Ar"`` or ``"SiO2_Ulmic"``),
``pulse.ponderomotive_energy()``, ``pulse.peak_field_au()``,
``pulse.peak_intensity_Wcm2()``, and ``pulse.central_wavelength_nm()``.

Flat-top and flat-frequency (sinc) pulses
-----------------------------------------

:class:`~gasfir.pulses.FlatTopPulse` (or :func:`~gasfir.pulses.create_flattop_pulse`) builds a
constant-amplitude plateau with smooth cubic Hermite turn-on and turn-off ramps:

.. code-block:: python

   from gasfir import create_flattop_pulse

   flattop = create_flattop_pulse(
       wavelength_nm=800.0,
       intensity_Wcm2=1e14,
       cep=0.0,
       rise_fall_cycles=1.0,
       flat_cycles=4.0,
   )

:class:`~gasfir.pulses.FlatFrequencyPulse` (also aliased as :class:`~gasfir.pulses.SincPulse`)
builds a Tukey-windowed sinc electric field corresponding to a flat-top spectrum
from DC up to ``bandwidth_au``, with the DC offset subtracted via Simpson
quadrature so the vector potential vanishes at both ends of the window:

.. code-block:: python

   from gasfir import SincPulse

   sinc_pulse = SincPulse(
       peak_intensity=1e13,
       bandwidth_au=0.1,
       time_window_au=500.0,
       taper_fraction=0.2,
       cep=0.0,
   )

Polarization
------------

Polarization directions are specified as crystallographic directions ``[u, v, w]``.
For atoms and cubic crystals these coincide with Cartesian axes; for non-cubic
crystals, pass ``cell=`` (a :class:`~gasfir.normalization.Cell`, a
:class:`~gasfir.parameter_sets.ParameterSet`, or a medium name such as ``"SiO2_TBmBJ"``) and
``[u, v, w]`` is mapped through the cell's lattice vectors into the orthonormal
crystal Cartesian frame -- the same frame in which effective-mass and
polarizability tensors are defined.

Automatic dimension reduction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In strong-field ionization, any field whose electric vector stays on a single
line in space is physically a **one-dimensional scalar problem**.  GASFIR
automatically represents every linear pulse as a 1-D scalar field along its unit
direction vector :math:`\hat{\mathbf{e}}`, compiling to the fastest scalar
kernel.

When contracting against a :math:`3 \times 3` crystal inverse-mass tensor
:math:`\mathbf{M}^{-1}` or polarizability tensor :math:`\boldsymbol{\alpha}`,
the tensor is projected onto the field direction:

.. math::

   m_{\mathrm{eff}}^{-1} = \hat{\mathbf{e}}^T \mathbf{M}^{-1} \hat{\mathbf{e}},
   \qquad
   \alpha_{\mathrm{pol}} = \hat{\mathbf{e}}^T \boldsymbol{\alpha} \hat{\mathbf{e}}.

Both projections evaluate to pure scalars.  The electron's acceleration along
the laser field is :math:`a_{\parallel} = -E(t) \, m_{\mathrm{eff}}^{-1}` (atomic units),
meaning the scalar 1-D kernel remains exact for any crystal direction.

Higher dimensions are activated only when the electric field vector sweeps out
multiple spatial dimensions over time:

===================================================  ============  ============================================
field type                                           ``n_pol``     computational path
===================================================  ============  ============================================
linear along any ``[u, v, w]``                       1             fastest 1-D scalar kernel
elliptical / circular in any 2-D plane               2             2-D tensor kernel in polarization plane
non-coplanar pulse combinations                      3             full 3-D tensor kernel
===================================================  ============  ============================================

.. code-block:: python

   from gasfir import create_circular_pulse, create_elliptical_pulse, create_pulse

   # Linear pulses along any direction execute as 1-D scalar kernels (n_pol = 1):
   lin_100 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 0, 0])
   lin_110 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 1, 0])
   lin_111 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 1, 1])

   # Non-cubic crystal: [1, 1, 0] follows the alpha-quartz lattice vectors
   sio2_110 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 1, 0], cell="SiO2_TBmBJ")

   # Elliptical and circular pulses automatically execute as 2-D tensor kernels (n_pol = 2):
   ellip = create_elliptical_pulse(
       800.0, 1e14, 0.0, 2.0, ellipticity=0.3, angle_deg=30.0
   )
   circ = create_circular_pulse(800.0, 1e14, 0.0, 2.0, handedness="right")

:class:`~gasfir.pulses.SumOfPulses` computes the minimal joint subspace of its constituents:
summing two collinear pulses (e.g. collinear pump and probe) remains 1-D, while
cross-polarized pulses (e.g. pump along :math:`x` and probe along :math:`y`)
automatically promote to 2-D.

All polarizations share one bilinear-form code path, and any 1-D pulse can be
embedded along an arbitrary direction with :class:`~gasfir.pulses.PolarizedPulse`.

Two-colour, arbitrary fields, and pump--probe (TIPTOE & NPS)
------------------------------------------------------------

:class:`~gasfir.pulses.SumOfPulses` adds pulses coherently, with optional per-pulse
``delays`` (a.u.) and ``cep_shifts`` (rad):

.. code-block:: python

   from gasfir import SumOfPulses, create_pulse

   fundamental = create_pulse(800.0, 1e14, 0.0, 4.0)
   second      = create_pulse(400.0, 1e13, 0.0, 4.0)
   two_colour  = SumOfPulses(
       [fundamental, second],
       delays=[0.0, 10.0],
       cep_shifts=[0.0, 0.5],
   )

:class:`~gasfir.pulses.DataPulse` takes a measured or externally computed field instead,
sampled on a uniform time grid (it raises ``ValueError`` otherwise), and
interpolates it with cubic Hermite splines
so the field and its integrals stay differentiable.

For delay scans, :class:`~gasfir.pulses.PumpProbe` (along with the convenience subclasses
:class:`~gasfir.pulses.TIPTOE` and :class:`~gasfir.pulses.NPS`) precomputes the shared
:class:`~gasfir.grids.Grid` and ``ContractedFields`` batch across all delays in
vectorised, memory-budgeted batches, and picks the delay step by Nyquist
sampling:

.. math::

   \Delta\tau = \frac{2\pi / \omega_{\max}}{\mathrm{oversample}}.

Which frequency sets :math:`\omega_{\max}` is the ``fast`` flag:

* ``fast=True``, the default for ``TIPTOE`` and ``NPS``:
  :math:`\omega_{\max} = \omega_{\mathrm{probe}}`.  Both measurements use a
  probe weak enough to enter the signal linearly, so the signal, as a function
  of delay, contains the frequencies the probe contains, plus a weak second
  harmonic from the next term, which is quadratic in the probe field (its
  relative amplitude is about the ratio of probe to pump field).  The default
  ``oversample=6`` puts the Nyquist frequency at three times the probe
  carrier, above that harmonic, so band-limited (sinc) interpolation of these
  samples rebuilds the densely sampled signal.  Do not go down to
  ``oversample=4``: that puts the Nyquist frequency exactly on the second
  harmonic.

  For an 800 nm pump and a 700 nm probe on hydrogen, the default uses 209
  delays against 1063 with ``fast=False``.  Each signal evaluation is 5.7x
  faster (9.7 s against 55.2 s), and the fast samples rebuild the full
  signal to 1.4e-4 of its peak; ``oversample=4`` misses by 1.6e-2
  (``benchmarks/RESULTS_tiptoe_fast.md``).  This is the setting for fits
  that recompute the signal many times, such as reconstructing a response
  function from measured scans.
* ``fast=False``, the default for ``PumpProbe`` in ``"general"`` mode:
  :math:`\omega_{\max} = \max(\omega_{\mathrm{pump}}, \omega_{\mathrm{probe}}, E_g)`.
  :math:`E_g` is usually the largest of the three, so this grid has several
  times more delays.  Use it when the probe is strong enough to act
  nonlinearly, which puts harmonics of the probe frequency into the signal.

The same flag sets the window of ionization moments, which is what each delay
costs: every moment in the window is evaluated, and its excursion time
:math:`T` runs until :math:`t \pm T` leaves the window.
:meth:`~gasfir.pulses.PumpProbe.time_window` takes the window from the pulse
durations:

* ``fast=True``: the pump's interval plus ``PUMP_PROBE_MARGIN_AU`` (20 a.u.) on
  each side.  A weak probe does not ionize on its own, so nothing happens away
  from the pump.
* ``fast=False``: the union of the pump and the probe at every delay, so a
  strong probe is never cut off.  On a long delay scan this window is several
  times wider than the pump.

For the 800 nm / 700 nm example the weak-probe window is 4.2x faster per
evaluation than the earlier default (the pump's interval doubled).  Against a
window that cuts off neither pulse, its largest error is 6.6e-4 of the
signal's peak, against 7.2e-4 for the earlier default.  That error sits at
delays where the probe straddles the window's edge and the signal is near
zero; where the signal is large the error is 1.8e-5
(``benchmarks/RESULTS_tiptoe_window.md``).  Pass your own ``grid`` to
``precompute`` to override the window.

* **TIPTOE** (:class:`~gasfir.pulses.TIPTOE`, or ``PumpProbe(..., mode="tiptoe")``) uses
  collinear polarization (``n_pol=1``) and computes the differential ionization
  yield :math:`S_{\mathrm{TIPTOE}}(\tau) = P(\mathrm{pump} + \mathrm{probe}(\tau)) - P(\mathrm{pump})`.
* **NPS** (:class:`~gasfir.pulses.NPS`, or ``PumpProbe(..., mode="nps")``) embeds the pump
  along :math:`\hat{x}` and the probe along :math:`\hat{y}` (``n_pol=2``) and
  evaluates the residual drift current

  .. math::

     J_i(\tau) = \int_{-\infty}^{\infty} \Gamma(t_b; \tau)\,
         \sum_j (M^{-1})_{ij}\, A_j(t_b; \tau)\, \mathrm{d}t_b,

  where :math:`(M^{-1})_{ij}` defaults to :math:`\delta_{ij}/m_{\mathrm{eff}}` or
  accepts any custom anisotropic inverse effective-mass tensor ``inv_mass``.

.. code-block:: python

   from gasfir import NPS, TIPTOE, create_pulse

   pump  = create_pulse(800.0, 1e14, 0.0, 2.0)
   probe = create_pulse(800.0, 1e11, 0.0, 4.0)

   tiptoe = TIPTOE(pump, probe)
   delays = tiptoe.return_delay_array(oversample=8)
   s_tiptoe = tiptoe.signal("H_diabatic", delays)

   nps = NPS(pump, probe)
   delays_sio2 = nps.return_delay_array(oversample=8)
   j_probe = nps.signal("SiO2_Ulmic", delays_sio2, gate_only=True)

.. note::

   ``dT_for_pulses`` takes, for each pulse, the wavelength at the p90 point of
   its cumulative power spectrum and keeps the smallest step, so a blue
   component that carries enough of the energy lowers ``dT``.  At
   the default ``target`` this changes nothing for optical pulses, since the
   cap :data:`~gasfir.grids.DT_MAX` applies above about 150 nm (see below).

Choosing dt and dT
------------------

``dt`` spaces the ionization moments; ``dT`` spaces the excursion times, and
**``dt`` must be an integer multiple of ``dT``**.  That is not a convenience: the
kernel gathers field samples by integer offset from each ionization moment, so a
non-integer ratio has no meaning.

Let the spectrum choose ``dT``:

.. code-block:: python

   from gasfir.grids import dT_for_pulses

   dT = dT_for_pulses([pulse], dt=2.0, target=1e-3)

The required step scales as :math:`\lambda^{0.409}` over 200--1200 nm (measured
with ``benchmarks/probe_dT_wavelength_scaling.py``).  ``dT_for_pulses`` halves
that law for safety and caps the result at :data:`~gasfir.grids.DT_MAX`
(0.0625 a.u.), which keeps a small ``a1`` resolved (see the warning below).  At
the default ``target`` the cap wins above about 150 nm, so optical and infrared
pulses all get 0.0625; the wavelength law decides only for a tighter ``target``
or shorter wavelengths.

.. warning::

   ``dT`` also has to resolve ``a1``.  The ``term0`` factor peaks at ``T = 0``
   with half-width ``a1``, so once ``a1 < dT`` the peak falls between grid points
   and :math:`\chi^2` becomes a property of the grid rather than of ``a1``:
   measured, an identical 2.36e9 for every ``a1`` from 0.125 down to 1e-12,
   against 3.4e4 at ``a1 = 3.5``.  Refining to ``dT = 0.03125`` brings
   ``a1 = 0.125`` back to 3.53e4.  If a fit puts ``a1`` below about ``4 dT``, the
   result is an artefact -- check it with a finer grid.
