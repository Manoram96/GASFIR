Getting started
===============

Sub-cycle ionization rate and probability from a pulse
------------------------------------------------------

The most important output of GASFIR is the **time-dependent sub-cycle ionization
rate** :math:`\Gamma(t)`, along with the integrated **total ionization
probability** :math:`P = 1 - \exp\!\left(-\int \Gamma(t)\,\mathrm{d}t\right)`.

In the simplest case, you only need a pulse and a medium—you do not need to
construct a time grid or precompute field integrals yourself.
:func:`~gasfir.rate_from_pulse` and :func:`~gasfir.probability_from_pulse` (or
equivalently :func:`~gasfir.ionization_rate` and
:func:`~gasfir.ionization_probability`) handle everything automatically:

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

Called with no argument, :func:`~gasfir.get_parameters` lists the available
materials; with a name it returns that published, fitted set, and
:meth:`~gasfir.parameter_sets.ParameterSet.to_kernel_params` is the explicit
conversion to the kernel's parameter pytree (done for you when you pass the
set, or just its name, to any rate function):

.. code-block:: pycon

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
   P = probability_from_pulse(pulse, params)      # 1.064600e-02

You can also pass the medium name directly as a string
(``rate_from_pulse(pulse, "H_diabatic", return_time=True)`` and
``probability_from_pulse(pulse, "H_diabatic")``) or call the methods directly on
the pulse object -- and overlay the rate on the driving field:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   t, rate = pulse.ionization_rate("H_diabatic", return_time=True)
   P       = pulse.ionization_probability("H_diabatic")      # 1.064600e-02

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

The ionization bursts sit at the field maxima and narrow as the instantaneous
field weakens -- the sub-cycle structure that a cycle-averaged rate throws away.

Because the entire calculation runs inside JAX, both the sub-cycle rate and the
total probability are differentiable with respect to any pulse or medium
parameter (intensity, CEP, FWHM, delay, or :math:`a_0 \ldots a_6`):

.. code-block:: python

   import jax

   dP_dI = jax.grad(
       lambda I: probability_from_pulse(create_pulse(800.0, I, 0.0, 2.0), params)
   )(1e14)   # 5.169048e-16 per W/cm^2

Differentiation does not stop at named parameters: the **sampled waveform
itself** is a differentiable input.  Hand the field samples to
:class:`~gasfir.DataPulse` inside the differentiated function and ``jax.grad``
returns the sensitivity of any output -- the total probability, or the rate at
one ionization moment -- to the field at every sample time, finite everywhere
(no NaNs to mask):

.. code-block:: python

   import jax.numpy as jnp
   from gasfir import DataPulse, Grid, ionization_probability, ionization_rate, prepare

   base   = create_pulse(800.0, 1e14, 0.0, 2.0)
   t0, t1 = base.time_interval()
   t_s    = jnp.linspace(t0, t1, 1185)            # sample times (static)
   E_s    = base.electric_field(t_s)              # field samples (differentiable)
   grid   = Grid(t_min=float(t0), t_max=float(t1), dt=2.0, dT=0.25)

   def probability_of(E_samples):
       fields = prepare(DataPulse(t_s, E=E_samples), grid)
       return ionization_probability(fields, grid, params)

   def rate_at_maximum(E_samples):
       fields = prepare(DataPulse(t_s, E=E_samples), grid)
       return ionization_rate(fields, grid, params)[len(grid.t_grid) // 2]

   dP_dE = jax.grad(probability_of)(E_s)          # one reverse pass each,
   dG_dE = jax.grad(rate_at_maximum)(E_s)           # ~2 s on a laptop CPU

.. image:: ../_static/gs_drate_dfield.png
   :alt: Sensitivity of the total ionization probability and of the rate at the field maximum to the electric field at every sample time
   :align: center

The probability is sensitive to the field around the field maxima, with
sign-alternating lobes on the neighbouring half-cycles; the rate at the
field maximum only
responds to the field within the short tunnelling window around its own
ionization moment.  (The raw per-sample gradient carries a sample-scale comb
from the quadrature and interpolation stencils; the figure shows the physical,
smooth part -- the response to a narrow Gaussian field perturbation,
:math:`\sigma = 5` a.u. -- which is one ``np.convolve`` away.)

Pulse options at a glance
-------------------------

GASFIR provides a family of differentiable pulse representations (see :doc:`pulses`
for full details):

* **Cosine-power envelope** (:class:`~gasfir.CosNPulse` / :func:`~gasfir.create_pulse`)
  -- standard :math:`\cos^N` pulse specified by wavelength (nm), peak intensity
  (:math:`\mathrm{W/cm^2}`), CEP (rad), and intensity FWHM in optical cycles.
  Supports linear (``n_pol=1``), elliptical/circular (``n_pol=2``,
  ``ellipticity``), and 3-D (``n_pol=3``) polarization.
* **Flat-top envelope** (:class:`~gasfir.FlatTopPulse` /
  :func:`~gasfir.create_flattop_pulse`) -- constant-amplitude plateau with smooth
  :math:`\sin^2` turn-on and turn-off ramps.
* **Flat-frequency / sinc pulse** (:class:`~gasfir.FlatFrequencyPulse`, alias
  :class:`~gasfir.SincPulse`) -- Tukey-windowed sinc electric field corresponding to
  a flat-top spectrum up to ``bandwidth_au``.
* **Arbitrary / measured waveforms** (:class:`~gasfir.DataPulse`) -- takes a
  sampled vector potential :math:`A(t)` on a uniform grid and interpolates it with
  cubic Hermite splines so the field and its integrals remain smooth and
  differentiable.
* **Multi-colour & delayed combinations** (:class:`~gasfir.SumOfPulses`,
  :class:`~gasfir.PolarizedPulse`) -- coherently superimpose any combination of
  pulses with per-pulse ``delays``, ``cep_shifts``, and polarization vectors.
* **Pump--probe setups** (:class:`~gasfir.PumpProbe`, :class:`~gasfir.TIPTOE`,
  :class:`~gasfir.NPS`) -- vectorised delay scans with bandgap-aware Nyquist delay
  sampling.

Pump--probe example: TIPTOE
---------------------------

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

Comparing materials & computational efficiency: ``prepare``, ``ionization_rate``, and ``ionization_probability``
----------------------------------------------------------------------------------------------------------------

Calling :func:`~gasfir.rate_from_pulse` or :func:`~gasfir.probability_from_pulse`
directly is ideal when a pulse only needs to be evaluated for a single medium,
because it builds the time grid and integrates the pulse's vector potential and
electric field on the fly.

When you want to **compare multiple materials** (such as ``"Argon_SAE"`` and
``"H_diabatic"``) under the **exact same laser pulse**, recomputing the pulse's
field integrals for each medium is unnecessary work.  Instead, precompute the
grid and field integrals **once** with :class:`~gasfir.Grid` and
:func:`~gasfir.prepare`, and pass the cached ``fields`` to
:func:`~gasfir.ionization_rate` and :func:`~gasfir.ionization_probability`:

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
or thousands of optimiser steps on a fixed pulse or dataset (see :doc:`retrieval`
for full details on parameter fitting).

Here the four objects play distinct roles:

* **Pulse** -- defines :math:`\mathbf{A}(t)` in time.
* **Grid** (:class:`~gasfir.Grid`) -- the ``(T, t)`` lattice of ionization moments
  ``t`` (spaced by ``dt``) and excursion half-times ``T`` (spaced by ``dT``).
  ``dt`` must be an integer multiple of ``dT`` so the kernel can gather field
  samples at :math:`t \pm T` by integer index offset.
* **Fields** (:func:`~gasfir.prepare`) -- precomputes :math:`\mathbf{A}`,
  :math:`\mathbf{E}`, :math:`\int \mathbf{A}\,\mathrm{d}t`,
  :math:`\int A_i A_j\,\mathrm{d}t`, and :math:`\int E_i E_j\,\mathrm{d}t` on the
  dense grid once.
* **KernelParams** (:class:`~gasfir.KernelParams`) -- the medium parameters
  evaluated by the compiled ``(n_T, n_t)`` kernel hot loop.

Batching many pulses at once
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can pass a list of arbitrary pulse objects (even mixing different pulse shapes)
directly to :func:`~gasfir.ionization_rate_batch` and
:func:`~gasfir.ionization_probability_batch`.  If you do not supply a
:class:`~gasfir.Grid`, a shared grid covering all pulses in the list (with
``dT="auto"``, set by the shortest spectral wavelength in the batch and capped
at :data:`~gasfir.grids.DT_MAX`) is
created automatically:

.. code-block:: python

   from gasfir import (
       SincPulse,
       create_flattop_pulse,
       create_pulse,
       ionization_probability_batch,
       ionization_rate_batch,
       prepare_batch,
   )

   pulses = [
       create_pulse(800.0, 1e14, 0.0, 2.0),
       create_flattop_pulse(800.0, 5e13, 0.0, 1.0, 2.0),
       SincPulse(1e14, bandwidth_au=0.057, time_window_au=400.0),
   ]

   # Direct evaluation (shared grid built automatically):
   t, rates = ionization_rate_batch(pulses, "H_diabatic", return_time=True)
   P        = ionization_probability_batch(pulses, "H_diabatic")

When evaluating the same pulse list across many parameter sets (e.g. during an
optimisation or parameter sweep), precompute and stack the fields once with
:func:`~gasfir.prepare_batch` (optionally passing an explicit ``grid``):

.. code-block:: python

   fields_batch, grid = prepare_batch(pulses, dt=2.0, dT="auto")
   rates = ionization_rate_batch(fields_batch, grid, params, chunk_size="auto")
   P     = ionization_probability_batch(fields_batch, grid, params, chunk_size="auto")

For tabular measurement or TDSE datasets, :func:`~gasfir.datasets.build_dataset`
also accepts either a DataFrame (with columns ``wavel``, ``intens``, ``cep``,
``FWHM_OC``, ``Y``) or a list of arbitrary pulse objects:

.. code-block:: python

   from gasfir.datasets import build_dataset

   ds = build_dataset(table, dt=2.0, dT="auto")
   P  = ionization_probability_batch(ds.fields, ds.grid, params, chunk_size="auto")

``dT="auto"`` picks the excursion step from the pulses' own power spectrum, but
never coarser than :data:`~gasfir.grids.DT_MAX` (0.0625 a.u.), which keeps a small
``a1`` resolved.  At the default accuracy target the cap is the binding limit
for any wavelength above about 150 nm, so for optical and infrared pulses
``"auto"`` gives 0.0625.  ``chunk_size="auto"`` sizes the ``vmap`` batch from
the machine's available memory.  See
:doc:`retrieval` for full details.

Polarization: linear, elliptical, and crystal directions
--------------------------------------------------------

In GASFIR, defining polarization is dead simple: you only define the physical
quantities, and the computational dimension is inferred automatically.

* **Linear polarization along any direction**: Whether pointing along ``[1, 0, 0]``,
  ``[1, 1, 0]``, or an arbitrary 3-D direction like ``[1, 1, 1]``, linear pulses are
  purely one-dimensional in space.  GASFIR runs them through the fast **1-D scalar
  kernel** while projecting crystal mass and polarizability tensors exactly
  along the field direction (:math:`m_{\mathrm{eff}}^{-1} = \hat{\mathbf{e}}^T \mathbf{M}^{-1} \hat{\mathbf{e}}`).
* **Elliptical and circular polarization**: An elliptical field traces out a 2-D
  plane in time.  Setting ``ellipticity != 0`` automatically promotes the pulse
  to the **2-D tensor kernel**.

You **never** need to configure or pass internal dimension arguments (like ``n_pol``):

.. code-block:: python

   from gasfir import create_circular_pulse, create_elliptical_pulse, create_pulse

   # 1. Linear pulse along arbitrary crystal directions (executes as fast 1-D scalar):
   p_100 = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 0, 0])
   p_111 = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 1, 1], cell="SiO2_TBmBJ")

   # 2. Elliptical pulse in the (001) plane (or with arbitrary rotation angle):
   p_ellip = create_elliptical_pulse(
       wavelength_nm=800.0,
       intensity_Wcm2=1.2e14,
       cep=0.0,
       fwhm_cycles=2.0,
       ellipticity=0.3,   # minor-to-major amplitude ratio (0 = linear, 1 = circular)
       angle_deg=45.0,    # rotates major axis by 45 degrees in the xy plane
   )

   # 3. Circular pulse (right-handed or left-handed):
   p_circ = create_circular_pulse(800.0, 1.2e14, 0.0, 2.0, handedness="right")

   # Calculate rates and probabilities directly without manual grid or dimension setup:
   P_lin   = p_111.ionization_probability("SiO2_TBmBJ")
   P_circ  = p_circ.ionization_probability("H_diabatic")
   t, rate = p_ellip.ionization_rate("H_diabatic", return_time=True)

At equal peak *intensity*, the three polarization states drive very different
sub-cycle dynamics -- the linear pulse ionizes in sharp bursts at the field maxima,
the circular pulse at a steady envelope-following rate (and, carrying the same
intensity in two components, a larger total probability):

.. image:: ../_static/gs_polarization.png
   :alt: Field traces of linear, elliptical and circular 800 nm pulses, and the sub-cycle ionization rates and total probabilities they produce in hydrogen
   :align: center

.. warning::

   For circular polarization GASFIR gets the *phenomenology* right -- the rate
   tracks the pulse envelope rather than the sub-cycle oscillation -- but the
   predicted total probability should not be trusted quantitatively between
   roughly 300 and 900 nm: the circular benchmarks disagree with reference
   data there because of Coulomb corrections that GASFIR's SFA-inspired
   formulation does not carry.

When combining multiple pulses with :class:`~gasfir.SumOfPulses`, collinear pulses
remain 1-D, while cross-polarized pulses automatically promote to 2-D or 3-D.
See :doc:`pulses` for in-depth details on crystal frames and tensor projections.
