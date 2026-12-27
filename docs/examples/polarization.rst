Polarization: linear, elliptical, and crystal directions
========================================================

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

``intensity_Wcm2`` is the intensity along the major axis, so at the same value
the circular pulse carries twice the total intensity of the linear one.  The
linear pulse ionizes in bursts at the field maxima.  The field magnitude of
the circular pulse stays at its peak value through each cycle, so it ionizes
at a rate that follows the envelope, and its total probability is larger
(0.087 against 0.024 for ``H_diabatic``):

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

When combining multiple pulses with :class:`~gasfir.pulses.SumOfPulses`, collinear pulses
remain 1-D, while cross-polarized pulses automatically promote to 2-D or 3-D.
See :doc:`../user_guide/pulses` for in-depth details on crystal frames and tensor projections.
