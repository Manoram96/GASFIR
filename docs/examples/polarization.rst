Polarization: linear, elliptical, and crystal directions
========================================================

You give the polarization of a pulse; GASFIR works out how many field
components it needs.

* A linear pulse, along ``[1, 0, 0]``, ``[1, 1, 0]``, ``[1, 1, 1]`` or any other
  direction, is one-dimensional and runs on the scalar kernel.  Crystal mass
  and polarizability tensors are projected onto the field direction,
  :math:`m_{\mathrm{eff}}^{-1} = \hat{\mathbf{e}}^T \mathbf{M}^{-1} \hat{\mathbf{e}}`,
  which gives the same result as the full tensor calculation
  (:ref:`automatic-dimension-reduction`).
* An elliptical or circular field sweeps out a plane and runs on the 2-D tensor
  kernel.  Any ``ellipticity`` other than 0 selects it.

``n_pol``, the number of field components, is inferred, so you do not need to
pass it:

.. code-block:: python

   from gasfir import create_circular_pulse, create_elliptical_pulse, create_pulse

   # 1. Linear pulses along crystal directions (scalar kernel):
   p_100 = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 0, 0])
   p_111 = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 1, 1], cell="SiO2_TBmBJ")

   # 2. Elliptical pulse in the xy plane, major axis rotated by angle_deg:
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

   # Rates and probabilities, with the grid built automatically:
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

   For circular polarization GASFIR reproduces the qualitative behaviour: the
   rate follows the envelope, not the sub-cycle oscillation.  Do not rely on
   the total probability quantitatively.  The published parameter sets were
   fitted to linearly polarized pulses, and GASFIR has no long-range Coulomb
   potential, whose effect on the electron's motion matters more in a rotating
   field.

In a :class:`~gasfir.pulses.SumOfPulses`, collinear pulses stay 1-D and
cross-polarized pulses become 2-D or 3-D.  Crystal frames and the tensor
projection are described in :doc:`../user_guide/pulses`.
