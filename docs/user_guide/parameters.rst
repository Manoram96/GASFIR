Parameters
==========

What each one does
------------------

The rate is the one-sided kernel integral
:math:`\Gamma(t) = 2\operatorname{Re}\int_0^\infty f(t,T)\,e^{\phi(t,T)}\,\mathrm{d}T`
with the pre-exponential and phase

.. math::

   f(t,T) &= (i\pi)^{3/2}\, a_0\, \Theta^{3/2+a_4}
             \sum_{jk} E_j(t{+}T)\, M_{jk}\, E_k(t{-}T),
   \qquad \Theta = \frac{i}{T + i a_1},
   \\[4pt]
   \phi(t,T) &= i\,T\Big(2E_g + \overline{A^2} - \bar A^2\Big)
       + \tfrac{i}{2}\,\alpha\,\Delta\!\!\int\!\! E^2
       - a_1\Big(a_2\,\xi_1 + a_3\,\xi_2\,\frac{T}{T + i a_1}\Big)
       - \tfrac{3i\pi}{4},

where :math:`\xi_1 = |\mathbf{u}|^2/4` (drift of the freed electron across the
excursion, :math:`\mathbf{u} = \mathbf{A}(t{+}T) - \mathbf{A}(t{-}T)`) and
:math:`\xi_2 = |\mathbf{v}|^2/4` (non-adiabatic deviation of the boundary
values from the window average).  The full statement of the model, including
the polarization matrix :math:`M_{jk}` and the mass-weighted field moments, is
in :doc:`../theory/model`.

=========  ====================================================================
``E_g``    Ionization potential or bandgap, atomic units.  Typically fixed for
           atoms or bounded within a window around the direct gap at :math:`\Gamma`
           for solids.
``a0``     Overall normalisation (stored **per atom** in
           :mod:`~gasfir.parameter_sets`).  A pure multiplicative amplitude.
``a1``     Tunnelling-time constant.  Sets the width of the :math:`\Theta` peak
           at ``T = 0``, which is why it interacts with ``dT`` (see
           :doc:`pulses`).  Must be strictly positive: ``a1 = 0`` makes
           :math:`\Theta` a ``0/0`` at ``T = 0``, which *is* on the grid.
``a2``     Weight of the drift damping :math:`\xi_1` in the phase.
``a3``     Weight of the non-adiabatic damping :math:`\xi_2`, which vanishes at
           the field maximum and acts between field maxima.  Strongly negative
           values
           turn damping into growth and overflow ``exp()``; the edge moves
           with ``a1``, because what overflows is the ``a1 a3`` product.
``a4``     An extra power of :math:`\Theta`, i.e. a Coulomb-like correction.
           Below ``a4 = -1.5`` the pre-exponential *grows* with ``T`` instead
           of decaying, leaving only phase damping to hold the integral
           together.
=========  ====================================================================

``m_eff`` (effective mass) and ``alpha_pol`` (static polarisability, driving the
Stark shift) are also on :class:`~gasfir.kernel.KernelParams` rather than outside it,
so that ``jax.grad`` can reach them.  The numerator weights ``a5`` and ``a6``
(on the :math:`vv` and :math:`uu` terms of :math:`M_{jk}`) default to 1, are
held there by every published set, and can simply be omitted.

Published values and crystal normalization
------------------------------------------

Published parameter sets live in :mod:`~gasfir.parameter_sets` and can be
retrieved via :func:`~gasfir.parameter_sets.get_parameters` (with direct conversion to
:class:`~gasfir.kernel.KernelParams` via
:meth:`~gasfir.parameter_sets.ParameterSet.to_kernel_params`):

.. code-block:: python

   from gasfir import get_parameters

   pset = get_parameters("SiO2_Ulmic")
   kparams = pset.to_kernel_params()
   a0_per_cell  = pset.a0_in("per_cell")
   a0_per_bohr3 = pset.a0_in("per_bohr3")

Every published set stores ``a0`` **per atom**, paired with a
:class:`~gasfir.normalization.Cell` for crystalline solids so ``a0`` can be
converted between ``"per_atom"``, ``"per_cell"``, ``"per_bohr3"``, and
``"per_cm3"`` without ambiguity:

==================  ==========  ==========  ==========  ==========  ==========  ==========  ==========
medium              ``E_g``     ``a0``      ``a1``      ``a2``      ``a3``      ``a4``      ``m_eff``
==================  ==========  ==========  ==========  ==========  ==========  ==========  ==========
``H_diabatic``      0.50000     6.5146      3.5         3.4130      3.1902      -0.5        1.0
``H_SFA``           0.50000     3.3766      3.5         2.0358      0.2757      0.0         1.0
``H_QS``            0.50000     2.8370      3.5         3.8752      0.0         -0.5        1.0
``Ar_SAE``          0.57915     16.4        4.4         2.8         2.6         0.0         1.0
``He_Hacc5``        0.90356     0.82        2.0         3.26        0.38        0.0         1.0
``Ne_Hacc4_QS``     0.79246     0.93168     1.9131      4.1697      0.0         -0.02901    1.0
``K_QS``            0.15952     0.82829     8.1432      6.0         0.0         -2.7671     1.0
``Rb_QS``           0.15351     0.83824     8.5494      6.0         0.0         -2.7973     1.0
``Cs_QS``           0.14310     1.1012      10.1019     6.0         0.0         -2.7408     1.0
``Fr_QS``           0.14967     1.0073      9.2829      6.0         0.0         -2.7418     1.0
``SiO2_Ulmic``      0.34700     1.6438      1.5         0.8         -5.68       0.0         0.235
``SiO2_TBmBJ``      0.36600     3.3333      1.015       4.0         -30.0       0.0         0.260
``Diamond_TBmBJ``   0.23500     13.3955     14.0        1.7         -3.0        0.0         0.115
``Si_TBmBJ``        0.10800     3379.25     25.7        -0.32       7.7         0.0         0.080
==================  ==========  ==========  ==========  ==========  ==========  ==========  ==========

Note: ``Si_TBmBJ`` is marked ``verified=False`` in :mod:`~gasfir.parameter_sets` due to an unresolved normalization discrepancy and should not be used for quantitative predictions without refitting.

In addition, :mod:`~gasfir.atomic_data` provides NIST ground-state first
ionization potentials for all 118 elements via
:func:`~gasfir.atomic_data.get_ionization_potential` (resolving published parameter-set names
first, then NIST symbols/names, then simulation dataset keys).

.. important::

   ``H_TDSE``, ``H_TDSE_diabatic``, and ``H_diabatic`` resolve to the **same
   medium**.  ``H_SFA`` represents the diabatic SFA model of hydrogen without
   Coulomb corrections; it gives 95% RMS error against TDSE targets.
