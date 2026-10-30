Parameters
==========

What each one does
------------------

The kernel is

.. math::

   f(t,T) = (i\pi)^{3/2}\, a_0\, \mathrm{term0}^{3/2+a_4}\,
            \exp\!\big[\phi(t,T)\big],
   \qquad \mathrm{term0} = \frac{i}{T + i a_1}

=========  ====================================================================
``E_g``    Ionization potential or bandgap, atomic units.  Typically fixed for
           atoms or bounded within a window around the direct gap at :math:`\Gamma`
           for solids.
``a0``     Overall normalisation (stored **per atom** in
           :mod:`~gasfir.parameter_sets`).  A pure multiplicative amplitude.
``a1``     Tunnelling-time constant.  Sets the width of the ``term0`` peak at
           ``T = 0``, which is why it interacts with ``dT`` (see
           :doc:`pulses`).  Must be strictly positive: ``a1 = 0`` makes
           ``term0`` a ``0/0`` at ``T = 0``, which *is* on the grid.
``a2``     Weight of the first real damping term.
``a3``     Weight of the second.  Strongly negative values turn damping into
           growth and overflow ``exp()``; the edge moves with ``a1``, because
           what overflows is the ``a1 a3`` product.
``a4``     An extra power of ``term0``, i.e. a Coulomb-like correction.  Below
           ``a4 = -1.5`` the pre-exponential *grows* with ``T`` instead of
           decaying, leaving only phase damping to hold the integral together.
``a5``     Multiplier of the ``vv`` term in the numerator.  Almost always 1.
``a6``     Multiplier of the ``uu`` term.  Almost always 1.
=========  ====================================================================

``m_eff`` (effective mass) and ``alpha_pol`` (static polarisability, driving the
Stark shift) are also on :class:`~gasfir.KernelParams` rather than outside it,
so that ``jax.grad`` can reach them.

Published values and crystal normalization
------------------------------------------

Published parameter sets live in :mod:`~gasfir.parameter_sets` and can be
retrieved via :func:`~gasfir.get_parameters` (with direct conversion to
:class:`~gasfir.KernelParams` via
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
``"per_angstrom3"`` without ambiguity:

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

In addition, :mod:`~gasfir.atomic_data` provides NIST ground-state first
ionization potentials for all 118 elements via
:func:`~gasfir.get_ionization_potential` (resolving published parameter-set names
first, then NIST symbols/names, then simulation dataset keys).

.. important::

   ``H_TDSE``, ``H_TDSE_diabatic``, and ``H_diabatic`` resolve to the **same
   medium**.  ``H_SFA`` was fitted to SFA data and gives 95% RMS error against
   TDSE targets, so picking the wrong row does not merely degrade a fit -- it
   invalidates the comparison.

   Note also that ``a1`` is 3.5 in all three hydrogen rows and 4.4 for argon.
   That is the signature of a *held constant*, not a fitted value: the published
   atomic sets fit ``a0``, ``a2`` and ``a3`` with ``a1`` and ``a4`` fixed.

Why fitting a1 and a4 changes everything
----------------------------------------

Freeing ``a1`` and ``a4`` gives a better fit -- 13.5% RMS against 21.1% with
``a1, a4`` held fixed on the hydrogen TDSE set -- but the two extra directions are
precisely the degenerate ones:

=========================  ==============
pair                       correlation
=========================  ==============
:math:`\log_{10}a_0`, a4    **+0.98**
a1, a2                      **-0.97**
:math:`\log_{10}a_0`, a1     +0.85
=========================  ==============

The first is structural: the prefactor is :math:`a_0\,\mathrm{term0}^{1.5+a_4}`,
so :math:`\log a_0` and :math:`a_4` trade along a straight line.  With ``a4``
free there is nothing to pin the amplitude, and a sampler run without an upper
bound took ``a0`` to :math:`1.8\times10^4` -- five decades above the published
6.5 -- at no cost in :math:`\chi^2`.

What the data actually determines is the combination

.. math::

   0.483\,\log_{10} a_0 - 0.876\,a_4 = 0.802 \pm 0.048

to 6%, and almost nothing about either alone.  A single number for ``a0`` is only
meaningful with ``a4`` attached.

.. tip::

   Breaking that degeneracy needs data spanning a wider range of ``term0``
   magnitude -- more than one intensity or duration.  Fitting a wavelength scan at
   fixed intensity and fixed pulse length cannot separate them, however many
   points it has.

Bounds, and how strictly they hold
----------------------------------

A hard bound asserts a value is *impossible*, which is rarely what is meant.
``Parameter.taper`` makes strictness a dial: ``0`` is a hard wall, a width ``w``
makes going ``w`` past the edge cost 1 in :math:`\chi^2`, and ``inf`` ignores the
bound entirely.

.. code-block:: python

   from gasfir.retrieval import apply_bound_taper

   # 5% of each box width past the edge costs 1 in chi2 -- but keep the physical
   # limits hard, whatever the rest does.
   params = apply_bound_taper(params, 0.05, only=["log10_a0", "a2"])

Keep hard: ``a1 > 0`` (a ``0/0``), ``a4 >= -1.5`` (the decay/growth boundary),
and ``a3``'s floor (``exp()`` overflow).  Softening ``a3`` sent 56% of CMA-ES
evaluations non-finite, because the search went straight to ``a3 ~ -8.7`` with
``a1 ~ 50``.
