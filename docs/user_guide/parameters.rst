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
``E_g``    Ionization potential, atomic units.  Not fitted -- it is a property
           of the medium and is known.
``a0``     Overall normalisation.  A pure multiplicative amplitude.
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
Stark shift) are also on :class:`~gasfir_jax.KernelParams` rather than outside it,
so that ``jax.grad`` can reach them.

Published values
----------------

From legacy's ``_parameter_store``:

================  ==========  ==========  ==========  ==========  ==========
medium            ``a0``      ``a1``      ``a2``      ``a3``      ``a4``
================  ==========  ==========  ==========  ==========  ==========
``H_diabatic``     6.5146      3.5         3.4130      3.1902      -0.5
``H_SFA``          3.3766      3.5         2.0358      0.2757       0
``H_QS``           2.8370      3.5         3.8752      --          -0.5
``Ar_SAE``        16.4         4.4         2.8         2.6         --
================  ==========  ==========  ==========  ==========  ==========


.. important::

   ``H_TDSE`` and ``H_diabatic`` are the **same medium**.  ``H_SFA`` was fitted to
   SFA data and gives 95% RMS error against TDSE targets, so picking the wrong row
   does not merely degrade a fit -- it invalidates the comparison.

   Note also that ``a1`` is 3.5 in all three hydrogen rows and 4.4 for argon.
   That is the signature of a *held constant*, not a fitted value: legacy fits
   ``a0``, ``a2`` and ``a3`` with ``a1`` and ``a4`` fixed.

Why fitting a1 and a4 changes everything
----------------------------------------

Freeing ``a1`` and ``a4`` gives a better fit -- 13.5% RMS against legacy's 21.1%
on the hydrogen TDSE set -- but the two extra directions are precisely the
degenerate ones:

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

   from gasfir_jax.retrieval import apply_bound_taper

   # 5% of each box width past the edge costs 1 in chi2 -- but keep the physical
   # limits hard, whatever the rest does.
   params = apply_bound_taper(params, 0.05, only=["log10_a0", "a2"])

Keep hard: ``a1 > 0`` (a ``0/0``), ``a4 >= -1.5`` (the decay/growth boundary),
and ``a3``'s floor (``exp()`` overflow).  Softening ``a3`` sent 56% of CMA-ES
evaluations non-finite, because the search went straight to ``a3 ~ -8.7`` with
``a1 ~ 50``.
