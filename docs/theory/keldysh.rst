GASFIR and the published rates
==============================

The result
----------

**GASFIR contains Keldysh exactly.**  In the SFA limit (:math:`a_1 \to 0`,
:math:`\alpha_\mathrm{pol} = 0`), putting a monochromatic field through the
kernel and reducing by saddle point returns

.. math::
    \operatorname{Re}\phi(0, T_s) = -\frac{2I_p}{\omega} f(\gamma),
    \qquad
    f(\gamma) = \Big(1 + \tfrac{1}{2\gamma^2}\Big)\operatorname{arcsinh}\gamma
                - \frac{\sqrt{1+\gamma^2}}{2\gamma},

which is Keldysh's exponent, not an approximation to it.  This matters for a
practical reason: it means every deviation from Keldysh is attributable to a
*specific* GASFIR parameter, so a fitted parameter set can be read as physics
instead of as curve fitting.

Away from that limit, Keldysh's saddle condition :math:`\sinh s = \gamma`
generalises to

.. math::
    \sinh^2 s + \beta \sinh 2s = \gamma^2,
    \qquad \beta \equiv a_1 a_2 \omega,

with a closed-form exponent :math:`f(\gamma, \beta)` that reduces to
:math:`f(\gamma)` identically at :math:`\beta = 0`.  One extra dimensionless
number separates the two theories at the field crest.

:math:`\beta` is not small.  For fitted atomic parameter sets at 800 nm it runs
about 0.4-0.7, the same order as :math:`\gamma` over the usual experimental
range, so GASFIR is **not** a perturbation of Keldysh there.

What each parameter does
------------------------

=========  ==============================================================
parameter  effect on the exponent
=========  ==============================================================
``a1``,    Enter only through :math:`\beta = a_1a_2\omega`.  The leading
``a2``     effect is a constant :math:`+2I_p a_1 a_2`, degenerate with
           ``a0``; the first *field-dependent* effect is
           :math:`O(\beta^2)` and has the Tong--Lin form.
``a3``     **Invisible at the crest** -- :math:`\xi_2 \propto \sin^2\omega t`
           vanishes at :math:`t = 0`.  It acts only away from the field
           maximum, so it shows up in the cycle average and not in the
           crest exponent.
``a4``     Changes the pre-exponential power of :math:`T_s`.  This is the
           slot ADK fills with its Coulomb factor -- see :doc:`coulomb`.
=========  ==============================================================

Where the working is
--------------------

``derivations/keldysh_derivation.py`` writes out every algebraic step by hand in
LaTeX *and* checks each one with SymPy.  There are 29 checks; the script prints
PASS/FAIL per step and aborts the build on any failure, so the document cannot be
produced containing a wrong step.

.. code-block:: bash

   python derivations/keldysh_derivation.py            # writes .tex and .pdf
   python derivations/keldysh_derivation.py --no-pdf

The output, ``derivations/keldysh_derivation.pdf``, goes further than the
Keldysh comparison alone.  It states each published rate in full before comparing
-- Keldysh, ADK, PPT, Tong--Lin -- derives the phase-dependent (Yudin-Ivanov)
exponent rather than only the peak, and gives a term-by-term comparison against
Yudin-Ivanov with a normalisation dictionary.  Its conclusions:

* **Against Keldysh:** the exponents are identical.
* **Against ADK:** the exponent matches; the prefactor cannot.  ADK cannot supply
  GASFIR's absolute normalisation -- fitted and ADK-matched ``a0`` differ by
  about 3x, and the data usually sits at :math:`\gamma \sim 1` where neither ADK
  nor the quasi-static limit is valid.  Matching in the tunnelling limit and
  applying it at :math:`\gamma \sim 1` is not sound.
* **Against Tong--Lin:** the form matches, the size does not.

The functions
-------------

:mod:`gasfir_jax.keldysh` implements all of it numerically, so the correspondence
can be *measured* rather than trusted:
:func:`~gasfir_jax.keldysh.gasfir_keldysh_f` returns GASFIR's own
:math:`f(\gamma)`, :func:`~gasfir_jax.keldysh.gasfir_f_closed` the closed form
above, and :func:`~gasfir_jax.keldysh.gasfir_beta` the one parameter that
separates them.  See :doc:`../api/keldysh`.
