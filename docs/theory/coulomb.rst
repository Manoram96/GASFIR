The Coulomb tail
================

Neither Keldysh nor GASFIR carries the long-range Coulomb tail.  ADK and PPT add
it as a prefactor :math:`(2\kappa^3/F)^{2n^*-|m|-1}`.  The obvious question is
whether GASFIR should carry it explicitly instead of leaving it to ``a4``.

It was tried, twice, and the answer is **no** -- but not for the reason the
one-line summary suggests, so the reasoning is recorded here.  The code is parked
on the ``archive/coulomb`` branch (15 files, 8 commits) precisely so this is not
attempted again from scratch:

.. code-block:: bash

   git checkout archive/coulomb -- derivations/COULOMB_STATUS.md
   git log --oneline main..archive/coulomb

Attempt 1: the Schwinger representation
---------------------------------------

Represent the Coulomb factor :math:`\kappa^{-2n_C}` by

.. math::
    \frac{1}{X^\nu} = \frac{1}{\Gamma(\nu)}
        \int_0^\infty \mathrm{d}\lambda\, \lambda^{\nu-1} e^{-\lambda X},

which unfreezes :math:`a_1 \to a_1 + 2\lambda` and evaluates the kernel at
:math:`N` quadrature nodes.

**Discarded on cost.**  Measured at 12x the stable kernel at ``n_quad = 8`` in a
batched retrieval.  Note the trap: a *single-pulse* probe suggests only 2.6x.
The batched path is memory-bandwidth bound, so the single-pulse number
understates the real cost by a factor of five, and benchmarking the wrong shape
would have made this look affordable.  A large constant factor for a correction
of a few percent does not pay.

It did leave one structural insight: :math:`a_1` **is a frozen Schwinger
parameter**, :math:`a_1 = 2\lambda`.  That is why unfreezing it reproduces a
Coulomb power, and why ``a4`` looks like its frozen shadow.

Attempt 2: the closed-form Coulomb phase
-----------------------------------------

The insight above says the correction must be *analytic* to be worth having.
Deriving the r-dependent Coulomb phase in the action along the momentum-saddle
trajectory -- which closes, :math:`r(t_-) = r(t_+) = 0`, because the momentum
saddle :math:`p = -\bar{A}` is already a GASFIR quantity -- the regularised
integral turns out to be **elementary**:

.. math::
    b = \sqrt{T^2 + 2r_0/E}, \qquad
    S_C = \frac{2Z}{Eb}\,\log\frac{b+T}{b-T}, \qquad
    \phi_C = i S_C .

:math:`r_0 = 1/\kappa` is *derived*, not fitted: it is the value for which the
tunnelling saddle reproduces PPT's :math:`(2\kappa^3/E)^{2n^*}` exactly.  Written
in quantities GASFIR already computes, the prefactor is finite at
:math:`T \to 0` and needs no separate regulator.

**Cost: one square root and one logarithm per grid point.  No quadrature.**  So
this version is affordable where the first was not.

Why it still does not earn its place
------------------------------------

Because ``a4`` is already doing almost all of it.  Splitting the effect for a
static field on hydrogen (:math:`\kappa = 1`):

======  =============  =========================  =================
``E``   saddle shift   exponent, bare saddle      residual factor
======  =============  =========================  =================
0.03    +6.5 %         -13.62                     0.851
0.05    +8.8 %         -5.67                      0.835
0.10    +12.6 %        -0.21                      0.822
0.15    +15.3 %        +1.34                      0.821
======  =============  =========================  =================

Adding :math:`\phi_C` at the bare saddle moves the exponent from -22.2 to -13.6
at :math:`E = 0.03` -- a factor of about 5400.  That entire enormous factor is a
pure power of :math:`\Theta = i/(T + ia_1)`, which is *exactly what* ``a4``
*already does*: it enters as :math:`\Theta^{3/2+a_4}`, and the Coulomb factor in
ADK/PPT is a power of the same object.

What ``a4`` genuinely cannot represent is the saddle *shift*, because a
prefactor cannot move a saddle.  That is the 0.851 to 0.821 column, and ``a0``
absorbs the roughly 18 % constant part of it.  **The identifiable new content is
the ~4 % drift across the field range.**

Consequences
------------

* **``a4`` is not superseded.**  It remains the phenomenological parameter it
  always was, so freeing it in a fit is legitimate.  That the recovered ``a4`` is
  large and nonzero is consistent with it already absorbing Coulomb physics.
* **A pure multiplicative Coulomb factor is unidentifiable from total yields.**
  Measured over the argon range, the factor is about 95 % constant (0.876, 5 %
  spread) while :math:`P` itself varies by 3000x.  Only the residual
  field-*dependent* part is ever fittable, and ``a0`` absorbs any constant
  rescaling exactly.  This is a property of the observable, not of a particular
  parameter point.
* **Held-out validation is the discriminating test**, and it has to be split on
  *intensity*.  Adding a free parameter always lowers training
  :math:`\chi^2`; a random split cannot see a prefactor correction, because a
  prefactor changes field scaling and ``a0`` absorbs the rest.  This is why
  :doc:`../user_guide/validation` stratifies rather than shuffles.

.. warning::

   The argon retrieval numbers produced during this work are **void**.  They were
   run at ``a1 = 4.4``, ``a3`` in (0, 6), ``a4 = 0``, against a recovered set of
   ``a0 = 20.163``, ``a1 = 0.824``, ``a2 = 6.598``, ``a3 = -0.495``,
   ``a4 = 4.000`` -- so ``a1`` was 5x too large, ``a4`` was 0 instead of 4, and
   the bounds *excluded the true negative* ``a3``.  The "``a3`` pins at its lower
   bound" observation was an artefact of that setup, and the conclusion drawn
   from it -- that ``a3`` can be dropped -- is withdrawn.

A separate hazard, unrelated to any of this: ``a4`` enters as
:math:`\Theta^{3/2+a_4}` with :math:`\Theta \sim i/T`, so below
:math:`a_4 = -1.5` the pre-exponential *grows* with :math:`T` and overflows.
That is why the fitting bounds floor ``a4`` at -1.5.
