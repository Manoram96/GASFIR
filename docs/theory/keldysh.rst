Comparison with quasi-static and cycle-averaged theories
========================================================

This page derives the GASFIR rate for a monochromatic field by steepest
descent and compares it with the Keldysh, ADK, PPT, Tong--Lin and
Yudin--Ivanov theories.  The comparison is made at the field maximum: in
Keldysh's cycle-averaged rate the exponent is that of the field maximum, and
the average over the cycle changes only the prefactor.

On this page :math:`f(\gamma, \beta)` is the exponent function defined below;
the pre-exponential of the kernel, written :math:`f(t, T)` in :doc:`model`, is
written :math:`F(t, T)`, so that :math:`K = F e^{\phi}`.

Monochromatic derivation at the field maximum
---------------------------------------------

Starting from the monochromatic moments in :doc:`model` with field
:math:`E(t) = E_0\cos\omega t`, vector potential
:math:`A(t) = -A_0\sin\omega t` (:math:`A_0 = E_0/\omega`), and cycle phase
:math:`\theta = \omega t`, the field maxima are at :math:`\theta = 0`.  At
:math:`\theta = 0`, both
:math:`\bar A` and :math:`v` carry a factor of :math:`\sin\theta` and vanish
identically:

.. math::
    \bar A\big|_{\theta=0} = 0, \qquad
    v\big|_{\theta=0} = 0, \qquad
    \xi_2\big|_{\theta=0} = 0, \qquad
    \xi_1\big|_{\theta=0} = A_0^2\sin^2(\omega T),

while (taking :math:`m_\mathrm{eff} = 1`, :math:`\alpha_\mathrm{pol} = 0`, and
writing :math:`I_p \equiv E_g`) the second moment reduces to

.. math::
    \overline{A^2}\big|_{\theta=0} = \frac{A_0^2}{2}\left(1 - \frac{\sin 2\omega T}{2\omega T}\right).

Because :math:`\xi_2 = 0` at :math:`\theta = 0`, the parameter :math:`a_3` drops
out completely at the field maximum.  Dropping the constant imaginary shift
:math:`-3i\pi/4` (which combines with :math:`(i\pi)^{3/2}` in the pre-exponential into the
real factor :math:`\pi^{3/2}`, see below) and substituting :math:`T\,\overline{A^2}\big|_{\theta=0} = \frac{1}{2}A_0^2\big(T - \frac{\sin 2\omega T}{2\omega}\big)`,
the phase at :math:`\theta = 0` is

.. math::
    \phi(0, T) = i\left[2I_p T + \frac{A_0^2}{2}\left(T - \frac{\sin 2\omega T}{2\omega}\right)\right]
                 - a_1 a_2 A_0^2\sin^2(\omega T).

Differentiating with respect to :math:`T` using

.. math::
    \frac{\mathrm{d}}{\mathrm{d}T}\left(T - \frac{\sin 2\omega T}{2\omega}\right)
    = 1 - \cos(2\omega T) = 2\sin^2(\omega T),
    \qquad
    \frac{\mathrm{d}}{\mathrm{d}T}\sin^2(\omega T) = \omega\sin(2\omega T),

gives the phase derivative

.. math::
    \frac{\mathrm{d}\phi}{\mathrm{d}T} = i\left[2I_p + A_0^2\sin^2(\omega T)\right]
                                         - a_1 a_2 \omega A_0^2 \sin(2\omega T).

Saddle-point equation in imaginary time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tunneling corresponds to a purely imaginary excursion half-time, so we rotate
:math:`T = i\tau` with real :math:`\tau > 0`.  Using the hyperbolic identities

.. math::
    \sin(ix) = i\sinh x
    \quad\Longrightarrow\quad
    \sin^2(i\omega\tau) = -\sinh^2(\omega\tau),
    \qquad
    \sin(2i\omega\tau) = i\sinh(2\omega\tau),

every term in :math:`\mathrm{d}\phi/\mathrm{d}T` acquires a common factor of
:math:`i`:

.. math::
    \frac{\mathrm{d}\phi}{\mathrm{d}T}\bigg|_{T = i\tau}
    = i\Big[2I_p - A_0^2\sinh^2(\omega\tau) - a_1 a_2\omega A_0^2\sinh(2\omega\tau)\Big].

The bracket is real, so the saddle condition is a real equation in
:math:`\tau`.  Setting :math:`\mathrm{d}\phi/\mathrm{d}T = 0` and dividing
through by :math:`A_0^2` yields

.. math::
    \sinh^2(\omega\tau) + a_1 a_2\omega\,\sinh(2\omega\tau) = \frac{2I_p}{A_0^2}.

Since :math:`A_0 = E_0/\omega`, the right-hand side is the squared Keldysh
parameter:

.. math::
    \frac{2I_p}{A_0^2} = \frac{2I_p\omega^2}{E_0^2}
    = \left(\frac{\omega\sqrt{2I_p}}{E_0}\right)^{\!2} \equiv \gamma^2.

Introducing the dimensionless tunneling time :math:`s \equiv \omega\tau` and the
dimensionless GASFIR damping parameter :math:`\beta \equiv a_1 a_2\omega` (since
:math:`a_1` has dimensions of time and :math:`a_2` is dimensionless), the
stationary-phase condition takes the dimensionless form

.. math::
    \sinh^2 s + \beta \sinh 2s = \gamma^2,
    \qquad
    \gamma \equiv \frac{\omega\sqrt{2I_p}}{E_0},
    \qquad
    \beta \equiv a_1 a_2 \omega,
    \qquad
    s \equiv \omega\tau.

For :math:`\beta \ge 0` (:math:`a_2 \ge 0`) the left side rises
monotonically from 0 to :math:`\infty`, so there is exactly one root
:math:`s > 0`.

Evaluating the exponent at the saddle point
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Substituting :math:`T_s = i\tau` back into :math:`\phi(0, T)` and using
:math:`i(i\tau) = -\tau`, :math:`\sin(2i\omega\tau) = i\sinh(2\omega\tau)`, and
:math:`\sin^2(i\omega\tau) = -\sinh^2(\omega\tau)`, all factors of :math:`i`
cancel so that :math:`\phi(0, T_s)` is purely real:

.. math::
    \phi(0, i\tau)
    = -\left[2I_p\tau + \frac{A_0^2}{2}\left(\tau - \frac{\sinh(2\omega\tau)}{2\omega}\right)\right]
      + a_1 a_2 A_0^2\sinh^2(\omega\tau).

To match Keldysh's normalization :math:`W \propto \exp\!\big[-(2I_p/\omega)\,f\big]`,
we factor out :math:`-(2I_p/\omega)`:

.. math::
    f(\gamma, \beta) \equiv -\frac{\omega}{2I_p}\,\phi(0, T_s)
    = \frac{\omega}{2I_p}\left[
        2I_p\tau + \frac{A_0^2}{2}\left(\tau - \frac{\sinh(2\omega\tau)}{2\omega}\right)
        - a_1 a_2 A_0^2\sinh^2(\omega\tau)
    \right].

Substituting :math:`\tau = s/\omega`, :math:`a_1 a_2 = \beta/\omega`, and
:math:`A_0^2 / (2I_p) = 1/\gamma^2` term by term:

* :math:`\dfrac{\omega}{2I_p}\,(2I_p\tau) = \omega\tau = s`,
* :math:`\dfrac{\omega}{2I_p}\,\dfrac{A_0^2}{2}\,\tau = \dfrac{\omega\tau}{2\gamma^2} = \dfrac{s}{2\gamma^2}`,
* :math:`-\dfrac{\omega}{2I_p}\,\dfrac{A_0^2}{2}\,\dfrac{\sinh(2\omega\tau)}{2\omega} = -\dfrac{\sinh 2s}{4\gamma^2}`,
* :math:`-\dfrac{\omega}{2I_p}\,a_1 a_2 A_0^2\sinh^2(\omega\tau) = -\dfrac{a_1 a_2\omega}{\gamma^2}\sinh^2 s = -\dfrac{\beta\sinh^2 s}{\gamma^2}`.

Collecting the four terms gives the closed-form GASFIR exponent
(:func:`~gasfir.keldysh.gasfir_f_closed`):

.. math::
    f(\gamma, \beta)
    = s + \frac{s}{2\gamma^2} - \frac{\sinh 2s}{4\gamma^2} - \frac{\beta\sinh^2 s}{\gamma^2},

where :math:`s(\gamma, \beta)` solves :math:`\sinh^2 s + \beta\sinh 2s = \gamma^2`.

Exact reduction to Keldysh (:math:`\beta = 0`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When :math:`\beta = 0` (either :math:`a_1 \to 0` or :math:`a_2 = 0`), the
saddle-point equation simplifies to :math:`\sinh s = \gamma`, so

.. math::
    s = \operatorname{arcsinh}\gamma,
    \qquad
    \cosh s = \sqrt{1 + \gamma^2},
    \qquad
    \sinh 2s = 2\sinh s\cosh s = 2\gamma\sqrt{1+\gamma^2}.

Substituting into :math:`f(\gamma, 0)` yields Keldysh's exponent exactly:

.. math::
    \begin{aligned}
    f(\gamma, 0)
    &= \operatorname{arcsinh}\gamma + \frac{\operatorname{arcsinh}\gamma}{2\gamma^2}
       - \frac{2\gamma\sqrt{1+\gamma^2}}{4\gamma^2}
    \\
    &= \left(1 + \frac{1}{2\gamma^2}\right)\operatorname{arcsinh}\gamma
       - \frac{\sqrt{1+\gamma^2}}{2\gamma}
    \equiv f_K(\gamma),
    \end{aligned}

with the standard adiabatic tunneling (:math:`\gamma \ll 1`) and multiphoton
(:math:`\gamma \gg 1`) limits:

.. math::
    \begin{aligned}
    f_K(\gamma) &\xrightarrow{\gamma \ll 1} \frac{2\gamma}{3} - \frac{\gamma^3}{15} + O(\gamma^5)
    \implies -\frac{2I_p}{\omega} f_K(\gamma) \to -\frac{2(2I_p)^{3/2}}{3E_0},
    \\
    f_K(\gamma) &\xrightarrow{\gamma \gg 1} \ln(2\gamma) - \frac{1}{2}.
    \end{aligned}

Full steepest-descent rate at the field maximum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because the kernel is conjugate-symmetric in :math:`T`, the half-line integral
:math:`2\operatorname{Re}\int_0^\infty F(t, T)e^{\phi(t, T)}\mathrm{d}T = \int_{-\infty}^\infty F(t, T)e^{\phi(t, T)}\mathrm{d}T`
is evaluated by steepest descent across the full Gaussian peak at :math:`T_s = i s/\omega`:

.. math::
    r_\mathrm{GASFIR}(E_0)
    = \operatorname{Re}\left[
        F(0, T_s)\,e^{\phi(0, T_s)}\sqrt{\frac{2\pi}{-\phi''(0, T_s)}}
    \right].

Differentiating :math:`\mathrm{d}\phi/\mathrm{d}T` once more gives
:math:`\phi''(0, T) = i A_0^2\omega\sin(2\omega T) - 2 a_1 a_2\omega^2 A_0^2\cos(2\omega T)`,
which at :math:`T_s = i s/\omega` is real and negative:

.. math::
    \phi''(0, T_s) = -A_0^2\omega\left(\sinh 2s + 2\beta\cosh 2s\right) < 0.

Evaluating the pre-exponential ingredients at :math:`T_s = i\tau = i s/\omega`
gives

.. math::
    \Theta_s = \frac{i}{i\tau + i a_1} = \frac{1}{s/\omega + a_1},
    \qquad
    E(\pm T_s) = E_0\cos(is) = E_0\cosh s,
    \qquad
    \xi_1(0, T_s) = -A_0^2\sinh^2 s,

while the phase constant :math:`-3i\pi/4` combines with :math:`(i\pi)^{3/2}` to
give a real prefactor :math:`(i\pi)^{3/2} e^{-3i\pi/4} = \pi^{3/2}`.  The
:math:`a_5` term of the pre-exponential drops out, because :math:`\xi_2 = 0` at
:math:`\theta = 0`.  Collecting all factors, the steepest-descent rate at the
field maximum is

.. math::
    \begin{aligned}
    r_\mathrm{GASFIR}(E_0) = \pi^{3/2} a_0\, \Theta_s^{3/2 + a_4}\,
        &E_0^2\cosh^2 s\, \left(2\Theta_s + 4 a_6 A_0^2\sinh^2 s\right)
        \\
        &\times \sqrt{\frac{2\pi}{A_0^2\omega\left(\sinh 2s + 2\beta\cosh 2s\right)}}\,
        \exp\!\left[-\frac{2I_p}{\omega}f(\gamma, \beta)\right].
    \end{aligned}

At 800 nm the published hydrogen and noble-gas sets have
:math:`\beta \approx 0.4\text{--}0.8` and the alkali sets (K, Rb, Cs, Fr)
have :math:`\beta \approx 2.8\text{--}3.5`.  Both are comparable to or larger
than :math:`\gamma` at typical strong-field intensities, so GASFIR is not a
small perturbation around :math:`f_K(\gamma)`.

Perturbative expansion in :math:`\beta` and parameter roles
-----------------------------------------------------------

At small :math:`\beta`, :math:`f(\gamma, \beta)` depends on :math:`\beta` both
explicitly and implicitly through :math:`s(\gamma, \beta)`.  Because
:math:`s(\gamma, \beta)` is defined by stationarity of :math:`\phi`,
:math:`\partial f/\partial s = 0` (the envelope theorem), so the first total
derivative reduces to the explicit partial derivative:

.. math::
    \frac{\mathrm{d}f}{\mathrm{d}\beta}
    = \frac{\partial f}{\partial\beta} + \underbrace{\frac{\partial f}{\partial s}}_{=0}\frac{\mathrm{d}s}{\mathrm{d}\beta}
    = -\frac{\sinh^2 s}{\gamma^2}
    \xrightarrow{\beta \to 0} -1,

using :math:`\sinh s = \gamma` at :math:`\beta = 0`.  Differentiating the saddle
equation :math:`\sinh^2 s + \beta\sinh 2s = \gamma^2` with respect to
:math:`\beta` gives
:math:`\sinh(2s)\,\big(\mathrm{d}s/\mathrm{d}\beta\big|_{\beta=0} + 1\big) = 0`,
so :math:`\mathrm{d}s/\mathrm{d}\beta\big|_{\beta=0} = -1` and

.. math::
    \frac{\mathrm{d}^2 f}{\mathrm{d}\beta^2}\bigg|_{\beta=0}
    = -\frac{\sinh 2s}{\gamma^2}\frac{\mathrm{d}s}{\mathrm{d}\beta}\bigg|_{\beta=0}
    = \frac{2\gamma\sqrt{1+\gamma^2}}{\gamma^2}
    = \frac{2\sqrt{1+\gamma^2}}{\gamma}.

Expanding to second order in :math:`\beta` therefore gives

.. math::
    f(\gamma, \beta) = f_K(\gamma) - \beta + \beta^2\frac{\sqrt{1+\gamma^2}}{\gamma} + O(\beta^3).

The ratio of the second-order to the first-order term is
:math:`\beta\sqrt{1+\gamma^2}/\gamma`, so the expansion requires
:math:`\beta \ll \gamma/\sqrt{1+\gamma^2}`.  The tunneling-limit form of the
:math:`O(\beta^2)` term below also requires :math:`\gamma \ll 1`; together,
:math:`\beta \ll \gamma \ll 1`.

The first-order term shifts the exponent by
:math:`+(2I_p/\omega)\beta = +2I_p a_1 a_2`, which depends on neither the
field amplitude nor the frequency and is therefore absorbed into the overall
normalization :math:`a_0`.  The second-order term contributes
:math:`-\frac{2I_p}{\omega}\beta^2\frac{\sqrt{1+\gamma^2}}{\gamma} \xrightarrow{\gamma\ll 1} -\kappa a_1^2 a_2^2 E_0`
(:math:`\kappa = \sqrt{2I_p}`), a correction to the tunnelling exponent that
is linear in :math:`E_0`, of the same form as the empirical barrier-suppression
term of Tong and Lin.  This holds only for :math:`\beta \ll \gamma \ll 1`.

================  ==============================================================
parameter         effect on the monochromatic rate
================  ==============================================================
``a0``            Overall scale; absorbs the :math:`O(\beta)` shift of the
                  exponent.
``a1``, ``a2``    Enter the exponent through :math:`\beta = a_1 a_2 \omega`.
                  The :math:`O(\beta)` shift :math:`+2I_p a_1 a_2` is
                  degenerate with ``a0``; the leading field-dependent change is
                  :math:`O(\beta^2)`, linear in :math:`E_0` for
                  :math:`\gamma \ll 1`.
``a3``            Its :math:`\xi_2` term vanishes at the field maxima
                  (:math:`\xi_2 \propto \sin^2\theta`), so it changes the
                  sub-cycle width and the cycle-averaged rate, not
                  :math:`f(\gamma, \beta)`.
``a4``            Raises the pre-exponential power to
                  :math:`\Theta_s^{3/2 + a_4}`, with
                  :math:`\Theta_s = (\tau + a_1)^{-1}`.
``a5``            Multiplies :math:`\xi_2` in the pre-exponential, so it acts
                  only away from the field maxima.
``a6``            Weights the :math:`\xi_1` term of the pre-exponential at the
                  field maximum.
================  ==============================================================

Sub-cycle phase dependence and Yudin--Ivanov
--------------------------------------------

At any cycle phase :math:`\theta`, the identities

.. math::
    \left(A_+ - \bar A\right)^2 + \left(A_- - \bar A\right)^2 = 2(\xi_1 + \xi_2),
    \qquad
    \frac{\mathrm{d}}{\mathrm{d}T}\Big[T\left(2I_p + \overline{A^2} - \bar A^2\right)\Big]
    = 2I_p + \xi_1 + \xi_2,

hold for any waveform.  Setting :math:`\partial_T\phi = 0` therefore gives,
for any waveform (with :math:`m_\mathrm{eff} = 1`, :math:`\alpha_\mathrm{pol} = 0`),

.. math::
    i\left(2I_p + \xi_1 + \xi_2\right) = a_1 a_2\,\partial_T\xi_1
    + a_1 a_3\,\partial_T\!\left(\xi_2\frac{T}{T + i a_1}\right),

For the monochromatic field in the SFA limit (:math:`a_1 \to 0`) this
reduces to

.. math::
    \begin{aligned}
    \xi_1 + \xi_2 = -2I_p
    \quad\Longleftrightarrow\quad
    &\cos^2\theta\,\sin^2(\omega T)
    \\
    &+ \sin^2\theta\left(\cos\omega T - \frac{\sin\omega T}{\omega T}\right)^{\!2}
    = -\gamma^2.
    \end{aligned}

For :math:`\theta \neq 0`, :math:`T_s` acquires a nonzero real part, analogous to
the complex birth time in the Yudin--Ivanov theory.  Expanding around
:math:`\theta = 0` in :math:`x = \sin^2\theta` gives the leading sub-cycle
coefficient

.. math::
    \begin{aligned}
    \frac{\mathrm{d}f}{\mathrm{d}(\sin^2\theta)}\bigg|_{\theta=0}
    = \frac{1}{\gamma^2}\Bigg[
        &\frac{\sinh 2s}{2} - \frac{\sinh^2 s}{s} + \beta\sinh^2 s
        \\
        &+ \beta_3\left(\cosh s - \frac{\sinh s}{s}\right)^{\!2}
          \frac{s}{s + \alpha_1}
    \Bigg],
    \end{aligned}

where :math:`\beta_3 \equiv a_1 a_3 \omega` and :math:`\alpha_1 \equiv a_1 \omega`.
Thus :math:`a_3` enters the exponent at first order in :math:`\sin^2\theta`.  In
the SFA limit (:math:`\beta = \beta_3 = 0`, :math:`s = \operatorname{arcsinh}\gamma`),
this reduces to

.. math::
    \frac{\mathrm{d}f}{\mathrm{d}(\sin^2\theta)}\bigg|_{\theta=0}^{\mathrm{SFA}}
    = \frac{\sqrt{1+\gamma^2}}{\gamma} - \frac{1}{\operatorname{arcsinh}\gamma}
    \xrightarrow{\gamma \to 0} \frac{\gamma}{3},

reproducing the adiabatic static-tunneling expansion
:math:`-\frac{2\kappa^3}{3E_0\cos\theta} \simeq -\frac{2\kappa^3}{3E_0}\big(1 + \frac{1}{2}\sin^2\theta\big)`.

With the normalization :math:`\Phi(\gamma, \theta) = \gamma^2 f(\gamma, \theta)`
of Yudin and Ivanov, the two theories coincide in the SFA limit
(:math:`a_1 \to 0`) at :math:`\theta = 0` and as :math:`\gamma \to 0`.  Away
from the field maxima at finite :math:`\gamma` they differ, because
Yudin--Ivanov evaluates the action at the instantaneous momentum
:math:`p = -A(t)`, which gives a saddle condition algebraic in
:math:`\sin\omega t'` with a closed-form solution, whereas
GASFIR's length-gauge SFA origin evaluates it at the excursion-averaged
stationary momentum :math:`p = -\bar A` (yielding the transcendental condition
above).

Comparison with Keldysh, ADK, PPT, and Tong--Lin
------------------------------------------------

.. list-table::
   :header-rows: 1

   * - theory
     - exponent
     - pre-exponential scaling
   * - Keldysh
     - :math:`f_K(\gamma)`
     - convention-dependent
   * - GASFIR
     - :math:`f(\gamma, \beta)`
     - not a power law in :math:`E_0`
   * - ADK
     - :math:`f_K(\gamma\to 0) = \frac{2}{3}\gamma`
     - :math:`F^{-(2n^* - |m| - 1)}`
   * - PPT
     - :math:`f_K(\gamma)`
     - :math:`\big(F\sqrt{1+\gamma^2}\big)^{-(2n^* - |m| - 1)}`
   * - Tong--Lin
     - :math:`\frac{2}{3}\gamma + \alpha\frac{Z^2 \omega F}{2 I_p^2\kappa^3}`
     - as ADK

The exponent column is the function :math:`f` in
:math:`W \propto \exp[-(2I_p/\omega) f]`; :math:`F` is the field amplitude.

GASFIR reduces to Keldysh's exponent at :math:`\beta = 0`;
:math:`\beta = a_1 a_2\omega` measures the departure from it.

Its tunnelling exponent agrees with ADK as :math:`\gamma \to 0` (and with
Keldysh and PPT at :math:`\beta = 0`), but its pre-exponential does not
reproduce the Coulomb factor of ADK or PPT, and no diabatic Coulomb correction
does.  :math:`a_4` is the closest analogue: in the static limit,
:math:`a_4 = |m| - 2n^* - 2` gives the rate the same power of :math:`E_0` as
ADK's Coulomb factor (:func:`~gasfir.keldysh.adk_matching_a4`).  Away from that
limit the match is lost, because :math:`a_4` enters through
:math:`\Theta_s = (\tau + a_1)^{-1}`.  In the tunnelling limit at
:math:`\beta = 0`, where :math:`\tau = \kappa/E_0`, its logarithmic field
slope is

.. math::
    \frac{\mathrm{d}\ln\Theta_s}{\mathrm{d}\ln E_0} = \frac{\tau}{\tau + a_1}.

Matching ADK's power law would need :math:`\tau \gg a_1`
(:math:`\gamma \gg a_1\omega`) together with :math:`\gamma \ll 1`, which
leaves no window for the fitted parameter sets (for argon at 800 nm,
:math:`a_1\omega \approx 0.25`).  No term in :math:`r_\mathrm{GASFIR}`
generates PPT's non-adiabatic :math:`\sqrt{1+\gamma^2}` prefactor either.

The :math:`O(\beta^2)` term of :math:`f(\gamma, \beta)` has the form of
Tong and Lin's empirical suppression, linear in :math:`E_0`, with coefficient
:math:`\alpha_\mathrm{eff} = \frac{1}{2}a_1^2 a_2^2\kappa^6` (for
:math:`Z = 1`, :func:`~gasfir.keldysh.tong_lin_alpha_equivalent`).  The
correspondence needs :math:`\beta \ll \gamma \ll 1`.  The fitted sets have
larger :math:`\beta` (see `Full steepest-descent rate at the field
maximum`_), so the two share the form but not the fitted constants.

Numerical T-integral vs. saddle-point and cycle-averaged rates
--------------------------------------------------------------

GASFIR provides two ways to evaluate the excursion half-time integral:

1. Numerical quadrature on the real axis
   (:func:`gasfir.observables.ionization_rate`) integrates the two-time
   kernel :math:`K(t, T) = F(t, T)\,e^{\phi(t, T)}` over real excursion
   half-times :math:`T \in [0, T_{\max}]` on a finite pulse grid,

   .. math::
       \Gamma(t) = 2\operatorname{Re}\int_0^{T_{\max}} F(t, T)\,e^{\phi(t, T)}\,\mathrm{d}T,

   with no asymptotic or monochromatic approximation.  To compare against a
   cycle-averaged theory, :math:`\Gamma(t)` is evaluated on a multi-cycle
   flat-top pulse and averaged over a central optical period
   :math:`t \in [-\pi/\omega, \pi/\omega]`.
2. The saddle-point (steepest-descent) reduction
   (:func:`gasfir.keldysh.instantaneous_rate`,
   :func:`gasfir.keldysh.cycle_averaged_rate`) assumes an infinite
   monochromatic wave :math:`E(t) = E_0\cos\theta`, deforms the :math:`T` contour into
   the upper complex half-plane (:math:`\operatorname{Im} T > 0`) through the
   stationary-phase root :math:`\partial_T \phi(\theta, T_s(\theta)) = 0`, and
   evaluates the local Gaussian integral around :math:`T_s(\theta)`:

   .. math::
       \Gamma_\mathrm{SPA}(\theta) = \operatorname{Re}\!\left[\,
           F\big(\theta, T_s(\theta)\big)\,e^{\phi(\theta, T_s(\theta))}
           \sqrt{\frac{2\pi}{-\partial_T^2\phi\big(\theta, T_s(\theta)\big)}}
       \,\right],
       \qquad
       \bar W_\mathrm{SPA} = \frac{2}{\pi}\int_0^{\pi/2} \Gamma_\mathrm{SPA}(\theta)\,\mathrm{d}\theta.

Tunnelling and intermediate regimes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the barrier action :math:`|\operatorname{Re}\phi(T_s)| = (2E_g/\omega)f(\gamma, \beta)`
is large and the tunneling time is shorter than the optical period, the
real-axis :math:`T` integral is dominated by the single isolated saddle point
:math:`T_s(\theta)` near the field maxima.  On a multi-cycle flat-top pulse
(e.g., hydrogen ``H_QS`` at 800 nm, :math:`10^{14}\,\mathrm{W/cm^2}`,
:math:`\gamma \approx 1.07`), :func:`~gasfir.keldysh.cycle_averaged_rate`
agrees with the cycle-averaged grid integral to about 1 % (the test allows
5 %).

Short wavelengths: the saddle continuation breaks down
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluating the cycle-averaged saddle-point rate requires analytically
continuing the stationary point :math:`T_s(\theta)` from the field maximum
(:math:`\theta = 0`) across the quarter cycle to the field node (:math:`\theta = \pi/2`)
(:func:`~gasfir.keldysh.rate_vs_theta`).  At short wavelengths (large
:math:`\beta = a_1 a_2 \omega`), this analytic continuation breaks down before
reaching :math:`\theta = \pi/2`, terminating at a cutoff phase
:math:`\theta^* < \pi/2`.

Because the saddle-point rate cannot be evaluated past :math:`\theta^*`, the
cycle average truncates the integral at :math:`\theta^*`, and
:func:`gasfir.keldysh.cycle_averaged_rate_with_bound` quantifies the breakdown
by bounding the omitted fraction of the cycle average from the monotonic decay
of :math:`\Gamma_\mathrm{SPA}(\theta)` away from :math:`\theta = 0`:

.. math::
    \mathrm{tail\_bound} = \frac{\Gamma_\mathrm{SPA}(\theta^*)\,\big(\pi/2 - \theta^*\big)}
                                {\int_0^{\theta^*} \Gamma_\mathrm{SPA}(\theta)\,\mathrm{d}\theta}.

For hydrogen (``H_QS``) at 800 nm and :math:`10^{14}` W/cm², ``tail_bound`` is
below :math:`10^{-3}`.  It grows with :math:`\beta`, so it is larger at short
wavelengths and for the sets with large :math:`a_1 a_2` (argon at 200 nm has
:math:`\beta \approx 2.8`).  The numerical grid integral
(:func:`~gasfir.observables.ionization_rate`) integrates
directly along the real :math:`T` axis without analytic continuation or root
finding, and therefore remains well-behaved at short wavelengths.

Long wavelengths: one saddle or many
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a periodic field, the stationary-phase condition :math:`\partial_T\phi = 0`
in principle possesses an infinite series of equivalent saddle points shifted by
half optical cycles (:math:`\operatorname{Re} T_s \approx n\pi/\omega`,
:math:`n = 0, 1, 2, \dots`).  The two times :math:`t \pm T` of the kernel are
ionization times, so a saddle at :math:`\operatorname{Re} T \approx n\pi/\omega`
pairs ionization bursts :math:`n` optical cycles apart.  These saddles describe
interference between bursts, not returning trajectories; the kernel contains no
rescattering.  A complete saddle-point evaluation
would sum coherently over all of these saddle points, whose inter-cycle
interference produces multiphoton channel-closing oscillations whenever the
ponderomotively shifted threshold :math:`E_g + U_p` crosses an integer multiple
of the photon energy (:math:`E_g + U_p = N\omega`).  The saddle-point routines
in :mod:`gasfir.keldysh`, however, retain only the single :math:`n = 0` primary
saddle and drop all :math:`n \ge 1` saddles.

Conversely, for an idealized, infinitely long monochromatic wave the drift
damping :math:`\xi_1(0, T) = A_0^2\sin^2(\omega T)` vanishes at every
:math:`T_n = n\pi/\omega`, and the window around :math:`T_n` contributes to
the direct real-axis :math:`T` integral with magnitude
:math:`\propto T_n^{-(3/2 + a_4)}`.  The integral therefore converges
absolutely only for :math:`a_4 > -1/2`.  For :math:`-3/2 < a_4 \le -1/2` it
converges only through the oscillating phase between windows, and not at
channel closings; for :math:`a_4 \le -3/2` (the alkali sets) it diverges.
For a finite laser pulse, however, the pulse
envelope cuts off the integral at large :math:`T`, while the real-axis
integration across the half-cycles within the pulse includes the inter-cycle
interference that a saddle-point treatment would get by summing the saddles.

So at long wavelengths the saddle-point rate :math:`\Gamma_\mathrm{SPA}`,
which keeps only the :math:`n = 0` saddle, gives the smooth single-excursion
envelope without channel-closing structure.  The grid integral over a finite
pulse includes the interference of the bursts within the pulse: the factor
:math:`E(t+T)\,E(t-T)` ends the :math:`T` integral after the cycles the pulse
contains, so the channel-closing structure appears with the contrast of a pulse
of that length.  Restricting the real-axis integral to the first half-cycle,
:math:`T \in [0, \pi/\omega]`, keeps only the :math:`n = 0` window and is the
counterpart of :math:`\Gamma_\mathrm{SPA}`.

Field zero crossings
~~~~~~~~~~~~~~~~~~~~

In the saddle-point approximation, as the instantaneous field approaches a node
(:math:`\theta \to \pi/2`, :math:`E(t) = E_0\cos\theta \to 0`), the tunneling
time diverges (:math:`\operatorname{Im} T_s \to \infty`) and the local saddle
rate vanishes exponentially.  :func:`~gasfir.keldysh.instantaneous_rate` sets
the rate to zero once :math:`|E(t)| \le 10^{-2} E_0` (``FIELD_CUTOFF``), where
it is exponentially negligible, and also returns zero for any saddle on the
unphysical mirror branch (:math:`\operatorname{Im} T_s \le 0`).
:func:`~gasfir.quasistatic.monochromatic_rate` has no cutoff; it returns zero
only where :math:`E(t) = 0` exactly.

By contrast, the numerical grid integral at ionization moment :math:`t` couples
the electric field at the two endpoints :math:`t - T` and :math:`t + T` through
the product :math:`E(t+T)\,E(t-T)`.  Even when the instantaneous field at the
midpoint vanishes (:math:`E(t) = 0`), excursion half-times :math:`T > 0` reach
into the adjacent half-cycles where :math:`E(t \pm T) \neq 0`.  This gives a
small non-zero :math:`\Gamma` at the field nodes, which can have either sign
(the sub-cycle rate of the kernel need not be positive) and is absent from the
local saddle-point rate.

Implementation in :mod:`gasfir.keldysh`
---------------------------------------

:mod:`gasfir.keldysh` evaluates these quantities by Newton iteration on the
monochromatic phase (:func:`gasfir.quasistatic.phase_from_moments`), with
derivatives from automatic differentiation and continuation in :math:`\theta`
for the sub-cycle rate:
:func:`~gasfir.keldysh.gasfir_keldysh_f` computes the effective exponent from
the numerical saddle point, :func:`~gasfir.keldysh.gasfir_f_closed` evaluates
the closed form :math:`f(\gamma, \beta)`, :func:`~gasfir.keldysh.gasfir_beta`
returns :math:`\beta = a_1 a_2 \omega`, and
:func:`~gasfir.keldysh.cycle_averaged_rate` integrates the sub-cycle rate over
the quarter cycle :math:`\theta \in [0, 0.995\,\pi/2]` by continuation in
:math:`\theta` and multiplies by :math:`2/\pi`, which uses the evenness and
:math:`\pi`-periodicity of the rate in :math:`\theta`.  Phases where the
saddle continuation fails contribute zero, so the result omits the tail beyond
the last converged phase :math:`\theta^*`; that tail grows with :math:`\beta`.
:func:`~gasfir.keldysh.cycle_averaged_rate_with_bound` returns the same average
together with a bound on the omitted fraction.  See :doc:`../api/keldysh` for
the full API.  The identities and expansions on this page are checked with
SymPy in ``derivations/keldysh_derivation.py`` in the source repository; the
derivation is written out in ``derivations/keldysh_derivation.pdf``.
