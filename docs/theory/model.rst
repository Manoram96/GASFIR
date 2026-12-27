The GASFIR model
================

This page states the model that :mod:`gasfir.kernel` evaluates, and its
static and monochromatic limits, which :mod:`gasfir.quasistatic` and
:mod:`gasfir.keldysh` compute.  The comparison with Keldysh and related
analytical theories is in :doc:`keldysh`.

The model
---------

GASFIR writes the sub-cycle ionization rate at ionization moment :math:`t` as
an integral over the excursion half-time :math:`T`,

.. math::
    \Gamma(t) = \int_{-\infty}^{\infty} K(t, T)\,\mathrm{d}T,

with a kernel of the form (for linear polarization, :math:`m_\mathrm{eff} = 1`
and :math:`\alpha_\mathrm{pol} = 0`; the general form is in `The phase`_
below)

.. math::
    K(t, T) = E_+ E_-\,
        \exp\!\Big\{ i T \big[\,2 E_g + \sigma_A^2(t,T)\,\big]\Big\}\, g(t, T),

where :math:`E_g` is the ionization potential (or band gap),
:math:`E_\pm = E(t \pm T)`, and the vector potential is defined by
:math:`E(t) = -A'(t)`.  The quantity in the exponent,

.. math::
    \sigma_A^2(t,T) =
        \frac{1}{2T}\int_{t-T}^{t+T} A^2(t')\,\mathrm{d}t'
        - \left(\frac{1}{2T}\int_{t-T}^{t+T} A(t')\,\mathrm{d}t'\right)^{\!2},

is the variance of the vector potential over the excursion window
:math:`[t-T,\, t+T]`.  It does not change when a constant is added to
:math:`A`, and for a long monochromatic pulse it is :math:`2U_p`, twice the
ponderomotive energy, so that :math:`2E_g + \sigma_A^2 \to 2(E_g + U_p)`.

The kernel is conjugate-symmetric in :math:`T`, so the code evaluates
:math:`\Gamma(t) = 2\operatorname{Re}\int_0^\infty K\,\mathrm{d}T`
(:func:`gasfir.observables.ionization_rate`), and the total ionization
probability of a pulse is
:math:`P = 1 - \exp\!\big[-\!\int \Gamma(t)\,\mathrm{d}t\big]`.

Origin: the length-gauge SFA
----------------------------

In the length-gauge strong-field approximation (dipole approximation, Volkov
continuum -- Lewenstein *et al.*, Phys. Rev. A **49**, 2117 (1994)), the same
two-time structure can be derived directly, with

.. math::
    \begin{aligned}
    K_\mathrm{SFA}(t,T) = 2\,E_+ E_-\, e^{\,i T (2E_g + \sigma_A^2)}
        &\int \mathrm{d}^3 p\;
        e^{\,i T (\mathbf{p} + \mathbf{e}_z \bar A)^2}\,
        d_z^*\big(\mathbf{p} + \mathbf{e}_z A_+\big)\,
        d_z\big(\mathbf{p} + \mathbf{e}_z A_-\big),
    \end{aligned}

where :math:`A_\pm = A(t \pm T)`,
:math:`\bar A = \frac{1}{2T}\int_{t-T}^{t+T} A\,\mathrm{d}t'` is the window
average, and :math:`\mathbf{d}(\mathbf{p})` is the transition dipole from the
ground state to the continuum state of momentum :math:`\mathbf{p}`.
Comparing with the kernel above identifies :math:`g(t,T)` with this
dipole-weighted momentum integral over the Volkov phase (up to constant
normalization factors absorbed into :math:`a_0`).

For a Gaussian dipole the momentum integral has a closed form.  GASFIR keeps
the two-time structure of the SFA exactly, takes the closed form of the
Gaussian dipole, gives it adjustable parameters, and fits those to reference
data (``derivations/anisotropic_gasfir_derivation.tex`` in the source
repository).  The GASFIR ansatz is

.. math::
    g(t,T) = \pi^{3/2}\, a_0\, \Theta^{3/2 + a_4}
        \Big[\, 2\Theta - 4a_6\,\xi_1 - 4a_5\,\Theta^2 T^2 \xi_2 \,\Big]
        \exp\!\Big\{-a_1\Big(a_2\,\xi_1
            + a_3\,\xi_2\,\frac{T}{T + i a_1}\Big)\Big\},

where :math:`\Theta \equiv \frac{i}{T + i a_1}` and the field quantities
:math:`\xi_1,\ \xi_2` are defined in the next section.
The closed form is that of a Gaussian dipole,
:math:`d_z(\mathbf{p}) \propto p_z\, e^{-a_1 p^2/2}`, whose momentum width is
:math:`a_1^{-1/2}`.  :math:`a_1` therefore has units of time.  It damps long
excursions and moves the pole of :math:`\Theta` off the real axis.
:math:`a_2,\ a_3` weight the two damping channels, :math:`a_4` modifies
the exponent of :math:`\Theta`, and :math:`a_5,\ a_6` weight the
:math:`\xi_2` and :math:`\xi_1` terms of the bracket.  Setting the damping aside
(:math:`a_1 \to 0`) recovers the SFA exponent identically -- see :doc:`keldysh`.

.. note::

    The code splits the constant phase differently: the pre-exponential
    carries :math:`(i\pi)^{3/2}` and the phase carries :math:`-3i\pi/4`
    (:func:`gasfir.kernel.kernel_matrices`).  Since
    :math:`(i\pi)^{3/2} e^{-3i\pi/4} = \pi^{3/2}`, the product is the
    :math:`\pi^{3/2}` written here.

Field quantities
----------------

The field enters the kernel through :math:`\mathbf{E}(t\pm T)` and through
these window quantities of the vector potential :math:`\mathbf{A}(t)`, with
:math:`\mathbf{E} = -\mathbf{A}'` (:mod:`gasfir.pulses`):

.. math::
    \mathbf{u}(t,T) &= \mathbf{A}(t{+}T) - \mathbf{A}(t{-}T),
    \\
    \bar{\mathbf{A}}(t,T) &= \frac{1}{2T}\int_{t-T}^{t+T}
        \mathbf{A}(\tau)\,\mathrm{d}\tau,
    \\
    \mathbf{v}(t,T) &= \mathbf{A}(t{+}T) + \mathbf{A}(t{-}T)
        - 2\bar{\mathbf{A}}(t,T),

and the scalar combinations :math:`\xi_1 = \mathbf{u}\cdot\mathbf{u}/4` and
:math:`\xi_2 = \mathbf{v}\cdot\mathbf{v}/4`.  Since
:math:`\mathbf{u} = -\int_{t-T}^{t+T}\mathbf{E}\,\mathrm{d}\tau`,
:math:`\xi_1` is a quarter of the squared momentum the field transfers during
the excursion.  :math:`\xi_2` measures how far the end values of
:math:`\mathbf{A}` lie from its window average, which is non-zero only when
the field changes during the excursion.  For a monochromatic field with cycle
phase :math:`\theta` (see `Monochromatic (non-adiabatic) rate`_),
:math:`\xi_1 \propto \cos^2\theta` is largest at the field maxima and
:math:`\xi_2 \propto \sin^2\theta` vanishes there.

The phase
---------

Writing :math:`K(t,T) = f(t,T)\,e^{\phi(t,T)}`, in full generality -- any
polarization, an anisotropic medium, and the Stark term -- the exponent
evaluated by the grid kernel is

.. math::
    \phi(t,T) = i\,T\Big(2E_g + \overline{A^2} - \bar A^2_{M}\Big)
        + \tfrac{i}{2}\,\Delta\!\int\! E^2_{\alpha}
        - a_1\Big(a_2\,\xi_1 + a_3\,\xi_2\,\frac{T}{T + i a_1}\Big)
        - \tfrac{3i\pi}{4},

where

* :math:`\overline{A^2} = (m^{-1})_{jk}\,\frac{1}{2T}\int_{t-T}^{t+T} A_j A_k\,
  \mathrm{d}\tau` and :math:`\bar A^2_{M} = \bar A_j (m^{-1})_{jk} \bar A_k`,
  with the inverse effective-mass tensor :math:`m^{-1}`, are the
  mass-weighted second moments; their difference is the mass-weighted
  variance :math:`\sigma_A^2`;
* :math:`\Delta\!\int\! E^2_{\alpha} = \alpha_{jk} \int_{t-T}^{t+T} E_j E_k\,
  \mathrm{d}\tau` is the Stark term.  :math:`\alpha` here is the
  mass-weighted polarizability, :math:`\tfrac12(m^{-1}\alpha_\mathrm{pol}
  + \alpha_\mathrm{pol} m^{-1})`;
* the damping factor of the ansatz is placed in :math:`\phi` rather than in
  the pre-exponential (an equivalent split of the same :math:`K`).

In an isotropic medium :math:`m^{-1} = \mathbb{1}/m_\mathrm{eff}` and
:math:`\alpha = (\alpha_\mathrm{pol}/m_\mathrm{eff})\mathbb{1}`.  For an
anisotropic solid, give ``m_eff`` and ``alpha_pol`` as :math:`3\times 3`
tensors (`The parameters`_).

The pre-exponential
-------------------

.. math::
    f(t,T) = (i\pi)^{3/2}\, a_0\, \Theta^{3/2 + a_4}
        \sum_{jk} E_j(t{+}T)\, M_{jk}\, E_k(t{-}T),

with the polarization matrix

.. math::
    M_{jk} = 2\,\Theta\,\delta_{jk} - a_6\, u_j u_k
        - a_5\,\Theta^2 T^2\, v_j v_k
        - i\sqrt{a_5 a_6}\,\Theta\,T\,(u_j v_k - v_j u_k).

For linear polarization (``n_pol == 1``) the contraction reduces to
:math:`E_+ E_- (2\Theta - 4a_6\xi_1 - 4a_5\Theta^2T^2\xi_2)`.  The last,
antisymmetric term carries the helicity and is zero for linear fields.
:func:`gasfir.kernel.gasfir_M` builds :math:`M` explicitly; the kernel
evaluates the same contraction without forming it
(:func:`gasfir.kernel.gasfir_bilinear`).

The parameters
--------------

===============  ============================================================
parameter        meaning
===============  ============================================================
``a0``           Overall normalization, per atom (density times
                 Wigner--Seitz volume for solids).
``a1``           Gaussian dipole exponent (units of time; inverse squared
                 momentum width).  Sets the damping scale and the pole of
                 :math:`\Theta`.
``a2``           Weight of the drift damping :math:`\xi_1`.
``a3``           Weight of the non-adiabatic damping :math:`\xi_2` (which
                 vanishes at the maxima of a monochromatic field).
``a4``           Extra power on the pre-exponential factor :math:`\Theta`.
``a5``, ``a6``   Weights of the :math:`v_j v_k` and :math:`u_j u_k` terms of
                 :math:`M_{jk}`.
``E_g``          Ionization potential / band gap (a.u.).
``m_eff``        Isotropic effective mass (or a :math:`(3\times 3)` effective-mass tensor).
``alpha_pol``    Static polarizability (or a :math:`(3\times 3)` polarizability tensor).
===============  ============================================================

All of these are fields of :class:`~gasfir.kernel.KernelParams` and can be
differentiated; the fitted values are in :mod:`gasfir.parameter_sets`.
``m_eff`` and ``alpha_pol`` may be scalars, the three principal values, or
:math:`3\times 3` tensors, which are projected onto each pulse's polarization
directions.  ``a5`` and ``a6`` default to 1, and no published set changes
them.

Limits and reductions
---------------------

Quasi-static limit
~~~~~~~~~~~~~~~~~~

For a static field :math:`E(t') = E`, taking :math:`A(t') = -E t'` gives closed-form
moments over :math:`[-T, T]` (:func:`gasfir.quasistatic.static_moments`):

.. math::
    u = -2ET, \qquad \bar A = 0, \qquad v = 0,

.. math::
    \xi_1 = E^2 T^2, \qquad \xi_2 = 0, \qquad
    \overline{A^2} = \frac{E^2 T^2}{3\,m_\mathrm{eff}}, \qquad
    \Delta\!\int\! E^2_\alpha = \frac{2\,\alpha_\mathrm{pol}}{m_\mathrm{eff}} E^2 T.

Substituting these moments into :math:`\phi` gives the static phase

.. math::
    \phi_\mathrm{static}(T) = i\,T\!\left(
        2E_g + \frac{E^2 T^2}{3\,m_\mathrm{eff}}
        + \frac{\alpha_\mathrm{pol} E^2}{m_\mathrm{eff}}\right)
        - a_1 a_2 E^2 T^2 - \frac{3i\pi}{4}.

Setting :math:`\phi'_\mathrm{static}(T_s) = 0` yields a quadratic equation whose
physical root in the upper half-plane is

.. math::
    T_s = i\tau_s = i\left[
        -a_1 a_2 m_\mathrm{eff}
        + \sqrt{(a_1 a_2 m_\mathrm{eff})^2 + \alpha_\mathrm{pol}
                + \frac{2 E_g m_\mathrm{eff}}{E^2}}\;\right],

with second derivative
:math:`\phi''_\mathrm{static}(T_s) = -2E^2\big(\tau_s / m_\mathrm{eff} + a_1 a_2\big) < 0`.
Evaluating the :math:`T` integral by steepest descent produces the quasi-static
rate

.. math::
    \Gamma_\mathrm{QS}(E) = \operatorname{Re}\!\left[\,
        f_\mathrm{static}(T_s)\, e^{\phi_\mathrm{static}(T_s)}
        \sqrt{\frac{2\pi}{-\phi''_\mathrm{static}(T_s)}} \,\right],

which in the SFA limit (:math:`a_1 \to 0`, :math:`\alpha_\mathrm{pol} = 0`,
:math:`m_\mathrm{eff} = 1`) gives :math:`\tau_s = \sqrt{2E_g}/E` and
:math:`\operatorname{Re}\phi_\mathrm{static}(T_s) = -2(2E_g)^{3/2}/(3E)`.

The analytic :math:`T_s` above is kept as the initial Newton seed
(:func:`gasfir.quasistatic.analytic_static_saddle`) and for testing.

.. note::

    The closed-form :math:`T_s` above is derived specifically for this GASFIR
    kernel.  Internally, however, :func:`gasfir.quasistatic.quasistatic_rate`
    and :func:`gasfir.quasistatic.solve_saddle` solve :math:`\phi'(T) = 0`
    numerically by Newton's method, computing :math:`\phi'(T)` and
    :math:`\phi''(T)` via holomorphic automatic differentiation
    (``jax.grad(..., holomorphic=True)``), so the saddle search and the width
    need no hand-derived derivatives.  The phase and pre-exponential it
    differentiates, :func:`gasfir.quasistatic.phase_from_moments` and
    :func:`gasfir.quasistatic.f_from_moments`, are hand-written scalar copies of
    the kernel in :mod:`gasfir.kernel`.  A change to the kernel must be repeated
    there.

Monochromatic (non-adiabatic) rate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a monochromatic field :math:`E(t) = E_0\cos(\omega t + \varphi)` with
vector potential :math:`A(t) = -A_0\sin(\omega t + \varphi)`,
:math:`A_0 = E_0/\omega`, and cycle phase :math:`\theta = \omega t + \varphi`,
the excursion integrals over :math:`[t-T, t+T]` again evaluate in closed form
(:func:`gasfir.quasistatic.monochromatic_moments`):

.. math::
    u &= -2 A_0 \cos\theta\,\sin(\omega T),
    \\
    \bar A &= -A_0 \sin\theta\,\frac{\sin\omega T}{\omega T},
    \\
    v &= -2 A_0 \sin\theta\left(\cos\omega T - \frac{\sin\omega T}{\omega T}\right),
    \\
    \overline{A^2} &= \frac{A_0^2}{2\,m_\mathrm{eff}}
        \left(1 - \cos 2\theta\,\frac{\sin 2\omega T}{2\omega T}\right),
    \\
    \Delta\!\int\! E^2_\alpha &= \frac{\alpha_\mathrm{pol}}{m_\mathrm{eff}} E_0^2
        \left(T + \cos 2\theta\,\frac{\sin 2\omega T}{2\omega}\right).

As :math:`\omega \to 0`, :math:`u`, :math:`v`, the variance
:math:`\overline{A^2} - \bar A^2` and the Stark term reduce to the static
values (:func:`~gasfir.quasistatic.static_moments`); :math:`\bar A` and
:math:`\overline{A^2}` on their own grow as :math:`1/\omega`.  Unlike the static limit, :math:`\bar A` and :math:`v`
carry a factor :math:`\sin\theta`: they vanish at the field maxima
(:math:`\theta = 0`), where only :math:`\xi_1 = u^2/4` contributes.  Away
from the maxima, :math:`\xi_2 = v^2/4` is non-zero and brings in the
non-adiabatic damping parameter :math:`a_3`.

Evaluating the saddle-point condition :math:`\partial_T \phi(t, T_s(t)) = 0` at
each phase :math:`\theta` yields the sub-cycle non-adiabatic rate
(:func:`gasfir.keldysh.instantaneous_rate` and
:func:`gasfir.quasistatic.monochromatic_rate`).  The rate is even in
:math:`\theta` and unchanged by :math:`\theta \to \theta + \pi`, so the
cycle average is :math:`2/\pi` times the integral over the quarter cycle
:math:`\theta \in [0, \pi/2]`, with :math:`T_s(\theta)` followed by
continuation from :math:`\theta = 0`
(:func:`gasfir.keldysh.cycle_averaged_rate`).  See :doc:`keldysh` for the
step-by-step monochromatic saddle-point derivation and comparison with Keldysh,
ADK, PPT, Tong--Lin, and Yudin--Ivanov theories.

The numerical :math:`T` integral and the saddle-point evaluation agree only
in part of parameter space; :doc:`keldysh` compares them.

Implementation summary
----------------------

=====================================  =======================================
quantity                               implementation
=====================================  =======================================
grid kernel :math:`(f, \phi)`          :func:`gasfir.kernel.kernel_matrices`
:math:`\Gamma(t)`, :math:`P`           :func:`gasfir.observables.ionization_rate`,
                                       :func:`gasfir.observables.ionization_probability`
static / monochromatic moments         :mod:`gasfir.quasistatic`
saddle solver (Newton, autodiff)       :func:`gasfir.quasistatic.solve_saddle`
sub-cycle & cycle-averaged rates       :mod:`gasfir.keldysh`
ADK / Tong--Lin references             :func:`gasfir.quasistatic.adk_rate`,
                                       :func:`gasfir.quasistatic.tong_lin_rate`
=====================================  =======================================
