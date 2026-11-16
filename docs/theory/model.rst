The GASFIR model
================

This page states the model that the code evaluates -- every symbol here maps
onto a named quantity in :mod:`gasfir.kernel`, :mod:`gasfir.pulses` and
:mod:`gasfir.observables`.  The comparison with published rates (Keldysh, ADK,
PPT, Tong--Lin) lives in :doc:`keldysh`; why GASFIR does *not* carry an explicit
Coulomb correction lives in :doc:`coulomb`.

The rate as a two-time correlation
----------------------------------

GASFIR writes the sub-cycle ionization rate as the real part of a one-sided
integral over the excursion half-time :math:`T`,

.. math::
    \Gamma(t) \;=\; 2\operatorname{Re} \int_0^{\infty} f(t, T)\,
        e^{\phi(t, T)}\, \mathrm{d}T,

and the total ionization probability of a pulse as
:math:`P = 1 - \exp[-\int \Gamma(t)\,\mathrm{d}t]`.  The structure comes from
the strong-field approximation: the ionization yield is a double time integral
of a Volkov-phase correlation, rotated to the mean ionization moment
:math:`t = (t_1 + t_2)/2` and half-delay :math:`T = (t_1 - t_2)/2`, with the
continuum momentum integrated out analytically around the stationary value
:math:`\mathbf{p}_s = -\bar{\mathbf{A}}`.  The kernel is conjugate-symmetric in
:math:`T`, which is why the integral runs over :math:`T \ge 0` and is doubled
(:func:`gasfir.observables.ionization_rate`).

Field quantities
----------------

Everything the kernel sees is built from the vector potential
:math:`\mathbf{A}(t)` of the pulse (:mod:`gasfir.pulses`):

.. math::
    \mathbf{u}(t,T) &= \mathbf{A}(t{+}T) - \mathbf{A}(t{-}T),
    \\
    \bar{\mathbf{A}}(t,T) &= \frac{1}{2T}\int_{t-T}^{t+T}
        \mathbf{A}(\tau)\,\mathrm{d}\tau,
    \\
    \mathbf{v}(t,T) &= \mathbf{A}(t{+}T) + \mathbf{A}(t{-}T)
        - 2\bar{\mathbf{A}}(t,T),

with the scalar combinations :math:`\xi_1 = |\mathbf{u}|^2/4` (the drift of the
freed electron across the excursion) and :math:`\xi_2 = |\mathbf{v}|^2/4` (the
deviation of the boundary values from the window average -- the non-adiabatic
curvature of the excursion).  For a monochromatic field
:math:`\xi_1 \propto \cos^2\omega t` peaks at the field crest while
:math:`\xi_2 \propto \sin^2\omega t` vanishes there, which is what separates
their roles below.

The phase
---------

.. math::
    \phi(t,T) = i\,T\Big(2E_g + \overline{A^2} - \bar A^2_{M}\Big)
        + \tfrac{i}{2}\,\Delta\!\!\int\!\! E^2_{\alpha}
        - a_1\Big(a_2\,\xi_1 + a_3\,\xi_2\,\frac{T}{T + i a_1}\Big)
        - \tfrac{3i\pi}{4},

where

* :math:`\overline{A^2} = M^{-1}_{jk}\,\frac{1}{2T}\int_{t-T}^{t+T} A_j A_k\,
  \mathrm{d}\tau` and :math:`\bar A^2_{M} = \bar A_j M^{-1}_{jk} \bar A_k` are
  the mass-weighted second moments of the vector potential over the window --
  together they are the *variance* of :math:`\mathbf{A}` over the excursion,
  i.e. the gauge-invariant quiver energy;
* :math:`\Delta\!\int\! E^2_{\alpha} = \alpha_{jk} \int_{t-T}^{t+T} E_j E_k\,
  \mathrm{d}\tau` is the Stark term, driven by the polarisability tensor
  :math:`\alpha`;
* the :math:`a_1 (a_2 \xi_1 + \dots)` term is the real damping that encodes the
  finite width of the bound-continuum transition dipole: :math:`a_1` acts as a
  (squared) tunnelling-time constant, and the dispersive factor
  :math:`T/(T + i a_1)` delays the onset of the :math:`\xi_2` damping.

In an isotropic medium :math:`M^{-1} = \mathbb{1}/m_\mathrm{eff}` and
:math:`\alpha = \alpha_\mathrm{pol}\mathbb{1}/m_\mathrm{eff}`; the full
:math:`(3\times 3)` crystal tensors are supported throughout
(:func:`gasfir.pulses.contract_medium`), which is what lets v2 treat tilted
pulses in anisotropic solids.

The pre-exponential
-------------------

.. math::
    f(t,T) = (i\pi)^{3/2}\, a_0\, \Theta^{3/2 + a_4}
        \sum_{jk} E_j(t{+}T)\, M_{jk}\, E_k(t{-}T),
    \qquad \Theta \equiv \frac{i}{T + i a_1},

with the polarization matrix

.. math::
    M_{jk} = 2\,\Theta\,\delta_{jk} - a_6\, u_j u_k
        - a_5\,\Theta^2 T^2\, v_j v_k
        - i\sqrt{a_5 a_6}\,\Theta\,T\,(u_j v_k - v_j u_k).

The last, antisymmetric term carries the helicity and is structurally zero for
linear polarization (``n_pol == 1``); linear, elliptical and full 3-D fields are
one model evaluated at different ranks (:func:`gasfir.kernel.gasfir_M`).
:math:`a_4` adds a field-dependent power of :math:`\Theta`, which is the slot a
Coulomb correction occupies -- see :doc:`coulomb`.

The parameters
--------------

===============  ============================================================
parameter        meaning
===============  ============================================================
``a0``           Overall normalisation, **per atom** (density times
                 Wigner--Seitz volume for solids).
``a1``           Tunnelling-time / dipole-width constant.  Sets the damping
                 scale and the pole of :math:`\Theta`.
``a2``           Weight of the drift damping :math:`\xi_1`.
``a3``           Weight of the non-adiabatic damping :math:`\xi_2`; invisible
                 at the field crest, decisive between crests.
``a4``           Extra power of :math:`\Theta` (the Coulomb slot).
``E_g``          Ionization potential / band gap (a.u.).
``m_eff``        Isotropic effective mass (or a full inverse-mass tensor).
``alpha_pol``    Stark polarisability (or a full tensor).
===============  ============================================================

All of these live in :class:`~gasfir.kernel.KernelParams` and are
differentiable; fitted values for gases and solids are in
:mod:`gasfir.parameter_sets`.  The numerator weights ``a5`` and ``a6`` (on the
:math:`vv` and :math:`uu` terms of :math:`M_{jk}`) also exist on
:class:`~gasfir.kernel.KernelParams` but default to 1, are held there by every
published set, and can simply be omitted.

Limits and reductions
---------------------

**Quasi-static limit.**  For a static field the moments close analytically and
the :math:`T` integral is done by steepest descent
(:func:`gasfir.quasistatic.quasistatic_rate`).  The saddle time is *solved*
(Newton on :math:`\phi'(T) = 0`, derivatives by ``jax.grad`` with
``holomorphic=True``) rather than hard-coded, so the same code serves any
kernel parameters -- v1 instead substituted a hand-derived saddle formula that
silently broke when the kernel changed.  The analytic static saddle

.. math::
    T_s = i\Big[-a_1 a_2 m + \sqrt{a_1^2 a_2^2 m^2 + \alpha
        + 2 E_g m / E^2}\Big]

is kept as the Newton seed and as a test oracle.

**Monochromatic (non-adiabatic) rate.**  For :math:`E_0\cos\omega t` the
moments also close analytically
(:func:`gasfir.quasistatic.monochromatic_moments`), giving a sub-cycle
saddle-point rate at every phase of the cycle
(:func:`gasfir.keldysh.instantaneous_rate`) and, integrated over the cycle,
the quantity Keldysh theory predicts
(:func:`gasfir.keldysh.cycle_averaged_rate`).  In the SFA limit the crest
exponent reproduces Keldysh's :math:`f(\gamma)` exactly -- see :doc:`keldysh`.

Validity of the saddle-point reductions
---------------------------------------

The saddle-point functions are asymptotic approximations of the same integral
the grid kernel does exactly, and they are accurate where the exponent is
large:

* Against the grid kernel on a long flat-top pulse (H, 800 nm,
  :math:`10^{14}\,\mathrm{W/cm^2}`, :math:`\gamma \approx 1.1`), the cycle
  average agrees to ~1% and the sub-cycle rate to a few percent near the
  crest.
* Towards **short wavelengths** the saddle branch terminates before the field
  zero and the discarded tail grows;
  :func:`gasfir.keldysh.cycle_averaged_rate_with_bound` reports an upper bound
  on the discarded fraction -- treat the average as unreliable once that bound
  is not small (it reaches ~0.4 at 200 nm for fitted argon parameters).
* Towards **long wavelengths** the notion of a cw "rate" itself frays: the
  :math:`T` integrand of a strictly monochromatic field is damped only through
  :math:`\xi_1 \propto \sin^2\omega T`, which returns to zero every half
  period, so the one-sided integral picks up recurrence (rescattering)
  contributions and does not converge in the usual sense.  The saddle-point
  value isolates the first excursion -- the physically meaningful rate -- and
  matches the first-excursion integral to ~1% at 2000 nm, but it will differ
  from a brute-force cw integral by however much the recurrences contribute.
  For real (enveloped) pulses the grid kernel handles those contributions
  exactly, which is why the grid, not the saddle point, is the production
  path.
* Near **field zeros** the saddle recedes to infinity and both sub-cycle
  functions mask the rate to zero; the grid kernel keeps the (exponentially
  small, multiphoton) floor.

Where the pieces live
---------------------

=====================================  =======================================
quantity                               implementation
=====================================  =======================================
grid kernel :math:`(f, \phi)`          :func:`gasfir.kernel.kernel_matrices`
:math:`\Gamma(t)`, :math:`P`           :func:`gasfir.observables.ionization_rate`,
                                       :func:`gasfir.observables.ionization_probability`
static / monochromatic moments         :mod:`gasfir.quasistatic`
saddle solver (any kernel)             :func:`gasfir.quasistatic.solve_saddle`
sub-cycle & cycle-averaged rates       :mod:`gasfir.keldysh`
ADK / Tong--Lin references             :func:`gasfir.quasistatic.adk_rate`,
                                       :func:`gasfir.quasistatic.tong_lin_rate`
=====================================  =======================================

The symbolic derivation of the anisotropic kernel -- the momentum integral with
a general inverse-mass tensor, the Stark term, and the helicity structure -- is
written out and machine-verified step by step in
``derivations/anisotropic_gasfir_derivation.tex`` with
``derivations/verify_anisotropic_derivation.py`` (SymPy, one ``verify`` per
algebraic step).
