r"""Quasi-static limit by saddle-point, plus ADK / Tong--Lin.

The ``T`` integral is evaluated by steepest descent, with the saddle point
found numerically rather than from a closed-form expression (v1 uses a saddle
time and Gaussian width solved by hand for the static field):

.. math::
    2\operatorname{Re}\int_0^\infty\! dT\, f(T)e^{\phi(T)} \;\approx\;
       \operatorname{Re}\Big[f(T_s)\, e^{\phi(T_s)}
       \sqrt{\frac{2\pi}{-\phi''(T_s)}}\Big],
    \qquad \phi'(T_s) = 0

``phi'`` and ``phi''`` come from ``jax.grad(..., holomorphic=True)`` and
``T_s`` from a short Newton iteration.  Consequences:

* the saddle search (:func:`solve_saddle`) and the width need no
  hand-derived derivatives.  The phase and pre-exponential themselves,
  :func:`phase_from_moments` and :func:`f_from_moments`, are hand-written
  scalar (``n_pol = 1``) copies of :func:`~gasfir.kernel.kernel_matrices` and
  :func:`~gasfir.kernel.gasfir_bilinear`, and must be kept in sync with them
  when the kernel changes;
* it works for any field profile whose moments can be written down, not
  just a static one.  :func:`monochromatic_moments` supplies
  :math:`E\cos(\omega t)` in closed form, giving a *non-adiabatic* quasi-static
  rate rather than the adiabatic one;
* the result is differentiable with respect to the kernel parameters and the
  field.

The analytic static-field solution is retained as the initial Newton seed
and for testing:

.. math::
    T_s = i\Big[-a_1a_2 m + \sqrt{a_1^2a_2^2m^2 + \alpha + 2E_g m/E^2}\Big]

which reproduces v1 exactly at ``m_eff = 1``.  (For ``m_eff != 1`` v1's
hard-coded expression places ``m_eff`` differently from its own kernel phase
term; this module follows the kernel.)
"""

from __future__ import annotations

import functools
import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .kernel import KernelParams

# ---------------------------------------------------------------------------
# Field moments: everything the kernel needs, as functions of (t, T)
# ---------------------------------------------------------------------------


class Moments(NamedTuple):
    """Kernel inputs at one ``(t, T)``, for a field known in closed form.

    Attributes:
        Ep: ``E(t+T)``
        Em: ``E(t-T)``
        xi1: ``|u|^2/4``  with ``u = A(t+T) - A(t-T)``
        xi2: ``|v|^2/4``  with ``v = A(t+T) + A(t-T) - 2 Abar``
        Abar2: ``Abar . M^-1 . Abar``  (``Abar^2 / m_eff`` for a scalar mass)
        A2bar: ``M^-1_ij (1/2T) int A_i A_j``  (divided by ``m_eff``)
        dintE2: ``(alpha_pol / m_eff) Delta int E^2`` over ``[t-T, t+T]``
            (**not** divided by 2T -- see note)
        u, v: the raw vectors, for the pre-exponential

    Note:
        ``dintE2`` is the unnormalised difference, and
        :func:`phase_from_moments` adds it to the phase as ``i dintE2 / 2``
        with no factor of ``T``.  This equals ``i T E2bar`` in
        :func:`~gasfir.kernel.kernel_matrices`, where ``E2bar`` is the same
        difference divided by ``2T``.  The ``A2bar`` term, by contrast, is a
        mean and is multiplied by ``T`` in the phase.  The factor
        ``alpha_pol / m_eff`` matches the scalar-``alpha_pol`` tensor built by
        :func:`~gasfir.pulses.isotropic_tensors`.
    """

    Ep: jnp.ndarray
    Em: jnp.ndarray
    xi1: jnp.ndarray
    xi2: jnp.ndarray
    Abar2: jnp.ndarray
    A2bar: jnp.ndarray
    dintE2: jnp.ndarray
    u: jnp.ndarray
    v: jnp.ndarray


def _medium(params: KernelParams, m_eff, alpha_pol):
    """Resolve the medium parameters, defaulting to what ``params`` carries.

    An explicit ``m_eff`` or ``alpha_pol`` argument overrides the value in
    ``params``; ``None`` takes it from ``params``, as the grid kernel does.
    """
    return (
        params.m_eff if m_eff is None else m_eff,
        params.alpha_pol if alpha_pol is None else alpha_pol,
    )


def static_moments(E, T, m_eff=1.0, alpha_pol=0.0) -> Moments:
    r"""Moments for a constant field ``E``, evaluated at ``t = 0``.

    With :math:`A(t') = -E t'` the integrals are elementary:
    :math:`u = -2ET`, :math:`\bar A = 0`, :math:`v = 0`,
    :math:`\overline{A^2} = E^2T^2/3`, :math:`\Delta\!\int\! E^2 = 2E^2T`.
    The returned fields carry the medium factors: ``A2bar`` is
    :math:`E^2T^2/(3m_\mathrm{eff})` and ``dintE2`` is
    :math:`(\alpha/m_\mathrm{eff})\,2E^2T`.
    """
    u = -2.0 * E * T
    return Moments(
        Ep=E,
        Em=E,
        xi1=u * u / 4.0,
        xi2=jnp.zeros_like(u),
        Abar2=jnp.zeros_like(u),
        A2bar=(E * T) ** 2 / 3.0 / m_eff,
        dintE2=2.0 * E**2 * T * (alpha_pol / m_eff),
        u=u,
        v=jnp.zeros_like(u),
    )


def monochromatic_moments(E0, w, t, T, m_eff=1.0, alpha_pol=0.0, cep=0.0) -> Moments:
    r"""Moments for a monochromatic field :math:`E(t) = E_0\cos(\omega t + \varphi)`.

    Closed form throughout, so the saddle point can be solved at each
    ionization moment ``t`` without any grid.  With
    :math:`A(t) = -(E_0/\omega)\sin(\omega t)`:

    .. math::
        u &= -\tfrac{2E_0}{\omega}\cos(\omega t)\sin(\omega T) \\
        \bar A &= -\tfrac{E_0}{\omega^2}\,\frac{\sin(\omega t)\sin(\omega T)}{T} \\
        v &= -\tfrac{2E_0}{\omega}\sin(\omega t)
                \Big[\cos(\omega T) - \tfrac{\sin(\omega T)}{\omega T}\Big] \\
        \overline{A^2} &= \tfrac{E_0^2}{\omega^2}
                \Big[\tfrac12 - \tfrac{\cos(2\omega t)\sin(2\omega T)}{4\omega T}\Big] \\
        \Delta\!\int\! E^2 &= E_0^2
                \Big[T + \tfrac{\cos(2\omega t)\sin(2\omega T)}{2\omega}\Big]

    As in :func:`static_moments`, the returned ``Abar2`` and ``A2bar`` are
    divided by ``m_eff`` and ``dintE2`` is multiplied by
    ``alpha_pol / m_eff``.

    Every one of these reduces to :func:`static_moments` as
    :math:`\omega \to 0`, which ``tests/test_quasistatic.py`` checks.

    Unlike the static limit this keeps :math:`v \neq 0`, so the ``a3`` term of
    the kernel -- the non-adiabatic correction -- actually contributes.

    Args:
        E0: **Peak** field amplitude (a.u.).
        w: Angular frequency (a.u.).
        t: Ionization moment (a.u.).
        T: Excursion half-time; may be complex.
        m_eff: Effective mass.
        alpha_pol: Stark polarisability.
        cep: Carrier-envelope phase (rad).

    Note:
        The instantaneous field is :math:`E_0\cos(\theta)` with
        :math:`\theta = \omega t + \varphi`, so the **field maximum is at**
        :math:`\theta = 0`, i.e. :math:`t = -\varphi/\omega` -- *not* at
        :math:`t = 0` unless :math:`\varphi = 0`.  Every quantity below is a
        function of :math:`\theta`, so the phase cannot be silently assumed
        away.  Both :math:`\xi_2` and :math:`\bar A` carry a factor
        :math:`\sin\theta` and therefore vanish at the field maximum.
    """
    theta, wT = w * t + cep, w * T
    A0 = E0 / w

    sinc_wT = _sinc(wT)  # sin(wT)/(wT), safe at wT = 0
    sinc_2wT = _sinc(2.0 * wT)

    u = -2.0 * A0 * jnp.cos(theta) * jnp.sin(wT)
    # Abar = -(E0/w^2) sin(theta) sin(wT)/T = -A0 sin(theta) sinc(wT)
    Abar = -A0 * jnp.sin(theta) * sinc_wT
    v = -2.0 * A0 * jnp.sin(theta) * _cos_minus_sinc(wT)

    # 1 - cos(2*theta)*sinc(2*wT) = (1 - sinc(2*wT)) + 2*sin^2(theta)*sinc(2*wT)
    # decomposed to avoid catastrophic cancellation as w -> 0.
    one_m_cos_sinc = _one_minus_sinc(2.0 * wT) + 2.0 * (jnp.sin(theta) ** 2) * sinc_2wT
    A2bar = 0.5 * (A0**2) * one_m_cos_sinc / m_eff
    dintE2 = E0**2 * (T + jnp.cos(2.0 * theta) * jnp.sin(2.0 * wT) / (2.0 * w))

    return Moments(
        Ep=E0 * jnp.cos(theta + wT),
        Em=E0 * jnp.cos(theta - wT),
        xi1=u * u / 4.0,
        xi2=v * v / 4.0,
        Abar2=Abar * Abar / m_eff,
        A2bar=A2bar,
        dintE2=dintE2 * (alpha_pol / m_eff),
        u=u,
        v=v,
    )


def _sinc(x):
    """``sin(x)/x``, finite in value *and* gradient at ``x = 0``.

    The double-``where`` keeps the discarded branch's derivative finite, which
    a plain ``jnp.where`` would not.
    """
    small = _cabs(x) < 1e-4
    safe = jnp.where(small, jnp.ones_like(x), x)
    x2 = x * x
    return jnp.where(small, 1.0 - x2 / 6.0 * (1.0 - x2 / 20.0), jnp.sin(safe) / safe)


def _one_minus_sinc(x):
    """``1 - sin(x)/x`` without catastrophic cancellation near ``x = 0``."""
    small = _cabs(x) < 1e-3
    safe = jnp.where(small, jnp.ones_like(x), x)
    x2 = x * x
    taylor = (x2 / 6.0) * (1.0 - (x2 / 20.0) * (1.0 - x2 / 42.0))
    return jnp.where(small, taylor, 1.0 - jnp.sin(safe) / safe)


def _cos_minus_sinc(x):
    """``cos(x) - sin(x)/x`` without catastrophic cancellation near ``x = 0``."""
    small = _cabs(x) < 1e-3
    safe = jnp.where(small, jnp.ones_like(x), x)
    x2 = x * x
    taylor = -(x2 / 3.0) * (1.0 - (x2 / 10.0) * (1.0 - x2 / 28.0))
    return jnp.where(small, taylor, jnp.cos(safe) - jnp.sin(safe) / safe)


# ---------------------------------------------------------------------------
# The kernel, expressed on Moments (scalar, complex T)
# ---------------------------------------------------------------------------


def phase_from_moments(mom: Moments, T, params: KernelParams):
    """``phi(T)`` -- the complex exponent of :func:`~gasfir.kernel.kernel_matrices`.

    A hand-written scalar copy of the phase in ``kernel_matrices``; a change
    to the kernel phase has to be repeated here.
    """
    a1 = params.a1
    return (
        1j * (T * (2.0 * params.E_g + mom.A2bar - mom.Abar2) + 0.5 * mom.dintE2)
        - a1 * (params.a2 * mom.xi1 + params.a3 * mom.xi2 * T / (T + 1j * a1))
        - 3j * jnp.pi / 4.0
    )


def f_from_moments(mom: Moments, T, params: KernelParams):
    """``f(T)`` -- the pre-exponential of :func:`~gasfir.kernel.gasfir_bilinear`.

    A hand-written copy for ``n_pol = 1`` (scalar ``Ep``, ``Em``; no helicity
    term); a change to the kernel pre-exponential has to be repeated here.
    """
    a1 = params.a1
    term0 = 1j / (T + 1j * a1)
    bilinear = (
        mom.Ep
        * mom.Em
        * (
            2.0 * term0
            - 4.0 * params.a6 * mom.xi1
            - 4.0 * params.a5 * mom.xi2 * term0 * term0 * T * T
        )
    )
    return (1j * jnp.pi) ** 1.5 * params.a0 * term0 ** (1.5 + params.a4) * bilinear


# ---------------------------------------------------------------------------
# Saddle point
# ---------------------------------------------------------------------------


def _cabs(z):
    """``|z|`` for complex ``z`` via ``hypot``, safe at ``z = 0`` under fusion.

    ``jnp.abs`` on complex128 is computed in the scaled form
    ``m*sqrt((re/m)^2 + (im/m)^2)``.  When the compiler merges it into a larger
    batched computation on CPU, ``z == 0`` can give ``0/0 = NaN``, and whether
    it does depends on the batch size.
    :func:`solve_saddle` hits ``z == 0`` whenever a Newton step converges
    exactly (``delta == 0``).  ``hypot`` handles the origin.

    The *gradient* at the origin needs one more step.  Since jax 0.12 the
    gradient of ``hypot`` at ``(0, 0)`` is NaN (0.11 gave 0.5 per component),
    and a converged Newton step puts ``delta == 0`` into it, so every gradient
    through :func:`solve_saddle` came out NaN.  The double ``where`` keeps
    ``hypot`` away from the origin and gives ``|0| = 0`` with gradient 0 there.
    """
    re, im = jnp.real(z), jnp.imag(z)
    zero = (re == 0.0) & (im == 0.0)
    safe = jnp.hypot(jnp.where(zero, 1.0, re), jnp.where(zero, 0.0, im))
    return jnp.where(zero, 0.0, safe)


def analytic_static_saddle(E, params: KernelParams, m_eff=1.0, alpha_pol=0.0):
    r"""Closed-form saddle time for a static field.

    Solving :math:`\phi'(T) = 0` with the static moments gives

    .. math::
        T_s = i\Big[-a_1a_2 m + \sqrt{a_1^2a_2^2m^2 + \alpha + 2E_g m / E^2}\Big].

    Used as the Newton starting point, and checked against the autodiff solve.
    """
    a1a2m = params.a1 * params.a2 * m_eff
    disc = a1a2m**2 + alpha_pol + 2.0 * params.E_g * m_eff / (E * E)
    return 1j * (-a1a2m + jnp.sqrt(disc))


def solve_saddle(
    phi: Callable,
    T0,
    n_newton: int = 8,
    trust: float = 0.5,
    upper_half_plane: bool = True,
):
    """Newton-solve ``phi'(T) = 0`` in the complex plane, by autodiff.

    ``phi`` must be holomorphic in ``T`` (the GASFIR phase is -- it is a
    rational function of ``T`` with entire numerators).  Both derivatives come
    from ``jax.grad(..., holomorphic=True)``, so the routine needs no
    derivative of ``phi`` supplied by hand.

    A fixed iteration count keeps this ``jit``-able and differentiable.

    Two safeguards, both needed once the field is time-dependent:

    * **Trust region.**  For a monochromatic field the phase is built from
      ``sin``/``cos`` of ``omega*T``, so ``phi'(T) = 0`` has infinitely many
      roots.  An undamped Newton step can overshoot into a neighbouring branch;
      capping each step at ``trust * |T|`` keeps it near the seeded root.
    * **Upper half plane.**  Tunnelling requires ``Im T_s > 0``; the mirror root
      has the opposite sign of the exponent and yields an unbounded, unphysical
      "rate".  Any step that would leave the upper half plane is retracted
      instead.

    Both are inactive once converged, so they do not perturb the answer or its
    gradient.

    Args:
        phi: Holomorphic phase function of complex ``T``.
        T0: Starting guess -- should be built from the *local* field.
        n_newton: Fixed number of iterations.
        trust: Maximum step as a fraction of ``|T|``.
        upper_half_plane: Enforce ``Im T > 0``.
    """
    dphi = jax.grad(phi, holomorphic=True)
    d2phi = jax.grad(dphi, holomorphic=True)

    def step(T, _):
        delta = -dphi(T) / d2phi(T)
        cap = trust * _cabs(T)
        delta = delta * jnp.minimum(1.0, cap / (_cabs(delta) + 1e-300))
        T_new = T + delta
        if upper_half_plane:
            T_new = jnp.real(T_new) + 1j * jnp.maximum(
                jnp.imag(T_new), 0.5 * jnp.imag(T)
            )
        return T_new, None

    T_s, _ = jax.lax.scan(step, jnp.asarray(T0, dtype=jnp.complex128), None, n_newton)
    return T_s


def saddle_residual(phi: Callable, T_s):
    """``|phi'(T_s)|`` -- how well :func:`solve_saddle` actually converged.

    **Always check this.**  The trust region and half-plane clamp in
    :func:`solve_saddle` prevent divergence, but they can also stall the
    iteration short of the root.  A stalled solve returns a finite, innocuous
    looking ``T_s`` whose ``Re phi`` is far too small, which turns into a
    spuriously *enormous* rate -- a much worse failure than an obvious NaN.
    """
    return _cabs(jax.grad(phi, holomorphic=True)(T_s))


def saddle_point_rate(moments_fn: Callable, params: KernelParams, T0):
    """Evaluate ``2 Re int f e^phi dT`` by steepest descent.

    Args:
        moments_fn: ``T -> Moments`` for complex scalar ``T``.
        params: Kernel parameters.
        T0: Starting guess for the saddle time.

    Returns:
        Real scalar rate.
    """

    def phi(T):
        return phase_from_moments(moments_fn(T), T, params)

    T_s = solve_saddle(phi, T0)

    d2phi = jax.grad(jax.grad(phi, holomorphic=True), holomorphic=True)
    width = jnp.sqrt(2.0 * jnp.pi / (-d2phi(T_s)))

    return jnp.real(
        f_from_moments(moments_fn(T_s), T_s, params) * jnp.exp(phi(T_s)) * width
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


@jax.jit
def quasistatic_rate(field, params: KernelParams, m_eff=None, alpha_pol=None):
    """Quasi-static (tunnelling-limit) GASFIR rate for a static field.

    Args:
        field: Electric field magnitude(s) in a.u.  Zero entries return 0.
        params: Kernel parameters.
        m_eff: Override ``params.m_eff``.  ``None`` (default) reads it from
            ``params``, so this cannot silently disagree with the grid kernel.
        alpha_pol: Override ``params.alpha_pol``, same convention.

    Returns:
        Rate, same shape as ``field``.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    field = jnp.atleast_1d(jnp.abs(jnp.asarray(field, dtype=jnp.float64)))
    nonzero = field > 0.0
    safe_E = jnp.where(nonzero, field, 1.0)  # keep 1/E finite in the dead branch

    def one(E):
        T0 = analytic_static_saddle(E, params, m_eff, alpha_pol)

        def mom(T):
            return static_moments(E, T, m_eff, alpha_pol)

        return saddle_point_rate(mom, params, T0)

    return jnp.where(nonzero, jax.vmap(one)(safe_E), 0.0)


@jax.jit
def monochromatic_rate(E0, omega, t, params: KernelParams, m_eff=None, alpha_pol=None):
    r"""Saddle-point rate for :math:`E_0\cos(\omega t)`, at ionization moment(s) ``t``.

    This is the *non-adiabatic* counterpart of :func:`quasistatic_rate`: the
    saddle time is solved with the full monochromatic moments rather than with
    the instantaneous-field approximation, so the ``a3``/``xi2`` term
    contributes and the result carries the sub-cycle dynamics that the static
    limit throws away.

    Newton is seeded with :func:`analytic_static_saddle` at the instantaneous
    field :math:`|E_0\cos(\omega t)|`.  Moments where that field is exactly
    zero return 0.  :func:`gasfir.keldysh.instantaneous_rate` computes the
    same quantity with an SFA seed, a CEP argument and a field cutoff.

    Args:
        E0: Peak field amplitude (a.u.).
        omega: Angular frequency (a.u.).
        t: Ionization moment(s) (a.u.).
        params: Kernel parameters.
        m_eff: Override ``params.m_eff``; ``None`` reads it from ``params``.
        alpha_pol: Override ``params.alpha_pol``; same convention.

    Returns:
        Rate, same shape as ``t``.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    t = jnp.atleast_1d(jnp.asarray(t, dtype=jnp.float64))
    E_inst = jnp.abs(E0 * jnp.cos(omega * t))
    nonzero = E_inst > 0.0
    safe_E = jnp.where(nonzero, E_inst, 1.0)

    def one(ti, Ei):
        # start from the static saddle at the instantaneous field
        T0 = analytic_static_saddle(Ei, params, m_eff, alpha_pol)

        def mom(T):
            return monochromatic_moments(E0, omega, ti, T, m_eff, alpha_pol)

        return saddle_point_rate(mom, params, T0)

    return jnp.where(nonzero, jax.vmap(one)(t, safe_E), 0.0)


# ---------------------------------------------------------------------------
# ADK and Tong--Lin
# ---------------------------------------------------------------------------


def _C_nstar_sq(n_star):
    """Asymptotic ADK coefficient, avoiding the Gamma pole when ``n* < l``."""
    return (1.0 / (2.0 * jnp.pi * n_star)) * ((2.0 * jnp.e / n_star) ** (2.0 * n_star))


def _f_lm(l: int, m: int) -> float:
    """Geometric factor for the magnetic quantum number.  ``l``, ``m`` static."""
    ma = abs(m)
    return (
        (2 * l + 1)
        * math.factorial(l + ma)
        / ((2**ma) * math.factorial(ma) * math.factorial(l - ma))
    )


@functools.partial(jax.jit, static_argnames=("l", "m"))
def adk_rate(field, Ip, Z: float = 1.0, l: int = 0, m: int | None = None):
    """Standard ADK tunnelling rate with the asymptotic coefficient.

    Port of v1 ``kernels.adk_rate``.  ``l`` and ``m`` are static (they pick
    factorials), everything else is differentiable.

    Args:
        field: Electric field magnitude(s) in a.u.
        Ip: Ionization potential (a.u.).
        Z: Residual-ion charge.
        l: Orbital angular momentum quantum number.
        m: Magnetic quantum number.  ``None`` sums over ``-l .. l``.

    Returns:
        Rate, same shape as ``field``.
    """
    field = jnp.abs(jnp.asarray(field, dtype=jnp.float64))
    nonzero = field > 0.0
    F = jnp.where(nonzero, field, 1.0)

    kappa = jnp.sqrt(2.0 * Ip)
    n_star = Z / kappa
    C2 = _C_nstar_sq(n_star)
    two_k3 = 2.0 * kappa**3

    ms = [0] if (l == 0 and m is None) else (range(-l, l + 1) if m is None else [m])
    prefactor = 0.0
    for mm in ms:
        prefactor = prefactor + C2 * _f_lm(l, mm) * Ip * (two_k3 / F) ** (
            2.0 * n_star - abs(mm) - 1.0
        )

    return jnp.where(nonzero, prefactor * jnp.exp(-two_k3 / (3.0 * F)), 0.0)


# Tong--Lin empirical correction constants, keyed by Ip rounded to 2 decimals
TONG_LIN_ALPHA = {0.5: 6.0, 0.90: 7.0, 0.58: 9.0, 0.79: 9.0}  # H, He, Ar, Ne


def tong_lin_rate(
    field,
    Ip,
    Z: float = 1.0,
    l: int = 0,
    m: int | None = None,
    alpha: float | None = None,
):
    """ADK with the Tong--Lin Coulomb correction ``exp(-alpha F / (kappa^3 Ip))``.

    Args:
        alpha: Empirical constant.  ``None`` looks it up from ``Ip`` via
            ``TONG_LIN_ALPHA``, matching v1.

    Raises:
        KeyError: If ``alpha`` is not given and ``Ip`` is not tabulated.
    """
    if alpha is None:
        key = round(float(Ip), 2)
        if key not in TONG_LIN_ALPHA:
            raise KeyError(
                f"no tabulated Tong-Lin alpha for Ip={Ip} (rounded {key}); "
                f"known: {sorted(TONG_LIN_ALPHA)}. Pass alpha= explicitly."
            )
        alpha = TONG_LIN_ALPHA[key]

    field = jnp.abs(jnp.asarray(field, dtype=jnp.float64))
    kappa = jnp.sqrt(2.0 * Ip)
    correction = jnp.exp(-alpha * field / (kappa**3) / Ip)
    return adk_rate(field, Ip, Z=Z, l=l, m=m) * correction
