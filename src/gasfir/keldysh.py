r"""Putting monochromatic GASFIR into Keldysh-comparable form.

Keldysh theory is formulated for a *cycle-averaged* monochromatic field
:math:`E_0\cos(\omega t)` and its rate is written

.. math::
    W \;\propto\; \exp\!\Big[-\frac{2I_p}{\omega} f(\gamma)\Big],
    \qquad
    f(\gamma) = \Big(1+\frac{1}{2\gamma^2}\Big)\operatorname{arcsinh}\gamma
                - \frac{\sqrt{1+\gamma^2}}{2\gamma},
    \qquad
    \gamma = \frac{\omega\sqrt{2I_p}}{E_0}.

GASFIR is a *sub-cycle* theory, so a direct comparison needs two steps: put the
monochromatic field into the kernel (:func:`~gasfir.quasistatic.monochromatic_moments`),
then reduce to a single exponent by saddle point.

Analytic result
---------------
In the SFA limit (``a1 -> 0``, ``alpha_pol = 0``) the GASFIR phase at the field
maximum :math:`t=0` is

.. math::
    \phi(0,T) = i\Big[2I_pT + \tfrac{A_0^2}{2}
                 \Big(T - \tfrac{\sin 2\omega T}{2\omega}\Big)\Big],
    \qquad A_0 = E_0/\omega,

so :math:`\phi'(T) = i\,[\,2I_p + A_0^2\sin^2(\omega T)\,]` and, writing
:math:`T = i\tau`,

.. math::
    \sinh^2(\omega\tau) = \frac{2I_p}{A_0^2} = \gamma^2
    \quad\Longrightarrow\quad \omega\tau = \operatorname{arcsinh}\gamma,

which is **Keldysh's saddle condition**.  Substituting back,

.. math::
    \operatorname{Re}\phi(0,T_s) = -\frac{2I_p}{\omega} f(\gamma)

exactly.  GASFIR therefore reduces to Keldysh in the SFA limit, and departures
from it come from the GASFIR parameters listed below.
:func:`gasfir_keldysh_f` computes the GASFIR counterpart of :math:`f(\gamma)`.

What each parameter does to :math:`f(\gamma)`
---------------------------------------------
* ``a1``, ``a2`` enter through the damping term :math:`-a_1a_2\xi_1` and shift
  the saddle.  At the field maximum :math:`\xi_1 = -A_0^2\sinh^2(\omega\tau)`,
  so in the SFA-saddle limit the shift is :math:`+2a_1a_2I_p` --
  field-independent, i.e. mostly a normalisation, though the saddle itself also
  moves.
* ``a3`` is **invisible at the field maximum**:
  :math:`\xi_2 \propto \sin^2(\omega t)` vanishes at :math:`t=0`.  It only acts
  away from the field maximum, so its
  effect shows up in :func:`cycle_averaged_rate` and not in
  :func:`gasfir_keldysh_f`.
* ``a4`` changes the pre-exponential power of :math:`T_s`, which is the slot
  where ADK puts its Coulomb correction -- see :func:`prefactor_field_power`.

Coulomb
-------
Neither Keldysh nor GASFIR carries the long-range Coulomb tail; ADK adds it as
the prefactor :math:`(2\kappa^3/F)^{2n^*-|m|-1}`.  GASFIR's ``a4`` enters as
:math:`\mathrm{term0}^{3/2+a_4}` and, since :math:`T_s \propto 1/E_0` in the
tunnelling limit, acts as a power of the field in the same slot.
:func:`prefactor_field_power` and :func:`adk_prefactor_field_power` compute
the effective field power on each side.

Medium parameters
-----------------
Every function that takes ``params`` also accepts ``m_eff`` and ``alpha_pol``.
Left as ``None`` (the default) they are taken from ``params``, as in the grid
kernel; an explicit value overrides it.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from .kernel import KernelParams
from .quasistatic import (
    _medium,
    f_from_moments,
    monochromatic_moments,
    phase_from_moments,
    saddle_residual,
    solve_saddle,
)

# ---------------------------------------------------------------------------
# Keldysh, analytic
# ---------------------------------------------------------------------------


def keldysh_gamma(E0, omega, Ip):
    r""":math:`\gamma = \omega\sqrt{2I_p}/E_0`."""
    return omega * jnp.sqrt(2.0 * Ip) / E0


@jax.jit
def keldysh_f(gamma):
    r"""Keldysh's exponent function.

    .. math::
        f(\gamma) = \Big(1+\tfrac{1}{2\gamma^2}\Big)\operatorname{arcsinh}\gamma
                    - \tfrac{\sqrt{1+\gamma^2}}{2\gamma}

    Both terms diverge as :math:`\gamma\to 0` while their difference tends to
    :math:`2\gamma/3`, so the small-:math:`\gamma` branch is evaluated from the
    series instead -- otherwise the cancellation destroys the result (and the
    gradient) exactly where the tunnelling limit lives.
    """
    gamma = jnp.asarray(gamma, dtype=jnp.float64)
    small = gamma < 1e-3
    safe = jnp.where(small, 1.0, gamma)

    exact = (1.0 + 1.0 / (2.0 * safe**2)) * jnp.arcsinh(safe) - jnp.sqrt(
        1.0 + safe**2
    ) / (2.0 * safe)
    # f = 2g/3 - g^3/15 + 3g^5/140 - ... = (2g/3)(1 - g^2/10 + 9g^4/280 - ...)
    series = (2.0 / 3.0) * gamma * (1.0 - gamma**2 / 10.0 + 9.0 * gamma**4 / 280.0)
    return jnp.where(small, series, exact)


def keldysh_f_tunnel(gamma):
    r"""Tunnelling limit :math:`f \to 2\gamma/3`, giving the ADK exponent."""
    return 2.0 * jnp.asarray(gamma) / 3.0


def keldysh_f_multiphoton(gamma):
    r"""Multiphoton limit :math:`f \to \ln(2\gamma) - 1/2`."""
    return jnp.log(2.0 * jnp.asarray(gamma)) - 0.5


def keldysh_exponent(E0, omega, Ip):
    r"""The Keldysh exponent itself, :math:`-\tfrac{2I_p}{\omega}f(\gamma)`."""
    return -(2.0 * Ip / omega) * keldysh_f(keldysh_gamma(E0, omega, Ip))


# ---------------------------------------------------------------------------
# GASFIR in the same form
# ---------------------------------------------------------------------------


def sfa_saddle_seed(E0, omega, Ip):
    r"""Exact SFA saddle time :math:`T_s = i\operatorname{arcsinh}(\gamma)/\omega`.

    Used as the Newton starting point.  It is the *exact* answer at ``a1 = 0``,
    so Newton only has to correct for the GASFIR terms.  (The static-field seed
    :math:`i\kappa/E_0` badly overshoots at large :math:`\gamma`, where
    :math:`\operatorname{arcsinh}\gamma \ll \gamma`.)
    """
    return 1j * jnp.arcsinh(keldysh_gamma(E0, omega, Ip)) / omega


def monochromatic_saddle(
    E0,
    omega,
    params: KernelParams,
    t=0.0,
    m_eff=None,
    alpha_pol=None,
    cep=0.0,
    n_newton=12,
):
    """Saddle time ``T_s`` of the monochromatic GASFIR phase at moment ``t``.

    Seeded from the *instantaneous* field ``|E0 cos(omega t)|``.  Using the peak
    field instead makes Newton converge to the mirror root (``Im T_s < 0``, an
    exponentially growing and unphysical branch) once ``t`` is far enough off
    the field maximum.

    Returns:
        Complex ``T_s``.  At the exact field zero this is ``nan`` -- the saddle
        genuinely runs off to infinity there; callers mask that region.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)

    def phi(T):
        return phase_from_moments(
            monochromatic_moments(E0, omega, t, T, m_eff, alpha_pol, cep), T, params
        )

    E_inst = jnp.abs(E0 * jnp.cos(omega * t + cep))
    return solve_saddle(phi, sfa_saddle_seed(E_inst, omega, params.E_g), n_newton)


@jax.jit
def gasfir_keldysh_f(E0, omega, params: KernelParams, m_eff=None, alpha_pol=None):
    r"""GASFIR's effective Keldysh function, directly comparable to :func:`keldysh_f`.

    Defined so that the two coincide when GASFIR reduces to SFA:

    .. math::
        f_\mathrm{GASFIR} \equiv -\frac{\omega}{2E_g}\operatorname{Re}\phi(0, T_s)

    Evaluated at the field maximum ``t = 0``, which is where Keldysh's
    cycle-averaged exponent comes from.

    Note:
        The ``-3i\pi/4`` constant in the GASFIR phase is purely imaginary and
        does not enter ``Re phi``, so it needs no special handling.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    # evaluated at the field maximum: theta = omega*t + cep = 0, reached here by
    # taking cep = 0 and t = 0 so that |E| = E0 exactly.
    T_s = monochromatic_saddle(E0, omega, params, 0.0, m_eff, alpha_pol, 0.0)
    mom = monochromatic_moments(E0, omega, 0.0, T_s, m_eff, alpha_pol, 0.0)
    phi = phase_from_moments(mom, T_s, params)
    return -(omega / (2.0 * params.E_g)) * jnp.real(phi)


def gasfir_beta(params: KernelParams, omega):
    r"""The single extra dimensionless parameter, :math:`\beta = a_1 a_2 \omega`.

    ``beta`` is what separates GASFIR from Keldysh at the field maximum.  For the
    shipped H, He, Ne and Ar parameter sets at 800 nm it is about 0.4-0.8, i.e.
    the *same order as* :math:`\gamma` over the usual experimental range -- so
    GASFIR is not a small perturbation of Keldysh there.
    """
    return params.a1 * params.a2 * omega


def gasfir_saddle_s(gamma, beta, n_newton: int = 40):
    r"""Solve :math:`\sinh^2 s + \beta\sinh 2s = \gamma^2` for real ``s``.

    The GASFIR generalisation of Keldysh's :math:`\sinh s = \gamma`.  Derived in
    ``derivations/keldysh_derivation.py``.
    """
    gamma = jnp.asarray(gamma, dtype=jnp.float64)
    beta = jnp.asarray(beta, dtype=jnp.float64)

    def step(s, _):
        g = jnp.sinh(s) ** 2 + beta * jnp.sinh(2.0 * s) - gamma**2
        dg = jnp.sinh(2.0 * s) + 2.0 * beta * jnp.cosh(2.0 * s)
        return jnp.maximum(s - g / dg, 1e-12), None

    s0 = jnp.arcsinh(gamma)  # the beta = 0 answer, an excellent seed
    s, _ = jax.lax.scan(step, s0, None, n_newton)
    return s


@jax.jit
def gasfir_f_closed(gamma, beta):
    r"""Closed-form GASFIR exponent function.

    .. math::
        f(\gamma,\beta) = s + \frac{s}{2\gamma^2}
                            - \frac{\sinh 2s}{4\gamma^2}
                            - \frac{\beta\sinh^2 s}{\gamma^2},
        \qquad \sinh^2 s + \beta\sinh 2s = \gamma^2

    Reduces to :func:`keldysh_f` identically at ``beta = 0`` (proved
    symbolically in ``derivations/keldysh_derivation.py``).

    Expanding about ``beta = 0`` with the envelope theorem,

    .. math::
        f = f_K(\gamma) - \beta + \beta^2\frac{\sqrt{1+\gamma^2}}{\gamma}
            + O(\beta^3),

    so the leading effect of ``a1 a2`` is a constant :math:`+2I_p a_1a_2` in the
    exponent -- degenerate with ``a0`` -- and the first *field-dependent* effect
    is the :math:`O(\beta^2)` term, which is linear in :math:`E_0` and therefore
    has the Tong--Lin form.
    """
    gamma = jnp.asarray(gamma, dtype=jnp.float64)
    s = gasfir_saddle_s(gamma, beta)
    return (
        s
        + s / (2.0 * gamma**2)
        - jnp.sinh(2.0 * s) / (4.0 * gamma**2)
        - beta * jnp.sinh(s) ** 2 / gamma**2
    )


def tong_lin_alpha_equivalent(params: KernelParams):
    r"""The Tong--Lin :math:`\alpha` implied by GASFIR's :math:`O(\beta^2)` term.

    Matching :math:`-\kappa a_1^2a_2^2E_0` against Tong--Lin's
    :math:`-2\alpha E_0/\kappa^5` gives
    :math:`\alpha_\mathrm{eff} = a_1^2a_2^2\kappa^6/2`.

    Valid only while :math:`\beta \ll 1`; for fitted atomic sets it is not, so
    treat this as a structural correspondence rather than a prediction.
    """
    kappa = jnp.sqrt(2.0 * params.E_g)
    return (params.a1 * params.a2) ** 2 * kappa**6 / 2.0


def adk_matching_a4(Ip, Z: float = 1.0, m: int = 0):
    r"""The ``a4`` that would give GASFIR ADK's Coulomb field-scaling.

    GASFIR's rate at the field maximum scales as :math:`E_0^{3+a_4}` in the
    tunnelling limit: :math:`E_0^{7/2+a_4}` from the pre-exponential
    (:math:`\Theta^{3/2+a_4}` with :math:`\Theta_s \propto E_0`, times
    :math:`E_+E_- \propto E_0^2`) and :math:`E_0^{-1/2}` from the saddle width
    :math:`\sqrt{2\pi/(-\phi'')}` with :math:`\phi'' \propto E_0`.  ADK's
    Coulomb factor scales as :math:`E_0^{-(2n^*-|m|-1)}`.  Equating,
    :math:`a_4 = |m| - 2n^* - 2`, which :func:`prefactor_field_power`
    confirms numerically.

    This matches the power only, and only in the static limit, where
    :math:`\Theta_s \propto E_0` (excursion time much larger than ``a1``).  It
    does not reproduce ADK's Coulomb factor itself, and at finite
    :math:`\gamma` the two diverge: PPT replaces :math:`F` by
    :math:`F\sqrt{1+\gamma^2}`, which the ``a4`` term cannot reproduce.  No
    diabatic Coulomb correction reproduces ADK in general; ``a4`` is the
    closest analogue.
    """
    n_star = Z / jnp.sqrt(2.0 * Ip)
    return abs(m) - 2.0 * n_star - 2.0


def sfa_params(E_g, a0=1.0, a1=1e-9, a4=0.0):
    """A :class:`~gasfir.kernel.KernelParams` reduced to plain SFA.

    ``a1 -> 0`` removes both the Gaussian smearing and the ``a1*(a2*xi1 + ...)``
    damping, leaving exactly the SFA action.  ``a1`` is set to a tiny non-zero
    value rather than 0 because ``term0 = i/(T + i a1)`` is evaluated at real
    ``T = 0`` elsewhere in the code.
    """
    return KernelParams(a0=a0, a1=a1, a2=0.0, E_g=E_g, a3=0.0, a4=a4, a5=1.0, a6=1.0)


# ---------------------------------------------------------------------------
# Cycle averaging
# ---------------------------------------------------------------------------


#: Below this fraction of the peak field the saddle recedes towards infinity
#: and the rate is exponentially negligible; those moments are set to zero.
FIELD_CUTOFF = 1e-2


@functools.partial(jax.jit, static_argnames=("n_newton", "field_cutoff"))
def instantaneous_rate(
    E0,
    omega,
    t,
    params: KernelParams,
    m_eff=None,
    alpha_pol=None,
    cep=0.0,
    n_newton=12,
    field_cutoff: float = FIELD_CUTOFF,
):
    """Saddle-point rate at ionization moment(s) ``t``, monochromatic field.

    Same quantity as :func:`~gasfir.quasistatic.monochromatic_rate`, which
    seeds Newton with the static-field saddle at the instantaneous field.  This
    function differs in three ways: it takes a ``cep``, it seeds with the SFA
    saddle at the instantaneous field, and it masks moments as described below.

    **Seed from the local field, not the peak.**  The saddle time grows as the
    instantaneous field weakens, so seeding every ``t`` with the peak-field
    value ``i arcsinh(gamma_peak)/omega`` leaves Newton far from the root near the
    zero crossing -- where it converges to the *mirror* root with
    ``Im T_s < 0``.  That root has the wrong sign of the exponent, so the
    "rate" grows without bound, many orders of magnitude too large.  The seed
    here is :func:`sfa_saddle_seed` with ``gamma`` built from ``|E(t)|``.

    **Reject the unphysical branch.**  Tunnelling requires ``Im T_s > 0``;
    a saddle with ``Im T_s <= 0`` gives rate 0.  Moments where
    ``|E(t)| <= field_cutoff * |E0|`` also give rate 0.

    Args:
        field_cutoff: Fraction of ``E0`` below which the rate is taken as zero.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    t = jnp.atleast_1d(jnp.asarray(t, dtype=jnp.float64))
    E_inst = jnp.abs(E0 * jnp.cos(omega * t + cep))
    alive = E_inst > field_cutoff * jnp.abs(E0)
    E_safe = jnp.where(alive, E_inst, jnp.abs(E0))  # keep 1/E finite when masked

    def one(ti, Ei):
        def phi(T):
            return phase_from_moments(
                monochromatic_moments(E0, omega, ti, T, m_eff, alpha_pol, cep),
                T,
                params,
            )

        T_s = solve_saddle(phi, sfa_saddle_seed(Ei, omega, params.E_g), n_newton)
        mom = monochromatic_moments(E0, omega, ti, T_s, m_eff, alpha_pol, cep)
        d2 = jax.grad(jax.grad(phi, holomorphic=True), holomorphic=True)(T_s)
        width = jnp.sqrt(2.0 * jnp.pi / (-d2))
        r = jnp.real(f_from_moments(mom, T_s, params) * jnp.exp(phi(T_s)) * width)
        return jnp.where(jnp.imag(T_s) > 0.0, r, 0.0)

    return jnp.where(alive, jax.vmap(one)(t, E_safe), 0.0)


@functools.partial(jax.jit, static_argnames=("n_theta", "theta_max", "tol", "n_newton"))
def rate_vs_theta(
    E0,
    omega,
    params: KernelParams,
    m_eff=None,
    alpha_pol=None,
    n_theta: int = 201,
    theta_max: float = 0.995 * jnp.pi / 2,
    tol: float = 1e-9,
    n_newton: int = 40,
):
    r"""Rate as a function of phase :math:`\theta = \omega t + \varphi`.

    Returns ``(theta, rate, residual)`` on :math:`[0, \theta_\max]`.  The rate is
    **even in** :math:`\theta` -- under :math:`\theta\to-\theta` the moments have
    :math:`\xi_1\propto\cos^2\theta` unchanged, :math:`\xi_2\propto\sin^2\theta`
    unchanged, :math:`\bar A` flipped but entering only as :math:`\bar A^2`, and
    :math:`E_\pm` swapped with their product unchanged -- so the half range is
    the whole story.

    **Continuation, not independent solves.**  :math:`T_s(\theta)` is a smooth
    branch, so each point is seeded from the previous one, starting at the field
    maximum where the SFA seed is exact.  Solving each :math:`\theta`
    independently from an instantaneous-field seed fails far from the field
    maximum: the iteration stalls short of the root and returns a bogus,
    far-too-large rate.

    Points whose residual exceeds ``tol``, or whose saddle lands on the wrong
    branch (:math:`\operatorname{Im} T_s \le 0`, reported as ``residual = inf``),
    are returned as rate 0.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)

    def body(T_prev, th):
        t = th / omega

        def phi(T):
            return phase_from_moments(
                monochromatic_moments(E0, omega, t, T, m_eff, alpha_pol, 0.0),
                T,
                params,
            )

        T_s = solve_saddle(phi, T_prev, n_newton=n_newton, trust=0.9)
        resid = saddle_residual(phi, T_s)
        ok = (resid < tol) & (jnp.imag(T_s) > 0.0)

        mom = monochromatic_moments(E0, omega, t, T_s, m_eff, alpha_pol, 0.0)
        d2 = jax.grad(jax.grad(phi, holomorphic=True), holomorphic=True)(T_s)
        width = jnp.sqrt(2.0 * jnp.pi / (-d2))
        r = jnp.real(f_from_moments(mom, T_s, params) * jnp.exp(phi(T_s)) * width)
        # Keep XLA from fusing the rate with the convergence test.  With the
        # fast-math flags, jax 0.12.1 and 0.12.2 compiled the fused step so that
        # points that had converged exactly came out as rate 0 (about one point
        # in six at 800 nm; tests/test_keldysh.py).  The barrier changes no value.
        r, resid, T_s = jax.lax.optimization_barrier((r, resid, T_s))
        ok = (resid < tol) & (jnp.imag(T_s) > 0.0)

        # A converged root on the wrong branch (Im T_s <= 0) is a failure too:
        # report it as an infinite residual so callers see the flag.
        flag = jnp.where(jnp.imag(T_s) > 0.0, resid, jnp.inf)
        # keep a sane seed for the next step even if this one failed
        return jnp.where(ok, T_s, T_prev), (jnp.where(ok, r, 0.0), flag)

    theta = jnp.linspace(0.0, theta_max, n_theta)
    T0 = sfa_saddle_seed(E0, omega, params.E_g)  # exact at the field maximum
    _, (rate, resid) = jax.lax.scan(body, T0, theta)
    return theta, rate, resid


def cycle_average_from_theta(theta, rate, residual, tol: float = 1e-9):
    r"""Cycle-average a :func:`rate_vs_theta` result, with a loss bound.

    Returns ``(mean_rate, tail_bound)`` where ``tail_bound`` is an upper bound
    on the *fraction* of the average discarded with the unconverged tail.
    Because the rate decreases monotonically in :math:`\theta`, the discarded
    region contributes at most ``rate(theta*) * (pi/2 - theta*)``.

    **Check ``tail_bound``.**  It is negligible at 800 nm (below 1e-3 for
    ``H_QS`` at 1e14 W/cm^2, asserted in ``tests/test_keldysh.py``) but grows
    with :math:`\beta = a_1a_2\omega`, i.e. towards short wavelengths; once it
    is not small the cycle average must not be trusted.
    """
    theta = jnp.asarray(theta)
    rate = jnp.asarray(rate)
    ok = jnp.asarray(residual) <= tol

    integral = jnp.trapezoid(rate, theta)
    mean = integral * 2.0 / jnp.pi  # (1/2pi) * 4 * quarter-cycle integral

    n_ok = jnp.sum(ok)
    theta_star = theta[jnp.maximum(n_ok - 1, 0)]
    r_star = rate[jnp.maximum(n_ok - 1, 0)]
    tail = r_star * (jnp.pi / 2.0 - theta_star)
    return mean, tail / jnp.maximum(integral, 1e-300)


@functools.partial(jax.jit, static_argnames=("n_t",))
def cycle_averaged_rate(
    E0, omega, params: KernelParams, m_eff=None, alpha_pol=None, n_t: int = 201
):
    r"""Cycle-averaged rate :math:`\bar W = \frac{\omega}{2\pi}\int_0^{2\pi/\omega} r(t)\,dt`.

    This is the quantity Keldysh theory predicts.  The rate is integrated over
    the quarter cycle :math:`\theta = \omega t \in [0, \theta_\max]`, with
    :math:`\theta_\max = 0.995\,\pi/2`, and the mean is that integral times
    :math:`2/\pi`.  This uses two symmetries of :math:`\cos(\omega t)`: the
    rate is even in :math:`\theta` (see :func:`rate_vs_theta`), and it is
    unchanged by :math:`\theta \to \theta + \pi` because it depends on the
    field only through even powers.  The full-cycle integral is therefore four
    times the quarter-cycle one.

    Unlike :func:`gasfir_keldysh_f` this *does* see ``a3``, whose ``xi2`` term
    vanishes at the field maximum but not away from it.

    The rate is computed by :func:`rate_vs_theta` (continuation in phase).

    Warning:
        The saddle branch terminates at some :math:`\theta^* < \pi/2` -- see
        :func:`rate_vs_theta` -- and that tail is set to zero.  At 800 nm the
        discarded fraction is negligible, but it grows towards short
        wavelengths, where it can become a sizeable fraction and this average
        is **not** trustworthy.  Use :func:`cycle_averaged_rate_with_bound` to
        get the number and its bound together.

    Args:
        n_t: Samples across the quarter cycle in :math:`\theta`.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    mean, _ = cycle_averaged_rate_with_bound(E0, omega, params, m_eff, alpha_pol, n_t)
    return mean


@functools.partial(jax.jit, static_argnames=("n_t",))
def cycle_averaged_rate_with_bound(
    E0, omega, params: KernelParams, m_eff=None, alpha_pol=None, n_t: int = 201
):
    """As :func:`cycle_averaged_rate`, but also returns the discarded-tail bound.

    Returns:
        ``(mean_rate, tail_bound)``.  Treat the average as unreliable once
        ``tail_bound`` is not small -- it grows with
        :math:`\\beta = a_1a_2\\omega`, i.e. towards short wavelengths.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)
    theta, rate, resid = rate_vs_theta(E0, omega, params, m_eff, alpha_pol, n_theta=n_t)
    return cycle_average_from_theta(theta, rate, resid)


# ---------------------------------------------------------------------------
# The Coulomb slot: effective field power of the pre-exponential
# ---------------------------------------------------------------------------


def prefactor_field_power(E0, omega, params: KernelParams, m_eff=None, alpha_pol=None):
    r"""Effective power of :math:`E_0` carried by GASFIR's pre-exponential.

    Splits the rate at the field maximum into exponent and prefactor,
    :math:`W = P(E_0)\,e^{\phi_s(E_0)}`, and returns

    .. math::
        \frac{d\ln P}{d\ln E_0}
        = \frac{d\ln W}{d\ln E_0} - \frac{d\operatorname{Re}\phi_s}{d\ln E_0},

    both by autodiff.  This is the slot ADK fills with its Coulomb factor, so
    comparing against :func:`adk_prefactor_field_power` shows how close a given
    ``a4`` comes to ADK's Coulomb field scaling.
    """
    m_eff, alpha_pol = _medium(params, m_eff, alpha_pol)

    def log_rate(lnE):
        return jnp.log(
            jnp.abs(
                instantaneous_rate(
                    jnp.exp(lnE), omega, jnp.array([0.0]), params, m_eff, alpha_pol
                )[0]
            )
        )

    def exponent(lnE):
        E = jnp.exp(lnE)
        T_s = monochromatic_saddle(E, omega, params, 0.0, m_eff, alpha_pol)
        return jnp.real(
            phase_from_moments(
                monochromatic_moments(E, omega, 0.0, T_s, m_eff, alpha_pol),
                T_s,
                params,
            )
        )

    lnE = jnp.log(jnp.asarray(E0, dtype=jnp.float64))
    return jax.grad(log_rate)(lnE) - jax.grad(exponent)(lnE)


def adk_prefactor_field_power(Ip, Z: float = 1.0, m: int = 0):
    r"""ADK's Coulomb power, :math:`d\ln P/d\ln F = -(2n^*-|m|-1)`.

    ADK's prefactor is :math:`(2\kappa^3/F)^{2n^*-|m|-1}` with
    :math:`n^* = Z/\sqrt{2I_p}`, so it *falls* with field -- the opposite sign
    to a short-range prefactor, which is exactly the Coulomb enhancement at low
    field.
    """
    n_star = Z / jnp.sqrt(2.0 * Ip)
    return -(2.0 * n_star - abs(m) - 1.0)
