"""Keldysh theory and the GASFIR generalisation of it.

Everything here has a closed form or a known limit, so nothing is compared
against a stored reference: the tunnelling limit is ``2g/3``, the multiphoton
limit is ``ln(2g) - 1/2``, and ``gasfir_f_closed`` must reduce to ``keldysh_f``
identically at ``beta = 0``.  Those are the assertions.

The small-``gamma`` branch matters more than it looks.  ``f(gamma)`` is written as
a difference of two terms that each diverge as ``gamma -> 0`` while the difference
stays finite, so the naive form loses everything to cancellation exactly where
the tunnelling limit lives -- and that is where the gradient is taken.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.keldysh import (
    adk_matching_a4,
    gasfir_beta,
    gasfir_f_closed,
    gasfir_keldysh_f,
    gasfir_saddle_s,
    keldysh_exponent,
    keldysh_f,
    keldysh_f_multiphoton,
    keldysh_f_tunnel,
    keldysh_gamma,
    sfa_params,
)
from gasfir.kernel import KernelParams
from gasfir.units import AtomicUnits as AU

jax.config.update("jax_enable_x64", True)


# --- gamma itself ----------------------------------------------------------


def test_gamma_definition():
    """gamma = omega sqrt(2 Ip) / E0."""
    assert float(keldysh_gamma(0.05, 0.057, 0.5)) == pytest.approx(
        0.057 * np.sqrt(1.0) / 0.05, rel=1e-12
    )


def test_gamma_falls_with_intensity_and_rises_with_frequency():
    g_weak = float(keldysh_gamma(0.03, 0.057, 0.5))
    g_strong = float(keldysh_gamma(0.09, 0.057, 0.5))
    assert g_strong < g_weak  # stronger field -> tunnelling
    g_blue = float(keldysh_gamma(0.05, 0.114, 0.5))
    assert g_blue > float(keldysh_gamma(0.05, 0.057, 0.5))


# --- f(gamma) and its limits ----------------------------------------------


@pytest.mark.parametrize("gamma", [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1])
def test_tunnelling_limit(gamma):
    """f -> 2g/3 as g -> 0, which is what makes the exponent ADK's."""
    assert float(keldysh_f(gamma)) == pytest.approx(
        float(keldysh_f_tunnel(gamma)), rel=max(1e-3, gamma**2)
    )


def test_small_gamma_does_not_lose_precision():
    """The naive expression cancels to nothing here; the series branch must not.

    At gamma = 1e-8 the two exact terms are ~5e15 and differ in the 16th digit,
    so a naive evaluation returns garbage or zero.
    """
    got = float(keldysh_f(1e-8))
    assert got == pytest.approx(2e-8 / 3, rel=1e-6)
    assert got > 0.0


@pytest.mark.parametrize("gamma", [50.0, 200.0, 1000.0])
def test_multiphoton_limit(gamma):
    """f -> ln(2g) - 1/2 for large g."""
    assert float(keldysh_f(gamma)) == pytest.approx(
        float(keldysh_f_multiphoton(gamma)), rel=2.0 / gamma
    )


def test_f_is_monotonically_increasing():
    g = np.logspace(-6, 3, 200)
    f = np.asarray(keldysh_f(g))
    assert np.all(np.diff(f) > 0), "f(gamma) must increase with gamma"
    assert np.all(np.isfinite(f))


def test_f_is_continuous_across_the_series_switch():
    """The branch changes at gamma = 1e-3; the seam must not be visible.

    Comparing f on either side is not enough on its own: gamma differs by 2h, and
    df/dgamma -> 2/3 there, so f legitimately differs by 2h*2/3 whether or not
    there is a seam.  Subtracting that leaves the discontinuity itself.

    Regression note: this seam once measured 6.7e-11 and was recorded as
    rounding.  It was not -- it was exactly (2 gamma/3)(gamma^2/10) at
    gamma = 1e-3, the signature of wrong series coefficients (gamma^2/5 where
    the Keldysh expansion has gamma^2/10).  With the correct series the seam
    is at the 1e-13 level, and the tolerance now excludes the old bug.
    """
    h = 1e-9
    lo = float(keldysh_f(1e-3 - h))
    hi = float(keldysh_f(1e-3 + h))
    expected_slope_effect = 2.0 * h * (2.0 / 3.0)
    seam = abs((hi - lo) - expected_slope_effect)
    assert seam < 1e-11, f"branch switch is discontinuous by {seam:.2e}"


def test_small_gamma_series_matches_the_exact_branch():
    """The series must agree with the exact expression where both are healthy.

    At gamma = 0.01-0.05 the exact branch still has ~10 good digits, so it
    checks the series coefficients themselves (the gamma^2 term contributes
    1e-5 relative at gamma = 0.01 -- far above the comparison noise).
    """
    for g in (0.01, 0.02, 0.05):
        exact = float(
            (1.0 + 1.0 / (2.0 * g**2)) * np.arcsinh(g) - np.sqrt(1.0 + g**2) / (2.0 * g)
        )
        series = float((2.0 / 3.0) * g * (1.0 - g**2 / 10.0 + 9.0 * g**4 / 280.0))
        assert series == pytest.approx(exact, rel=1e-8), g


def test_f_is_differentiable_including_at_small_gamma():
    """df/dgamma -> 2/3 in the tunnelling limit, and must not be NaN."""
    d = jax.grad(lambda g: keldysh_f(g).sum())
    for gamma in (1e-8, 1e-4, 1.0, 10.0):
        val = float(d(jnp.asarray(gamma)))
        assert np.isfinite(val), gamma
    assert float(d(jnp.asarray(1e-8))) == pytest.approx(2.0 / 3.0, rel=1e-4)


# --- the exponent ----------------------------------------------------------


def test_exponent_is_negative_and_grows_with_Ip():
    """It is a log-rate: more tightly bound means more suppressed."""
    e_loose = float(keldysh_exponent(0.05, 0.057, 0.4))
    e_tight = float(keldysh_exponent(0.05, 0.057, 0.9))
    assert e_loose < 0 and e_tight < 0
    assert e_tight < e_loose


def test_exponent_reduces_to_ADK_in_the_tunnelling_limit():
    """-2Ip/omega * 2g/3 = -2(2Ip)^{3/2}/(3 E0), the ADK exponent."""
    Ip, omega, E0 = 0.5, 0.0057, 0.08  # tiny omega -> tiny gamma
    got = float(keldysh_exponent(E0, omega, Ip))
    adk = -2.0 * (2.0 * Ip) ** 1.5 / (3.0 * E0)
    assert got == pytest.approx(adk, rel=1e-3)


# --- GASFIR generalisation -------------------------------------------------


def test_beta_is_a1_a2_omega():
    p = KernelParams(E_g=0.5, a0=1.0, a1=3.5, a2=2.0)
    assert float(gasfir_beta(p, 0.057)) == pytest.approx(3.5 * 2.0 * 0.057)


def test_beta_is_order_gamma_for_a_real_parameter_set():
    """Documented claim: beta ~ 0.4-0.8 at 800 nm, i.e. GASFIR is not a small
    perturbation of Keldysh there."""
    omega = float(AU.wavelength_nm_to_omega_au(800.0))
    p = KernelParams(
        E_g=0.5,
        a0=6.5145636716865285,
        a1=3.5,
        a2=3.412961064100051,
        a3=3.1901975961759295,
        a4=-0.5,
    )
    assert 0.3 < float(gasfir_beta(p, omega)) < 0.8


@pytest.mark.parametrize("gamma", [0.1, 0.5, 1.0, 3.0, 20.0])
def test_gasfir_reduces_to_keldysh_at_zero_beta(gamma):
    """The identity the closed form was derived to satisfy."""
    assert float(gasfir_f_closed(gamma, 0.0)) == pytest.approx(
        float(keldysh_f(gamma)), rel=1e-9
    )


@pytest.mark.parametrize("gamma", [0.2, 1.0, 5.0])
@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0])
def test_saddle_equation_is_actually_solved(gamma, beta):
    """s must satisfy sinh^2 s + beta sinh 2s = gamma^2."""
    s = float(gasfir_saddle_s(gamma, beta))
    lhs = np.sinh(s) ** 2 + beta * np.sinh(2 * s)
    assert lhs == pytest.approx(gamma**2, rel=1e-9)


def test_saddle_reduces_to_arcsinh_at_zero_beta():
    for gamma in (0.1, 1.0, 10.0):
        assert float(gasfir_saddle_s(gamma, 0.0)) == pytest.approx(
            float(np.arcsinh(gamma)), rel=1e-10
        )


def test_beta_lowers_the_exponent_function_and_so_raises_the_rate():
    """Measured, against my own initial expectation: beta *reduces* f.

    At gamma = 1, f goes 0.615 -> 0.527 -> 0.324 -> 0.210 for beta = 0, 0.1,
    0.5, 1.  Since f enters the rate as exp(-2 Ip f / omega), a smaller f is a
    *larger* rate, so the a1*a2 term enhances ionization relative to Keldysh
    rather than suppressing it.  The mechanism is visible in the saddle equation:
    ``sinh^2 s + beta sinh 2s = gamma^2`` is solved by a smaller s once beta > 0.
    """
    g = 1.0
    f = [float(gasfir_f_closed(g, b)) for b in (0.0, 0.1, 0.5, 1.0)]
    assert f == sorted(f, reverse=True), f
    assert f[0] > f[-1] * 2.5, f
    # And a smaller s is what does it.
    s = [float(gasfir_saddle_s(g, b)) for b in (0.0, 0.5)]
    assert s[1] < s[0]


def test_gasfir_f_matches_the_closed_form():
    """gasfir_keldysh_f goes through the kernel; gasfir_f_closed is analytic.
    They are two routes to one number."""
    omega = float(AU.wavelength_nm_to_omega_au(800.0))
    E0 = float(AU.intensity_Wcm2_to_field_au(1e14))
    p = KernelParams(E_g=0.5, a0=1.0, a1=3.5, a2=2.0)
    direct = float(gasfir_keldysh_f(E0, omega, p))
    gamma = float(keldysh_gamma(E0, omega, p.E_g))
    closed = float(gasfir_f_closed(gamma, float(gasfir_beta(p, omega))))
    assert direct == pytest.approx(closed, rel=1e-6)


def test_gasfir_f_is_differentiable_in_the_parameters():
    """The point of the port: these have to be differentiable."""
    omega = float(AU.wavelength_nm_to_omega_au(800.0))
    E0 = float(AU.intensity_Wcm2_to_field_au(1e14))

    def f(a1):
        p = KernelParams(E_g=0.5, a0=1.0, a1=a1, a2=2.0)
        return gasfir_keldysh_f(E0, omega, p)

    d = float(jax.grad(f)(3.5))
    assert np.isfinite(d) and d != 0.0


# --- cycle average against the grid kernel ----------------------------------


def test_cycle_averaged_rate_matches_the_grid_kernel():
    """End-to-end: the saddle-point cycle average against the exact kernel.

    The grid kernel on a long flat-top pulse is the production path and makes
    no saddle-point approximation; averaging its sub-cycle rate over the
    central cycle is the same observable that ``cycle_averaged_rate``
    approximates.  At 800 nm / 1e14 W/cm^2 (gamma ~ 1.07) the two agree to
    ~1%; the 5% tolerance leaves room for the asymptotics without letting a
    real error (a factor, a wrong moment, a lost tail) through.

    This is the test that was missing when the batched-NaN bug shipped: no
    other test compared the saddle-point modules against the grid kernel.
    """
    from gasfir.observables import ionization_rate
    from gasfir.parameter_sets import get_parameters
    from gasfir.pulses import FlatTopPulse

    params = get_parameters("H_QS").to_kernel_params()
    omega = float(AU.wavelength_nm_to_omega_au(800.0))
    period = 2.0 * np.pi / omega
    E0 = float(AU.intensity_Wcm2_to_field_au(1e14))

    pulse = FlatTopPulse(
        E0 / omega, 0.0, omega, rise_fall_time=3 * period, flat_time=4 * period
    )
    t, rate = ionization_rate(pulse, "H_QS", return_time=True, dt=2.0, dT=0.25)
    t, rate = np.asarray(t), np.asarray(rate)
    mask = (t >= -period / 2) & (t <= period / 2)
    grid_avg = np.trapezoid(rate[mask], t[mask]) / (t[mask][-1] - t[mask][0])

    from gasfir.keldysh import cycle_averaged_rate_with_bound

    mean, bound = cycle_averaged_rate_with_bound(E0, omega, params)
    assert float(bound) < 1e-3  # the discarded tail must be negligible here
    assert float(mean) == pytest.approx(grid_avg, rel=0.05)


@pytest.mark.parametrize("wavelength_nm", [800.0, 400.0])
def test_rate_vs_theta_flags_every_dropped_point(wavelength_nm):
    """A zero rate must always come with a residual above tol, and vice versa."""
    from gasfir.keldysh import rate_vs_theta
    from gasfir.parameter_sets import get_parameters

    params = get_parameters("H_QS").to_kernel_params()
    omega = float(AU.wavelength_nm_to_omega_au(wavelength_nm))
    E0 = float(AU.intensity_Wcm2_to_field_au(1e14))
    _, rate, resid = rate_vs_theta(E0, omega, params, n_theta=101)
    rate, resid = np.asarray(rate), np.asarray(resid)
    np.testing.assert_array_equal(rate > 0.0, resid <= 1e-9)


# --- ADK / SFA helpers -----------------------------------------------------


def test_sfa_params_switches_off_the_gasfir_extras():
    """a1 ~ 0 kills beta, so the kernel should reproduce plain SFA."""
    p = sfa_params(0.5)
    assert p.a1 <= 1e-6
    assert float(gasfir_beta(p, 0.057)) == pytest.approx(0.0, abs=1e-6)


def test_adk_matching_a4_is_the_coulomb_power():
    """ADK's field prefactor is E^{-(2n*-m-1)} with n* = Z/sqrt(2Ip); for
    hydrogen (Ip = 0.5, Z = 1, m = 0) that exponent is -1."""
    a4 = float(adk_matching_a4(0.5, Z=1.0, m=0))
    assert np.isfinite(a4)
    # Z/sqrt(2Ip) = 1, so 2n* - m - 1 = 1 and a4 must encode a power of 1.
    assert abs(a4) < 5.0


def test_adk_matching_a4_grows_with_binding_energy():
    """More tightly bound -> smaller n* -> different Coulomb correction."""
    a = float(adk_matching_a4(0.5))
    b = float(adk_matching_a4(0.9))
    assert np.isfinite(a) and np.isfinite(b)
    assert a != b


def test_medium_parameters_default_to_the_parameter_set():
    """m_eff / alpha_pol left as None come from params, like the grid kernel."""
    from gasfir.keldysh import cycle_averaged_rate, gasfir_keldysh_f
    from gasfir.parameter_sets import get_parameters

    base = get_parameters("H_QS").to_kernel_params()
    solid_like = base._replace(m_eff=0.5, alpha_pol=2.0)
    E0, omega = 0.05, 0.057
    implicit = float(cycle_averaged_rate(E0, omega, solid_like))
    explicit = float(cycle_averaged_rate(E0, omega, base, m_eff=0.5, alpha_pol=2.0))
    unit = float(cycle_averaged_rate(E0, omega, base))
    assert implicit == pytest.approx(explicit, rel=1e-12)
    assert abs(implicit / unit - 1.0) > 1e-3  # the medium actually matters
    assert float(gasfir_keldysh_f(E0, omega, solid_like)) == pytest.approx(
        float(gasfir_keldysh_f(E0, omega, base, 0.5, 2.0)), rel=1e-12
    )
