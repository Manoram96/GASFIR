"""Tests for quasi-static saddle-point rates, monochromatic rates, ADK, and Tong-Lin."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.parameter_sets import get_parameters
from gasfir.quasistatic import (
    adk_rate,
    analytic_static_saddle,
    monochromatic_moments,
    monochromatic_rate,
    phase_from_moments,
    quasistatic_rate,
    saddle_residual,
    solve_saddle,
    static_moments,
    tong_lin_rate,
)


def test_monochromatic_moments_reduce_to_static_as_omega_goes_to_zero():
    E0 = 0.06
    T = 5.0 + 12.0j
    m_s = static_moments(E0, T, m_eff=0.8, alpha_pol=1.5)
    m_m = monochromatic_moments(E0, 1e-7, 0.0, T, m_eff=0.8, alpha_pol=1.5)
    for field_name in ("Ep", "Em", "xi1", "xi2", "Abar2", "A2bar", "dintE2", "u", "v"):
        np.testing.assert_allclose(
            np.asarray(getattr(m_m, field_name)),
            np.asarray(getattr(m_s, field_name)),
            rtol=1e-6,
            atol=1e-10,
        )


def test_solve_saddle_matches_analytic_static_saddle():
    params = get_parameters("Ar_SAE").to_kernel_params()
    E = 0.07
    t_exact = analytic_static_saddle(E, params, m_eff=params.m_eff)

    def phi(T):
        return phase_from_moments(static_moments(E, T, m_eff=params.m_eff), T, params)

    # Perturb starting guess by 15% and verify Newton converges to analytic root
    t_solved = solve_saddle(phi, t_exact * 1.15)
    assert float(saddle_residual(phi, t_solved)) < 1e-12
    np.testing.assert_allclose(np.asarray(t_solved), np.asarray(t_exact), rtol=1e-10)


def test_quasistatic_rate_is_monotonic_and_zero_at_zero_field():
    params = get_parameters("H_QS").to_kernel_params()
    fields = jnp.array([0.0, 0.03, 0.05, 0.08, 0.12])
    rates = np.asarray(quasistatic_rate(fields, params))
    assert rates[0] == 0.0
    assert np.all(rates[1:] > 0.0)
    assert np.all(np.diff(rates[1:]) > 0.0)


def test_quasistatic_rate_is_finite_in_large_batches():
    """Regression test for a fused-codegen NaN (fixed by ``_cabs``).

    ``jnp.abs`` on complex128 lowers to a scaled sqrt that XLA's fused CPU
    code evaluates as 0/0 when a Newton step in :func:`solve_saddle` hits
    exact convergence (``delta == 0``).  The failure was batch-size dependent:
    scalar calls were always finite while batches of >~50 fields returned
    scattered NaNs (18/400 for H_QS, up to 81/400 for Si_TBmBJ).
    """
    fields = jnp.linspace(0.005, 0.2, 400)
    for name in ("H_QS", "Ar_SAE", "SiO2_Ulmic"):
        params = get_parameters(name).to_kernel_params()
        rates = np.asarray(quasistatic_rate(fields, params))
        assert np.all(np.isfinite(rates)), f"{name}: NaN in batched quasistatic_rate"


def test_monochromatic_rate_converges_to_quasistatic_at_low_frequency():
    params = get_parameters("H_TDSE_diabatic").to_kernel_params()
    E0 = 0.06
    r_qs = float(quasistatic_rate(jnp.array([E0]), params)[0])
    r_mono = float(monochromatic_rate(E0, 1e-5, jnp.array([0.0]), params)[0])
    assert r_mono == pytest.approx(r_qs, rel=1e-4)


def test_adk_and_tong_lin_rates_are_positive_and_differentiable():
    fields = jnp.array([0.0, 0.04, 0.06, 0.08])
    r_adk = np.asarray(adk_rate(fields, 0.5))
    r_tl = np.asarray(tong_lin_rate(fields, 0.5))
    assert r_adk[0] == 0.0 and r_tl[0] == 0.0
    assert np.all(r_adk[1:] > r_tl[1:])  # Tong-Lin suppresses high-field ADK
    assert np.all(r_tl[1:] > 0.0)

    # Differentiable wrt field
    grad_fn = jax.grad(lambda f: adk_rate(f, 0.5)[0])
    assert float(grad_fn(jnp.array([0.06]))[0]) > 0.0

    with pytest.raises(KeyError, match="Tong-Lin alpha"):
        tong_lin_rate(fields, 0.33)
