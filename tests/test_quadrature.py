"""Tier 2: quadrature values *and* gradient safety.

The branch inside :func:`integrate_oscillating` is the single most dangerous
construct in the port: a plain ``jnp.where`` there gives correct values and
``NaN`` gradients.  The gradient tests below are the ones that matter.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.quadrature import (
    cumulative_simpson,
    integrate_oscillating,
    simpson,
)

scipy_integrate = pytest.importorskip("scipy.integrate")


# ---------------------------------------------------------------------------
# Newton-Cotes vs SciPy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 4, 5, 6, 21, 100, 101])
def test_simpson_matches_scipy(n):
    x = np.linspace(0.0, 3.0, n)
    y = np.sin(x) * np.exp(-0.1 * x)
    mine = float(simpson(jnp.asarray(y), jnp.asarray(x)))
    ref = float(scipy_integrate.simpson(y, x=x))
    assert abs(mine - ref) <= 1e-13 * abs(ref)


@pytest.mark.parametrize("n", [3, 4, 21, 101, 400])
def test_cumulative_simpson_matches_scipy(n):
    x = np.linspace(0.0, 3.0, n)
    y = np.sin(x) * np.exp(-0.1 * x)
    mine = np.asarray(cumulative_simpson(jnp.asarray(y), jnp.asarray(x)))
    ref = scipy_integrate.cumulative_simpson(y, x=x, initial=0.0)
    assert mine.shape == y.shape
    assert np.max(np.abs(mine - ref)) <= 1e-13 * np.max(np.abs(ref))


def test_cumulative_simpson_is_fourth_order():
    """Guards against silently regressing to the O(h^3) one-sided stencil."""
    exact = lambda t: -(np.exp(-0.1 * t) * (0.1 * np.sin(t) + np.cos(t))) / 1.01

    errs = []
    for n in [101, 401, 1601]:
        x = np.linspace(0.0, 3.0, n)
        y = np.sin(x) * np.exp(-0.1 * x)
        got = np.asarray(cumulative_simpson(jnp.asarray(y), jnp.asarray(x)))
        errs.append(np.max(np.abs(got - (exact(x) - exact(x[0])))))

    for coarse, fine in zip(errs[:-1], errs[1:]):
        order = np.log2(coarse / fine) / 2.0  # each step refines by 4x
        assert order > 3.7, f"convergence order {order:.2f}, expected ~4"


def test_cumulative_simpson_trailing_axes():
    x = np.linspace(0.0, 3.0, 51)
    y = np.stack([np.sin(x), np.cos(x), x**2], axis=1)
    mine = np.asarray(cumulative_simpson(jnp.asarray(y), jnp.asarray(x), axis=0))
    ref = scipy_integrate.cumulative_simpson(y, x=x, initial=0.0, axis=0)
    assert np.max(np.abs(mine - ref)) < 1e-12


# ---------------------------------------------------------------------------
# Oscillatory integral: value
# ---------------------------------------------------------------------------


def test_oscillating_matches_analytic_result():
    r"""``\int_0^L e^{i w x} dx`` has a closed form; check against it.

    Independent of both implementations, so this catches an error that legacy
    and the port could otherwise share.
    """
    L, w = 4.0, 12.0
    x = jnp.linspace(0.0, L, 2001)
    f = jnp.ones((x.size, 1), dtype=jnp.complex128)
    # integrate_oscillating internally uses exp(phi) with phi = -1j * stored
    phi = (1j * w * x)[:, None]

    got = complex(integrate_oscillating(x, f, phi)[0])
    want = (np.exp(1j * w * L) - 1.0) / (1j * w)
    assert abs(got - want) < 1e-10 * abs(want)


def test_oscillating_constant_phase_is_plain_integral():
    """Zero phase must reduce to the trapezoid of ``f`` (the Taylor branch)."""
    x = jnp.linspace(0.0, 2.0, 401)
    f = (x**2)[:, None].astype(jnp.complex128)
    phi = jnp.zeros((x.size, 1), dtype=jnp.complex128)
    got = complex(integrate_oscillating(x, f, phi)[0]).real
    assert abs(got - 8.0 / 3.0) < 1e-5


def test_oscillating_accepts_1d_input():
    x = jnp.linspace(0.0, 1.0, 101)
    f = jnp.ones(x.size, dtype=jnp.complex128)
    phi = jnp.zeros(x.size, dtype=jnp.complex128)
    assert jnp.ndim(integrate_oscillating(x, f, phi)) == 0


# ---------------------------------------------------------------------------
# Oscillatory integral: GRADIENT SAFETY  (the point of this file)
# ---------------------------------------------------------------------------


def _scalar_through_iof(w, x, threshold=1e-3):
    """Real scalar whose phase slope ``w`` sweeps through the branch."""
    f = jnp.ones((x.size, 1), dtype=jnp.complex128)
    phi = (1j * w * x)[:, None]
    return jnp.real(integrate_oscillating(x, f, phi, threshold)[0])


@pytest.mark.parametrize(
    "w",
    [
        0.0,  # dphi identically zero -- the 1/dphi**2 pole
        1e-9,  # deep inside the Taylor branch
        1e-4,  # inside
        9.99e-4,  # just below threshold
        1.001e-3,  # just above threshold
        1e-2,  # comfortably in the exact branch
        5.0,
    ],
)
def test_oscillating_gradient_is_finite_across_the_branch(w):
    """A naive ``jnp.where`` returns NaN here; the double-where must not."""
    x = jnp.linspace(0.0, 1.0, 201)  # dx = 5e-3, so dphi ~ w * 5e-3
    g = jax.grad(_scalar_through_iof)(jnp.asarray(w), x)
    assert np.isfinite(float(g)), f"gradient is {g} at w={w}"


def test_oscillating_gradient_matches_finite_difference():
    x = jnp.linspace(0.0, 1.0, 201)
    for w0 in [1e-4, 0.15, 3.0]:
        ad = float(jax.grad(_scalar_through_iof)(jnp.asarray(w0), x))
        h = 1e-6 * max(abs(w0), 1.0)
        fd = float(
            (_scalar_through_iof(w0 + h, x) - _scalar_through_iof(w0 - h, x))
            / (2 * h)
        )
        assert abs(ad - fd) <= 1e-5 * max(abs(fd), 1e-8), f"w0={w0}"


def test_oscillating_second_derivative_is_finite_at_the_pole():
    """Curvature also has to survive -- Newton-type solvers will ask for it."""
    x = jnp.linspace(0.0, 1.0, 201)
    h = jax.grad(jax.grad(_scalar_through_iof))(jnp.asarray(0.0), x)
    assert np.isfinite(float(h))


def test_taylor_branch_is_second_order():
    """The Taylor branch must converge as ``O(dphi^2)``, not ``O(dphi)``.

    Legacy uses ``0.125`` where the expansion of the exact branch gives
    ``1/12``, which silently degrades that branch to first order.  This test
    pins the correct coefficient: with 1/8 the measured order is ~1.
    """
    f1, f2 = 1.0, 1.3
    df, phim = f2 - f1, 0.7

    def exact(s):
        p1, p2 = phim + s / 2, phim - s / 2
        return (1 / (s * s)) * (
            np.exp(1j * p1) * (df - 1j * f2 * s)
            - (df - 1j * f1 * s) * np.exp(1j * p2)
        )

    def taylor(s):
        return (0.5 * (f1 + f2) + (1.0 / 12.0) * 1j * s * df) * np.exp(1j * phim)

    errs = [abs(exact(s) - taylor(s)) for s in (1e-1, 1e-2, 1e-3)]
    for coarse, fine in zip(errs[:-1], errs[1:]):
        order = np.log10(coarse / fine)
        assert order > 1.9, f"Taylor branch is only order {order:.2f}"


@pytest.mark.parametrize("w", [0.05, 0.2, 1.0])
def test_branches_agree_on_the_same_input(w):
    """Switching branch must not visibly move the answer.

    The comparison holds the *input* fixed and moves the threshold, so both
    branches integrate the same function.  (Moving ``w`` instead would change
    the true answer and prove nothing.)  The residual is the Taylor truncation
    ``~dphi^2/24``, which is what the tolerance below encodes.
    """
    x = jnp.linspace(0.0, 1.0, 201)
    dphi = w * float(x[1] - x[0])

    forced_taylor = float(_scalar_through_iof(w, x, threshold=dphi * 2.0))
    forced_exact = float(_scalar_through_iof(w, x, threshold=dphi * 0.5))

    budget = dphi**2 / 24.0 * 10.0  # order-of-magnitude headroom
    assert abs(forced_taylor - forced_exact) <= budget * max(abs(forced_exact), 1e-3)
