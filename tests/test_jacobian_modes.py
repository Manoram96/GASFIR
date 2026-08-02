"""The three Jacobian modes, on an analytic residual with a known derivative.

``fd`` is the default for every fit, so its correctness is not a side issue.
These use a closed-form residual rather than the kernel: the exact Jacobian is
then known independently of JAX, the tests run in milliseconds, and they can be
run beside a live fit without competing for the machine.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax import resources as R
from gasfir_jax.retrieval import Parameters, RetrievalConfig, make_jacobian

MODES = ["fd", "columnwise", "batched"]


def _problem(lo=-10.0, hi=10.0, start=(0.7, -1.3, 2.1)):
    """``r = C x + s x0 x1 + q x2^3``, with J known in closed form.

    The cubic matters.  A bilinear term is *linear in each variable separately*,
    so a one-sided difference of it is algebraically exact at any step and only
    round-off remains -- which makes a large step look better than a small one
    and hides any step-size bug.  ``x2^3`` gives a non-zero second derivative in
    a single direction, so truncation actually grows with h, as it does for the
    real kernel.
    """
    rng = np.random.default_rng(0)
    C = rng.normal(size=(9, 3))
    s = rng.normal(size=9)
    q = rng.normal(size=9)

    def residual(values):
        x = jnp.array([values["p0"], values["p1"], values["p2"]])
        return (jnp.asarray(C) @ x + jnp.asarray(s) * x[0] * x[1]
                + jnp.asarray(q) * x[2] ** 3)

    def exact(x):
        J = C.copy()
        J[:, 0] += s * x[1]
        J[:, 1] += s * x[0]
        J[:, 2] += 3.0 * q * x[2] ** 2
        return J

    p = Parameters()
    for i, v in enumerate(start):
        p.add(f"p{i}", float(v), vary=True, min=lo, max=hi)
    return residual, exact, p


@pytest.fixture(autouse=True)
def _reset_tangent_width():
    yield
    R.set_tangent_width(0)


@pytest.mark.parametrize("mode", MODES)
def test_jacobian_matches_the_analytic_one(mode):
    residual, exact, params = _problem()
    cfg = RetrievalConfig(lm_jacobian_mode=mode, verbose=False)
    jac, resolved, _ = make_jacobian(residual, params, cfg)
    assert resolved == mode
    got = jac(params.to_vector())
    want = exact(params.to_vector())
    # FD is 2-point, so it carries truncation error ~ h*|f''|/2; AD is exact.
    tol = 1e-4 if mode == "fd" else 1e-10
    assert np.allclose(got, want, rtol=tol, atol=tol), np.abs(got - want).max()


def test_modes_agree_with_each_other():
    residual, _, params = _problem()
    out = {}
    for mode in MODES:
        jac, _, _ = make_jacobian(
            residual, params, RetrievalConfig(lm_jacobian_mode=mode,
                                              verbose=False))
        out[mode] = jac(params.to_vector())
    assert np.allclose(out["columnwise"], out["batched"], rtol=1e-12,
                       atol=1e-12)
    assert np.allclose(out["fd"], out["batched"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mode,width", [("fd", 0), ("columnwise", 1),
                                        ("batched", 3)])
def test_tangent_width_is_declared_per_mode(mode, width):
    """The width drives the pulse chunk, so getting it wrong costs memory."""
    residual, _, params = _problem()
    make_jacobian(residual, params,
                  RetrievalConfig(lm_jacobian_mode=mode, verbose=False))
    assert R.get_tangent_width() == width


def test_fd_reuses_the_supplied_base_residual():
    """LM passes the residual it already has; that must not change the answer."""
    residual, _, params = _problem()
    jac, _, res = make_jacobian(
        residual, params, RetrievalConfig(lm_jacobian_mode="fd", verbose=False))
    x = params.to_vector()
    r0 = np.asarray(res(jnp.asarray(x)))
    assert np.allclose(jac(x, r0), jac(x, None), rtol=0, atol=0)


def test_fd_steps_inward_at_an_upper_bound():
    """A forward step past the bound would difference across the projection."""
    residual, exact, _ = _problem()
    p = Parameters()
    # p0 sits exactly on its upper bound.
    for i, (v, lo, hi) in enumerate([(2.0, -10.0, 2.0), (-1.3, -10.0, 10.0),
                                     (2.1, -10.0, 10.0)]):
        p.add(f"p{i}", v, vary=True, min=lo, max=hi)
    jac, _, _ = make_jacobian(
        residual, p, RetrievalConfig(lm_jacobian_mode="fd", verbose=False))
    got = jac(p.to_vector())
    assert np.all(np.isfinite(got))
    assert np.allclose(got, exact(p.to_vector()), rtol=1e-4, atol=1e-4)


def test_fd_step_size_is_configurable():
    """A step far from the optimum must visibly degrade the derivative."""
    residual, exact, params = _problem()
    x = params.to_vector()
    want = exact(x)

    def err(h):
        jac, _, _ = make_jacobian(
            residual, params,
            RetrievalConfig(lm_jacobian_mode="fd", lm_fd_step=h, verbose=False))
        return np.abs(jac(x) - want).max()

    # Truncation ~ h*|f''|/2 from the cubic term, so a huge step is
    # unambiguously worse than the default.
    assert err(1e-1) > 100 * err(1e-6)


def test_auto_avoids_ad_when_memory_is_tight():
    residual, _, params = _problem()
    R.set_bytes_per_element(256.0)
    try:
        cfg = RetrievalConfig(lm_jacobian_mode="auto", verbose=False,
                              max_grid_elements=6_340_000)
        _, mode, _ = make_jacobian(residual, params, cfg)
        # 6.34M x 256 x (1 + 3) = 6.5 GB batched; only a large node takes it.
        assert mode in {"columnwise", "batched"}
    finally:
        R.set_bytes_per_element(None)


def test_auto_without_grid_size_takes_the_safe_path():
    residual, _, params = _problem()
    _, mode, _ = make_jacobian(
        residual, params,
        RetrievalConfig(lm_jacobian_mode="auto", max_grid_elements=None,
                        verbose=False))
    assert mode == "columnwise"


# --- finite differences into non-finite regions -----------------------------
#
# Widening a box so a search can explore also lets it probe where the kernel
# overflows.  A Jacobian column must not be abandoned because one side of the
# difference landed there.


def _cliff_problem(bad_above=2.5):
    """Analytic, but returns NaN once p0 exceeds `bad_above`."""
    rng = np.random.default_rng(0)
    C = rng.normal(size=(6, 2))

    def residual(values):
        x = jnp.array([values["p0"], values["p1"]])
        out = jnp.asarray(C) @ x
        return jnp.where(x[0] > bad_above, jnp.nan, out)

    def exact(x):
        return C.copy()

    p = Parameters()
    p.add("p0", float(bad_above), vary=True, min=-10.0, max=10.0)
    p.add("p1", 1.0, vary=True, min=-10.0, max=10.0)
    return residual, exact, p


def test_fd_falls_back_to_the_other_side_at_a_cliff():
    """Forward step lands in NaN; the backward step must be used instead."""
    residual, exact, params = _cliff_problem()
    jac, _, _ = make_jacobian(
        residual, params, RetrievalConfig(lm_jacobian_mode="fd", verbose=False))
    J = jac(params.to_vector())
    assert np.all(np.isfinite(J)), J
    assert np.allclose(J, exact(params.to_vector()), rtol=1e-4, atol=1e-4)


def test_fd_zeroes_a_column_that_is_non_finite_on_both_sides():
    """Better a zero column than a NaN that poisons the whole linear system."""
    def residual(values):
        x = jnp.array([values["p0"], values["p1"]])
        return jnp.where(jnp.abs(x[0]) > 1e-12, jnp.nan, x)

    p = Parameters()
    p.add("p0", 0.0, vary=True, min=-1.0, max=1.0)
    p.add("p1", 0.0, vary=True, min=-1.0, max=1.0)
    jac, _, _ = make_jacobian(
        residual, p, RetrievalConfig(lm_jacobian_mode="fd", verbose=False))
    J = jac(p.to_vector())
    assert np.all(np.isfinite(J))
    assert np.allclose(J[:, 0], 0.0)
