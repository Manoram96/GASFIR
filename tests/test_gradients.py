"""Tier 5: gradients.  No legacy counterpart -- this is the new capability.

The headline check is :func:`test_fd_step_sweep_shows_v_shape`.  A single
finite-difference comparison at one step size can pass with a wrong gradient;
sweeping the step must trace the characteristic V (truncation ~h, round-off
~1/h).  A flat or monotone curve means the AD gradient is wrong.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import PARAM_SETS, build_case, kernel_params

from gasfir_jax.grids import Grid
from gasfir_jax.observables import (
    ionization_probability,
    prepare,
    probability_from_pulse,
)
from gasfir_jax.pulses import create_pulse

PARAM_NAMES = ["a0", "a1", "a2", "E_g", "a3", "a4", "a5", "a6"]


def _P(fields, grid):
    return lambda p: ionization_probability(fields, grid, p)


# ---------------------------------------------------------------------------
# Mode A: gradients w.r.t. kernel parameters
# ---------------------------------------------------------------------------


def test_gradient_is_finite_for_every_parameter(small_case):
    _, grid, fields, params = small_case
    g = jax.grad(_P(fields, grid))(params)
    for name in PARAM_NAMES:
        assert np.isfinite(float(getattr(g, name))), f"d/d{name} is not finite"


@pytest.mark.parametrize("name", PARAM_NAMES)
def test_gradient_matches_central_differences(name, small_case):
    _, grid, fields, params = small_case
    fn = _P(fields, grid)
    ad = float(getattr(jax.grad(fn)(params), name))

    base = float(getattr(params, name))
    h = 1e-6 * max(abs(base), 1.0)
    fd = float(
        (
            fn(params._replace(**{name: base + h}))
            - fn(params._replace(**{name: base - h}))
        )
        / (2 * h)
    )
    if abs(fd) < 1e-18:  # parameter genuinely has no influence here
        assert abs(ad) < 1e-15
    else:
        assert abs(ad - fd) <= 1e-4 * abs(fd), f"d/d{name}: AD={ad:.6e} FD={fd:.6e}"


def test_fd_step_sweep_shows_v_shape(small_case):
    """The real gradient check: FD error must bottom out, not sit flat.

    Truncation error falls as ``h`` while round-off grows as ``1/h``, so a
    *correct* AD gradient produces a V.  A wrong one gives a curve that is flat
    (dominated by the constant AD error) or monotone -- which a single-step
    comparison would not reveal.
    """
    _, grid, fields, params = small_case
    fn = _P(fields, grid)
    ad = float(jax.grad(fn)(params).a1)
    base = float(params.a1)

    errs = []
    steps = [10.0**-k for k in range(2, 12)]
    for h in steps:
        fd = float(
            (fn(params._replace(a1=base + h)) - fn(params._replace(a1=base - h)))
            / (2 * h)
        )
        errs.append(abs(fd - ad) / abs(ad))

    errs = np.array(errs)
    i_min = int(np.argmin(errs))
    assert errs[i_min] < 1e-8, f"best FD agreement only {errs[i_min]:.2e}"
    # a genuine V has interior minimum with both arms rising
    assert 0 < i_min < len(errs) - 1, f"minimum at the edge (index {i_min})"
    assert errs[0] > 10 * errs[i_min], "large-h arm does not rise (truncation)"
    assert errs[-1] > 10 * errs[i_min], "small-h arm does not rise (round-off)"


def test_jacfwd_over_a_pulse_batch():
    """The shape the fitter actually uses: (n_pulses, n_params), forward mode."""
    from gasfir_jax.observables import ionization_probability_batch, stack_fields

    labels = ["w800_i1e14_cep0_fw1", "w800_i5e13_cepPi4_fw1"]
    pulse0, grid = build_case(labels[0])
    batch = stack_fields([prepare(build_case(lb)[0], grid) for lb in labels])
    params = kernel_params(PARAM_SETS["H_SFA"][0])

    J = jax.jacfwd(lambda p: ionization_probability_batch(batch, grid, p))(params)
    for name in PARAM_NAMES:
        col = np.asarray(getattr(J, name))
        assert col.shape == (len(labels),)
        assert np.all(np.isfinite(col))


# ---------------------------------------------------------------------------
# NaN sweeps: the places where a naive `where` breaks
# ---------------------------------------------------------------------------


def test_gradient_finite_at_zero_intensity():
    """Zero field: every term vanishes, but the derivative must still exist."""
    pulse = create_pulse(800, 0.0, 0.0, 1.0)
    t_min, t_max = pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
    fields = prepare(pulse, grid)
    params = kernel_params(PARAM_SETS["H_SFA"][0])

    p = ionization_probability(fields, grid, params)
    assert float(p) == pytest.approx(0.0, abs=1e-30)
    g = jax.grad(_P(fields, grid))(params)
    for name in PARAM_NAMES:
        assert np.isfinite(float(getattr(g, name))), f"d/d{name} at zero field"


def test_T_equals_zero_row_is_finite(small_case):
    """T=0 hits 1/(2T); the double-where must keep values and slopes finite."""
    from gasfir_jax.kernel import kernel_matrices

    _, grid, fields, params = small_case
    assert grid.T_grid[0] == 0.0, "fixture no longer exercises the T=0 row"

    f0, phase0 = kernel_matrices(fields, grid, params)
    assert np.all(np.isfinite(np.asarray(f0)[0]))
    assert np.all(np.isfinite(np.asarray(phase0)[0]))

    def only_T0(p):
        f, ph = kernel_matrices(fields, grid, p)
        return jnp.sum(jnp.real(f[0] * jnp.exp(ph[0])))

    g = jax.grad(only_T0)(params)
    assert all(np.isfinite(float(getattr(g, n))) for n in PARAM_NAMES)


# ---------------------------------------------------------------------------
# Mode B: gradients w.r.t. the pulse -- impossible in legacy GASFIR
# ---------------------------------------------------------------------------


def test_gradient_wrt_pulse_parameters():
    """d P / d(A0, w0, tau, cep, t0): the capability the port exists for."""
    pulse = create_pulse(800, 1e14, 0.0, 1.0)
    t_min, t_max = pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
    params = kernel_params(PARAM_SETS["H_SFA"][0])

    g = jax.grad(lambda pl: probability_from_pulse(pl, grid, params))(pulse)
    for name in ("A0", "B0", "w0", "tau", "cep", "t0"):
        assert np.all(np.isfinite(np.asarray(getattr(g, name)))), name
    # CEP and amplitude must actually move the answer
    assert abs(float(g.cep)) > 0.0
    assert np.max(np.abs(np.asarray(g.A0))) > 0.0


def test_gradient_wrt_cep_matches_finite_difference():
    grid_pulse = create_pulse(800, 1e14, 0.3, 1.0)
    t_min, t_max = grid_pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
    params = kernel_params(PARAM_SETS["H_SFA"][0])

    def P_of_cep(cep):
        return probability_from_pulse(create_pulse(800, 1e14, cep, 1.0), grid, params)

    ad = float(jax.grad(P_of_cep)(jnp.asarray(0.3)))
    h = 1e-6
    fd = float((P_of_cep(0.3 + h) - P_of_cep(0.3 - h)) / (2 * h))
    assert abs(ad - fd) <= 1e-5 * abs(fd), f"AD={ad:.6e} FD={fd:.6e}"


# ---------------------------------------------------------------------------
# Medium parameters are fitted parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["m_eff", "alpha_pol"])
def test_medium_parameters_are_differentiable(name, small_case):
    """``m_eff`` and ``alpha_pol`` must be reachable by ``jax.grad``.

    They were briefly not: an earlier design contracted them into the field
    arrays inside ``prepare()``, i.e. *outside* the traced region, which baked
    them in and silently made them unfittable.  Every solid-state parameter set
    varies ``m_eff``, so that mattered.  The contraction now happens inside
    ``kernel_matrices`` -- ~3% of an evaluation -- while the expensive tensor
    integrals stay cached.
    """
    _, grid, fields, params = small_case
    params = params._replace(m_eff=0.6, alpha_pol=0.4)
    fn = lambda p: ionization_probability(fields, grid, p)

    ad = float(getattr(jax.grad(fn)(params), name))
    assert np.isfinite(ad)

    base = float(getattr(params, name))
    h = 1e-6 * max(abs(base), 1.0)
    fd = float(
        (
            fn(params._replace(**{name: base + h}))
            - fn(params._replace(**{name: base - h}))
        )
        / (2 * h)
    )
    assert abs(fd) > 0.0, f"{name} has no effect on the observable"
    assert abs(ad - fd) <= 1e-4 * abs(fd), f"d/d{name}: AD={ad:.6e} FD={fd:.6e}"
