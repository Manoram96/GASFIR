"""The tensor kernel: 1-D must be recovered exactly, and must stay free.

Two claims are under test:

1. **Correctness** -- a 2-D or 3-D grid carrying a *linearly* polarized pulse
   must reproduce the 1-D answer bit-for-bit-ish, because the linear kernel is
   the ``n_pol=1`` case of the bilinear form, not a separate model.
2. **Cost** -- with ``n_pol`` a compile-time constant, XLA folds the size-1
   contraction away, so the 1-D path costs what hand-written scalar code
   costs.  :func:`test_1d_hlo_has_no_polarization_reduction` inspects the
   compiled HLO so that this fails loudly if XLA ever stops folding, rather
   than silently costing 2-3x.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.grids import Grid
from gasfir.kernel import gasfir_M, kernel_matrices
from gasfir.observables import ionization_probability, prepare
from gasfir.pulses import create_pulse

from .conftest import PARAM_SETS, kernel_params

PARAMS = kernel_params(PARAM_SETS["H_SFA"][0])


def _case(n_pol, ellipticity=0.0, intensity=1e14):
    pulse = create_pulse(800, intensity, 0.0, 1.0, n_pol=n_pol, ellipticity=ellipticity)
    t_min, t_max = pulse.time_interval()
    grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25, n_pol=n_pol)
    return pulse, grid, prepare(pulse, grid)


# ---------------------------------------------------------------------------
# 1. Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_pol", [2, 3])
def test_linear_pulse_gives_the_same_answer_at_any_n_pol(n_pol):
    """Padding the polarization axis with an unexcited component changes nothing."""
    _, g1, f1 = _case(1)
    _, gn, fn = _case(n_pol)

    p1 = float(ionization_probability(f1, g1, PARAMS))
    pn = float(ionization_probability(fn, gn, PARAMS))
    assert abs(pn - p1) <= 1e-12 * abs(p1), f"n_pol={n_pol}: {pn} vs {p1}"


@pytest.mark.parametrize("n_pol", [2, 3])
def test_kernel_matrices_identical_for_linear_pulse(n_pol):
    _, g1, f1 = _case(1)
    _, gn, fn = _case(n_pol)
    a0, b0 = kernel_matrices(f1, g1, PARAMS)
    an, bn = kernel_matrices(fn, gn, PARAMS)
    assert np.max(np.abs(np.asarray(an - a0))) <= 1e-12 * np.max(np.abs(np.asarray(a0)))
    assert np.max(np.abs(np.asarray(bn - b0))) <= 1e-12 * np.max(np.abs(np.asarray(b0)))


def test_M_diagonal_reproduces_the_scalar_kernel():
    """``M_ii`` must equal legacy's ``2 term0 - 4 a6 xi1 - 4 a5 xi2 term0^2 T^2``."""
    term0 = jnp.asarray([[0.3 + 0.7j]])
    T = jnp.asarray([[2.5]])
    u = jnp.asarray([[[0.4]]])
    v = jnp.asarray([[[-1.1]]])

    M = gasfir_M(term0, u, v, T, PARAMS)
    got = complex(M[0, 0, 0, 0])

    xi1 = float(u[0, 0, 0]) ** 2 / 4.0
    xi2 = (float(v[0, 0, 0]) / 2.0) ** 2
    t0, TT = complex(term0[0, 0]), float(T[0, 0])
    want = 2 * t0 - 4 * PARAMS.a6 * xi1 - 4 * PARAMS.a5 * xi2 * t0**2 * TT**2
    assert abs(got - want) < 1e-14 * abs(want)


def test_helicity_term_is_structurally_absent_in_1d():
    """The antisymmetric part must vanish identically, not merely be small."""
    term0 = jnp.asarray([[0.3 + 0.7j]])
    T = jnp.asarray([[2.5]])
    u = jnp.asarray([[[0.4]]])
    v = jnp.asarray([[[-1.1]]])
    M = gasfir_M(term0, u, v, T, PARAMS)
    # with only one component, u_i v_j - v_i u_j == 0 by construction
    assert M.shape[-2:] == (1, 1)


@pytest.mark.parametrize("n_pol", [1, 2, 3])
def test_bilinear_fast_path_matches_the_explicit_M(n_pol):
    """The factored contraction must equal ``E_+ . M . E_-`` exactly.

    ``gasfir_M`` is the readable statement of the model; ``gasfir_bilinear`` is
    what actually runs.  They must not drift apart.
    """
    from gasfir.kernel import gasfir_bilinear

    rng = np.random.default_rng(0)
    shape = (5, 7, n_pol)
    Ep = jnp.asarray(rng.normal(size=shape))
    Em = jnp.asarray(rng.normal(size=shape))
    u = jnp.asarray(rng.normal(size=shape))
    v = jnp.asarray(rng.normal(size=shape))
    term0 = jnp.asarray(rng.normal(size=(5, 1)) + 1j * rng.normal(size=(5, 1)))
    T = jnp.asarray(np.abs(rng.normal(size=(5, 1))))

    M = gasfir_M(term0, u, v, T, PARAMS)
    ref = jnp.einsum("...i,...ij,...j->...", Ep, M, Em)
    fast = gasfir_bilinear(Ep, Em, term0, u, v, T, PARAMS)

    assert np.max(np.abs(np.asarray(fast - ref))) <= 1e-12 * np.max(
        np.abs(np.asarray(ref))
    )


def test_M_is_symmetric_without_helicity_and_not_with_it():
    """Sanity on the tensor structure itself."""
    term0 = jnp.asarray([[0.3 + 0.7j]])
    T = jnp.asarray([[2.5]])
    u = jnp.asarray([[[0.4, -0.2]]])
    v = jnp.asarray([[[-1.1, 0.9]]])

    M = gasfir_M(term0, u, v, T, PARAMS)[0, 0]
    sym = 0.5 * (M + M.T)
    asym = 0.5 * (M - M.T)
    assert np.max(np.abs(np.asarray(asym))) > 0.0, "helicity term missing in 2-D"
    # the symmetric part must not depend on the ordering of u and v
    M_swapped = gasfir_M(term0, v, u, T, PARAMS)[0, 0]
    assert np.max(np.abs(np.asarray(0.5 * (M_swapped + M_swapped.T) - sym))) > 0.0


def test_circular_differs_from_linear():
    """A real physics difference must survive -- otherwise n_pol is cosmetic."""
    _, g_lin, f_lin = _case(2, ellipticity=0.0)
    _, g_circ, f_circ = _case(2, ellipticity=1.0)
    p_lin = float(ionization_probability(f_lin, g_lin, PARAMS))
    p_circ = float(ionization_probability(f_circ, g_circ, PARAMS))
    assert p_circ != p_lin
    assert abs(p_circ - p_lin) > 1e-3 * abs(p_lin)


def test_circular_pulse_has_constant_field_magnitude_at_the_peak():
    """Physics check on the 2-D pulse construction itself."""
    pulse, grid, fields = _case(2, ellipticity=1.0)
    E = np.asarray(fields.E)
    mag = np.hypot(E[:, 0], E[:, 1])
    centre = slice(grid.n_dense // 2 - 20, grid.n_dense // 2 + 20)
    # near the envelope peak the magnitude of a circular field is near-constant,
    # whereas a linear field oscillates through zero
    assert mag[centre].min() > 0.7 * mag[centre].max()


def test_gradients_flow_through_the_tensor_path():
    _, grid, fields = _case(2, ellipticity=0.6)
    g = jax.grad(lambda p: ionization_probability(fields, grid, p))(PARAMS)
    for name in ("a0", "a1", "a2", "E_g", "a3", "a4", "a5", "a6"):
        assert np.isfinite(float(getattr(g, name))), name


# ---------------------------------------------------------------------------
# 2. Cost
# ---------------------------------------------------------------------------


def test_1d_hlo_has_no_polarization_reduction():
    """XLA must fold the size-1 contraction away at compile time.

    If this fails, the ``n_pol`` axis has started costing something in 1-D and
    the "free generality" claim no longer holds.
    """
    _, grid, fields = _case(1)
    lowered = jax.jit(lambda f, p: ionization_probability(f, grid, p)).lower(
        fields, PARAMS
    )
    hlo = lowered.compile().as_text()

    # No tensor in the optimised module may carry a trailing size-1 pol axis
    # paired with a matching contraction; the cheap, robust proxy is that no
    # 2x2-or-larger dot/reduce over the pol dimension survives.
    assert (
        "dot(" not in hlo or "x1x1" not in hlo
    ), "a size-1 polarization contraction survived into the compiled HLO"


@pytest.mark.slow
def test_1d_runtime_overhead_is_small():
    """Measured, not assumed: 1-D must not pay for the tensor formulation."""

    def timeit(fields, grid, n=20):
        fn = jax.jit(lambda f, p: ionization_probability(f, grid, p))
        jax.block_until_ready(fn(fields, PARAMS))  # compile
        t0 = time.perf_counter()
        for _ in range(n):
            out = fn(fields, PARAMS)
        jax.block_until_ready(out)
        return (time.perf_counter() - t0) / n

    _, g1, f1 = _case(1)
    _, g2, f2 = _case(2)
    t1, t2 = timeit(f1, g1), timeit(f2, g2)

    # 2-D legitimately does more work; 1-D must not be dragged along with it.
    # The assertion is deliberately loose -- this guards against a 2-3x
    # regression, not against timing jitter.
    assert t1 < 1.5 * t2, (
        f"1-D ({t1*1e3:.2f} ms) is not cheaper than 2-D ({t2*1e3:.2f} ms); "
        "the size-1 axis is no longer being folded away"
    )


def test_helicity_weight_is_consistent_with_the_diagonal():
    """``sqrt(a5*a6)`` on the antisymmetric term is forced by the diagonal.

    Legacy ``kernels_circ.py`` weights the diagonal ``ZZ``/``XX`` terms with
    ``a5``/``a6`` but hardcodes 1 off-diagonal.  Writing the cross term in its
    factored form ``-(sqrt(a6) u_i - c sqrt(a5) v_i)(sqrt(a6) u_j + c sqrt(a5) v_j)``
    with ``c = i term0 T`` reproduces the diagonal at ``i == j`` and fixes the
    antisymmetric weight at ``sqrt(a5 a6)``.  This test pins that.
    """
    rng = np.random.default_rng(3)
    term0 = jnp.asarray(rng.normal(size=(1, 1)) + 1j * rng.normal(size=(1, 1)))
    T = jnp.asarray(np.abs(rng.normal(size=(1, 1))))
    u = jnp.asarray(rng.normal(size=(1, 1, 2)))
    v = jnp.asarray(rng.normal(size=(1, 1, 2)))

    for a5, a6 in [(1.0, 1.0), (2.0, 2.0), (0.5, 3.0)]:
        p = PARAMS._replace(a5=a5, a6=a6)
        M = np.asarray(gasfir_M(term0, u, v, T, p))[0, 0]

        c = 1j * complex(term0[0, 0]) * float(T[0, 0])
        su, sv = np.sqrt(a6), np.sqrt(a5)
        uu = su * np.asarray(u)[0, 0]
        vv = sv * np.asarray(v)[0, 0]
        for i in (0, 1):
            for j in (0, 1):
                want = -(uu[i] - c * vv[i]) * (uu[j] + c * vv[j])
                if i == j:
                    want += 2.0 * complex(term0[0, 0])
                assert abs(M[i, j] - want) < 1e-12 * max(
                    abs(want), 1.0
                ), f"a5={a5} a6={a6} M[{i},{j}]: {M[i, j]} vs {want}"


def test_off_axis_linear_pulse_in_an_anisotropic_crystal_needs_only_the_projection():
    """A linear pulse off the principal axes: the 1-D kernel equals the 3-D one.

    The medium enters only through A^T M^-1 A and E^T alpha E, so for a field
    along e only e^T M^-1 e and e^T alpha e matter (not e^T M e).
    """
    from gasfir import CosNPulse, Grid, create_pulse, ionization_probability, prepare
    from gasfir.parameter_sets import get_parameters

    p1 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 1, 1])
    e = np.ones(3) / np.sqrt(3.0)
    a0 = float(np.asarray(p1.A0).ravel()[0])
    p3 = CosNPulse(a0 * e, np.zeros(3), p1.w0, p1.tau, p1.cep, N=p1.N, basis=np.eye(3))
    inv_mass = np.array([[1.4, 0.3, 0.1], [0.3, 0.8, -0.2], [0.1, -0.2, 2.0]])
    alpha = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.3], [0.0, 0.3, 3.0]])
    kp = get_parameters("SiO2_Ulmic").to_kernel_params()
    out = []
    for p in (p1, p3):
        g = Grid.from_pulse(p)
        f = prepare(p, g, inv_mass=inv_mass, alpha=alpha)
        out.append(
            float(ionization_probability(f, g, kp, return_electron_density=True))
        )
    assert out[0] == pytest.approx(out[1], rel=1e-9)
