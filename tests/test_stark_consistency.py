"""The Stark term must mean the same thing in both modules.

Legacy had three sites computing it three ways (see DIVERGENCES.md section 5),
and the disagreement was invisible because ``alphaPol = 0`` in every stored
parameter set.  These tests make it visible: they run at ``alpha_pol != 0`` and
compare the full grid kernel against the closed-form quasi-static moments on a
field whose integrals are known exactly.

This is now the only Stark coverage, and it is the stronger kind: a comparison
against a closed form cannot be wrong in the way a frozen reference can.  The
golden comparisons it replaced were generated from legacy's ``kernels.py``, whose
convention this port deliberately rejects, so they could never have passed.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.grids import Grid
from gasfir_jax.kernel import KernelParams, kernel_matrices
from gasfir_jax.pulses import PulseFields
from gasfir_jax.quasistatic import phase_from_moments, static_moments

PARAMS = KernelParams(a0=1.0, a1=3.5, a2=2.0, E_g=0.5, a3=0.0, a4=0.0)


def constant_field_fields(E, grid):
    """``PulseFields`` for a constant field, built from exact integrals.

    With ``A(t) = -E t`` every moment is elementary, so this isolates the
    kernel's *conventions* from any quadrature error.  Left uncontracted, so
    the kernel applies ``m_eff``/``alpha_pol`` from the params -- which is the
    path that has to be right.
    """
    t = np.asarray(grid.t_dense)
    return PulseFields(
        A=jnp.asarray((-E * t)[:, None]),
        E=jnp.full((t.size, 1), E, dtype=jnp.float64),
        intA=jnp.asarray((-E * t**2 / 2.0)[:, None]),
        intAA=jnp.asarray((E**2 * t**3 / 3.0)[:, None, None]),
        intEE=jnp.asarray((E**2 * t)[:, None, None]),
    )


@pytest.mark.parametrize("alpha_pol", [0.0, 0.7, -1.3])
@pytest.mark.parametrize("m_eff", [1.0, 0.235])
def test_kernel_phase_matches_quasistatic_moments(alpha_pol, m_eff):
    """Grid kernel vs closed-form moments, on the same constant field.

    Both must produce the same complex phase at every ``T``.  A mismatch means
    the two modules disagree about what ``alphaPol`` or ``m_eff`` multiplies --
    exactly the class of bug that hid in legacy for lack of a test at
    ``alphaPol != 0``.
    """
    E = 0.06
    grid = Grid(t_min=-60.0, t_max=60.0, dt=2.0, dT=0.25, n_pol=1)
    fields = constant_field_fields(E, grid)
    params = PARAMS._replace(m_eff=m_eff, alpha_pol=alpha_pol)

    _, phase = kernel_matrices(fields, grid, params)
    phase = np.asarray(phase)

    # column at t = 0, where static_moments is defined (A(0) = 0)
    j0 = int(np.argmin(np.abs(np.asarray(grid.t_grid))))
    assert grid.t_grid[j0] == 0.0

    for i in range(1, grid.n_T, 17):
        T = float(grid.T_grid[i])
        want = complex(
            phase_from_moments(static_moments(E, T, m_eff, alpha_pol), T, params)
        )
        got = complex(phase[i, j0])
        assert abs(got - want) <= 1e-12 * max(abs(want), 1.0), (
            f"T={T}: kernel {got} vs quasistatic {want}"
        )


def test_stark_term_scales_linearly_with_T():
    """The Stark phase must grow like ``T``, not like ``T^0``.

    This is the scaling argument that settled the three-way legacy
    disagreement: the term enters as ``alphaPol * dintE2 / 2`` with no explicit
    ``T``, so ``dintE2`` has to be the *unnormalised* difference.  For a
    constant field ``Delta int E^2 = 2 E^2 T``, hence the Stark phase is
    proportional to ``T``.
    """
    E = 0.06
    grid = Grid(t_min=-60.0, t_max=60.0, dt=2.0, dT=0.25, n_pol=1)
    j0 = int(np.argmin(np.abs(np.asarray(grid.t_grid))))

    fields = constant_field_fields(E, grid)
    _, p_off = kernel_matrices(fields, grid, PARAMS._replace(alpha_pol=0.0))
    _, p_on = kernel_matrices(fields, grid, PARAMS._replace(alpha_pol=0.7))
    stark = np.asarray(p_on - p_off)[:, j0]

    T = np.asarray(grid.T_grid)
    expected = 1j * 0.7 * E**2 * T  # alpha * Delta(int E^2) / 2 = alpha E^2 T
    assert np.max(np.abs(stark - expected)) < 1e-12 * np.max(np.abs(expected))


def test_alpha_pol_actually_changes_the_answer():
    """Guard against the term being silently dropped."""
    E = 0.06
    grid = Grid(t_min=-60.0, t_max=60.0, dt=2.0, dT=0.25, n_pol=1)
    fields = constant_field_fields(E, grid)
    _, p_off = kernel_matrices(fields, grid, PARAMS._replace(alpha_pol=0.0))
    _, p_on = kernel_matrices(fields, grid, PARAMS._replace(alpha_pol=0.7))
    assert np.max(np.abs(np.asarray(p_on - p_off))) > 1e-6
