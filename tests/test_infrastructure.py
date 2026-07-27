"""Tier 0: the things that fail silently and look like physics.

A float32 downgrade does not raise -- it produces a plausible-but-wrong number.
These tests make it loud.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.grids import Grid
from gasfir_jax.observables import ionization_probability, ionization_rate


def test_x64_is_enabled():
    """Importing the package must switch JAX to float64."""
    assert jnp.zeros(1).dtype == jnp.float64
    assert jnp.zeros(1, dtype=jnp.complex128).dtype == jnp.complex128


def test_field_arrays_are_float64(small_case):
    _, _, fields, _ = small_case
    for name in ("A", "E", "intA", "intA2_eff", "intE2_eff"):
        arr = getattr(fields, name)
        assert arr.dtype == jnp.float64, f"{name} is {arr.dtype}, not float64"


def test_kernel_is_complex128(small_case):
    from gasfir_jax.kernel import kernel_matrices

    _, grid, fields, params = small_case
    f0, phase0 = kernel_matrices(fields, grid, params)
    assert f0.dtype == jnp.complex128
    assert phase0.dtype == jnp.complex128


def test_observables_are_jittable(small_case):
    _, grid, fields, params = small_case
    p = ionization_probability(fields, grid, params)
    r = ionization_rate(fields, grid, params)
    assert np.isfinite(float(p))
    assert np.all(np.isfinite(np.asarray(r)))


def test_grid_is_hashable_and_static():
    """Grid must be usable as a jit static argument."""
    g = Grid(t_min=-100.0, t_max=100.0, dt=2.0, dT=0.25)
    assert hash(g) == hash(Grid(-100.0, 100.0, 2.0, 0.25, 1))
    assert g == Grid(-100.0, 100.0, 2.0, 0.25, 1)


def test_grid_rejects_incommensurate_steps():
    with pytest.raises(ValueError, match="integer multiple"):
        Grid(t_min=-10.0, t_max=10.0, dt=2.0, dT=0.3)


def test_grid_index_convention():
    """tj must land exactly on the ionization moments in the dense grid."""
    g = Grid(t_min=-100.0, t_max=100.0, dt=2.0, dT=0.25)
    np.testing.assert_allclose(g.t_dense[g.tj_index], g.t_grid, atol=1e-12)


def test_grid_indices_are_in_bounds():
    g = Grid(t_min=-100.0, t_max=100.0, dt=2.0, dT=0.25)
    tp, tm, valid = g.indices()
    assert tp.min() >= 0 and tp.max() < g.n_dense
    assert tm.min() >= 0 and tm.max() < g.n_dense
    # a real workload must actually exercise the mask, otherwise the masking
    # logic is untested by every other test in the suite
    assert not valid.all()
    assert valid.any()


def test_pulse_is_a_pytree(small_case):
    pulse, _, _, _ = small_case
    leaves = jax.tree.leaves(pulse)
    assert leaves, "pulse has no differentiable leaves"
    assert all(jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) for x in leaves)
    # round-trips through flatten/unflatten
    rebuilt = jax.tree.unflatten(jax.tree.structure(pulse), leaves)
    assert rebuilt.N == pulse.N
