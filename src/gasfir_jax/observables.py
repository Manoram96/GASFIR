"""Observables: ionization rate and probability, and the batch driver.

Two entry points, matching the two caching modes of PORTING_PLAN.md section 7.2:

* **Mode A** -- pulse fixed, kernel parameters fitted (the usual retrieval
  problem).  Call :func:`precompute_fields` once *outside* the differentiated
  region and pass the result to :func:`ionization_probability`.  The dense-grid
  fields are then a genuine value-cache: zero repeat cost across the whole run.
* **Mode B** -- pulse parameters fitted too (pulse characterisation, TIPTOE
  inversion).  Use :func:`probability_from_pulse`, which precomputes inside the
  traced region so gradients reach the pulse parameters.

Only the cheap Layer-2 contraction and the Layer-3 kernel rerun when kernel
parameters change.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from .grids import Grid
from .kernel import KernelParams, kernel_matrices
from .pulses import (
    DEFAULT_REFINE,
    contract_medium,
    isotropic_tensors,
    precompute_fields,
)
from .quadrature import integrate_oscillating, simpson


@functools.partial(jax.jit, static_argnames=("grid",))
def ionization_rate(fields, grid: Grid, params: KernelParams):
    """Diabatic ionization rate on ``grid.t_grid``.

    Args:
        fields: :class:`~gasfir_jax.pulses.ContractedFields`.
        grid: Static grid (hashable, so it can be a ``static_argname``).
        params: Kernel parameters.

    Returns:
        Real array of shape ``(n_t,)``.
    """
    f0, phase0 = kernel_matrices(fields, grid, params)
    T = jnp.asarray(grid.T_grid)
    # factor 2: the kernel is symmetric in T, and we integrate only T >= 0
    return 2.0 * jnp.real(integrate_oscillating(T, f0, phase0))


@functools.partial(
    jax.jit, static_argnames=("grid", "return_electron_density")
)
def ionization_probability(
    fields,
    grid: Grid,
    params: KernelParams,
    return_electron_density: bool = False,
):
    """Total ionization probability for one pulse.

    Args:
        fields: :class:`~gasfir_jax.pulses.ContractedFields`.
        grid: Static grid.
        params: Kernel parameters.
        return_electron_density: Return the bare time-integral of the rate
            instead of ``1 - exp(-integral)``.

    Returns:
        Scalar.
    """
    rate = ionization_rate(fields, grid, params)
    integral = simpson(rate, jnp.asarray(grid.t_grid), axis=-1)
    if return_electron_density:
        return integral
    return 1.0 - jnp.exp(-integral)


def prepare(
    pulse,
    grid: Grid,
    inv_mass=None,
    alpha=None,
    refine: int = DEFAULT_REFINE,
):
    """Run the once-only field precompute for a single pulse.

    Returns the **uncontracted** :class:`~gasfir_jax.pulses.PulseFields`, whose
    integrals are stored as tensors.  ``m_eff`` and ``alpha_pol`` are fitted
    parameters and live in :class:`~gasfir_jax.kernel.KernelParams`; the kernel
    contracts them in on every evaluation so ``jax.grad`` reaches them.

    Args:
        pulse: Any pulse spec.
        grid: Static grid.
        inv_mass: Optional explicit ``(n_pol, n_pol)`` inverse-mass tensor.
            Supplying this (with ``alpha``) pre-contracts for a **fixed**
            medium, which is ~3% faster per evaluation but makes ``m_eff`` and
            ``alpha_pol`` non-fittable.  Use it only for anisotropic media,
            which the scalar ``KernelParams`` fields cannot express, or when
            the medium is genuinely fixed.
        alpha: Optional explicit ``(n_pol, n_pol)`` polarisability tensor.
        refine: Quadrature refinement, see
            :func:`~gasfir_jax.pulses.precompute_fields`.

    Returns:
        :class:`~gasfir_jax.pulses.PulseFields`, or
        :class:`~gasfir_jax.pulses.ContractedFields` if tensors were supplied.
    """
    fields = precompute_fields(pulse, grid, refine=refine)
    if inv_mass is None and alpha is None:
        return fields
    n = grid.n_pol
    iso_m, iso_a = isotropic_tensors(n, 1.0, 0.0)
    return contract_medium(
        fields,
        iso_m if inv_mass is None else inv_mass,
        iso_a if alpha is None else alpha,
    )


def probability_from_pulse(
    pulse,
    grid: Grid,
    params: KernelParams,
    return_electron_density: bool = False,
):
    """Mode B: probability straight from pulse parameters.

    Everything -- including the field precompute -- happens inside the traced
    region, so ``jax.grad`` reaches the pulse parameters (intensity, CEP, FWHM,
    delay).  Costs roughly 2-3x Mode A per evaluation; use
    :func:`ionization_probability` when the pulse is fixed.
    """
    fields = prepare(pulse, grid)
    return ionization_probability(fields, grid, params, return_electron_density)


def ionization_probability_batch(
    fields_batch,
    grid: Grid,
    params: KernelParams,
    return_electron_density: bool = False,
    chunk_size: int | None = None,
):
    """Probabilities for a stacked batch of pulses sharing one grid.

    Args:
        fields_batch: A :class:`~gasfir_jax.pulses.ContractedFields` whose
            leaves carry a leading batch axis (build with
            :func:`stack_fields`).
        grid: Static grid, common to the batch.
        params: Kernel parameters, shared across the batch.
        return_electron_density: See :func:`ionization_probability`.
        chunk_size: Evaluate this many pulses at a time instead of all at once.
            The kernel is ``(n_T, n_t)`` *per pulse*, so a plain ``vmap`` over a
            large batch of long pulses can want tens of GB; chunking trades a
            little parallelism for a bounded footprint.  ``None`` means one
            ``vmap`` over everything.

    Returns:
        Shape ``(n_pulses,)``.
    """
    if chunk_size == "auto":
        # Sized from the machine, not a constant: peak memory goes as
        # chunk * n_T * n_t, so the right chunk depends on the memory this
        # process actually has.  See :mod:`gasfir_jax.resources`.
        from .resources import plan_kernel

        n = int(jax.tree.leaves(fields_batch)[0].shape[0])
        chunk_size = plan_kernel(grid.n_T * grid.n_t, n).pulse_chunk
    fn = functools.partial(
        ionization_probability,
        grid=grid,
        params=params,
        return_electron_density=return_electron_density,
    )
    if chunk_size is None:
        return jax.vmap(fn)(fields_batch)
    return jax.lax.map(fn, fields_batch, batch_size=int(chunk_size))


def stack_fields(fields_list):
    """Stack per-pulse :class:`ContractedFields` along a new leading axis."""
    return jax.tree.map(lambda *xs: jnp.stack(xs), *fields_list)


def residuals(
    fields_batch,
    grid: Grid,
    params: KernelParams,
    target,
    sigma=5e-2,
    chunk_size: int | None = None,
):
    """Normalised residual vector ``(model - target) / sigma``.

    This is the function to hand to a least-squares solver.  Because
    ``n_params`` is small and ``n_pulses`` is large, differentiate it with
    ``jax.jacfwd`` -- forward mode costs ``n_params`` passes and, unlike
    reverse mode, builds no tape over the ``(n_T, n_t)`` kernel.
    """
    model = ionization_probability_batch(
        fields_batch, grid, params, chunk_size=chunk_size
    )
    return (model - target) / sigma


def chi2(
    fields_batch,
    grid: Grid,
    params: KernelParams,
    target,
    sigma=5e-2,
    chunk_size: int | None = None,
):
    """Scalar sum of squared normalised residuals."""
    r = residuals(fields_batch, grid, params, target, sigma, chunk_size)
    return jnp.sum(r * r)
