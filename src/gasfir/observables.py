"""Observables: ionization rate and probability, and the batch driver.

Two entry points, matching the two caching modes:

* **Mode A** -- pulse fixed, kernel parameters fitted (the usual retrieval
  problem).  Call :func:`prepare` (which wraps
  :func:`gasfir.pulses.precompute_fields`) once *outside* the differentiated
  region and pass the result to :func:`ionization_probability`.  The
  dense-grid fields are then computed once and reused on every evaluation.
* **Mode B** -- pulse parameters fitted too (pulse characterisation, TIPTOE
  inversion).  Use :func:`probability_from_pulse`, which precomputes inside the
  traced region so gradients reach the pulse parameters.

Only the cheap Layer-2 contraction and the Layer-3 kernel rerun when kernel
parameters change.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .grids import Grid, grid_for_pulses
from .kernel import KernelParams, kernel_matrices
from .pulses import (
    DEFAULT_REFINE,
    ContractedFields,
    PulseFields,
    contract_medium,
    isotropic_tensors,
    precompute_fields,
    project_tensor,
    pulse_basis,
)
from .quadrature import integrate_oscillating, simpson


@functools.partial(jax.jit, static_argnames=("grid",))
def _ionization_rate_jit(fields, grid: Grid, params: KernelParams):
    f0, phase0 = kernel_matrices(fields, grid, params)
    T = jnp.asarray(grid.T_grid)
    # factor 2: the kernel is symmetric in T, and we integrate only T >= 0
    return 2.0 * jnp.real(integrate_oscillating(T, f0, phase0))


@functools.partial(jax.jit, static_argnames=("grid", "return_electron_density"))
def _ionization_probability_jit(
    fields,
    grid: Grid,
    params: KernelParams,
    return_electron_density: bool = False,
):
    rate = _ionization_rate_jit(fields, grid, params)
    integral = simpson(rate, jnp.asarray(grid.t_grid), axis=-1)
    if return_electron_density:
        return integral
    return 1.0 - jnp.exp(-integral)


def ionization_rate(
    fields,
    grid=None,
    params=None,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
    return_time: bool = False,
):
    """Sub-cycle diabatic ionization rate :math:`\\Gamma(t)`.

    Can be called directly with a pulse and medium parameters::

        rate = ionization_rate(pulse, "H_diabatic")
        t, rate = ionization_rate(pulse, "H_diabatic", return_time=True)

    or with precomputed :class:`~gasfir.pulses.PulseFields` /
    :class:`~gasfir.pulses.ContractedFields` and a :class:`~gasfir.grids.Grid`::

        rate = ionization_rate(fields, grid, params)

    Args:
        fields: Either precomputed fields from :func:`prepare` or a pulse object
            (e.g. from :func:`~gasfir.pulses.create_pulse`).
        grid: :class:`~gasfir.grids.Grid` when ``fields`` is precomputed fields,
            or medium parameters when ``fields`` is a pulse object.
        params: Kernel parameters (when ``grid`` is a :class:`~gasfir.grids.Grid`).
        dt: Ionization-moment spacing in a.u. when building an automatic grid.
        dT: Excursion-time spacing in a.u. when building an automatic grid.
        return_time: If ``True``, return ``(t_grid, rate)`` instead of ``rate`` alone.

    Returns:
        Real array of shape ``(n_t,)``, or ``(t_grid, rate)`` when ``return_time=True``.
    """
    if isinstance(fields, (PulseFields, ContractedFields)):
        if not isinstance(grid, Grid):
            raise TypeError(
                "When passing precomputed fields to ionization_rate, the second "
                "argument must be a Grid: ionization_rate(fields, grid, params)."
            )
        rate = _ionization_rate_jit(fields, grid, _resolve_params(params))
        if return_time:
            return jnp.asarray(grid.t_grid), rate
        return rate
    return rate_from_pulse(
        fields,
        grid,
        params,
        dt=dt,
        dT=dT,
        return_time=return_time,
    )


def ionization_probability(
    fields,
    grid=None,
    params=None,
    return_electron_density: bool | None = None,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
):
    """Total ionization probability for one pulse.

    Can be called directly with a pulse and medium parameters::

        P = ionization_probability(pulse, "H_diabatic")

    or with precomputed :class:`~gasfir.pulses.PulseFields` /
    :class:`~gasfir.pulses.ContractedFields` and a :class:`~gasfir.grids.Grid`::

        P = ionization_probability(fields, grid, params)

    Args:
        fields: Either precomputed fields from :func:`prepare` or a pulse object
            (e.g. from :func:`~gasfir.pulses.create_pulse`).
        grid: :class:`~gasfir.grids.Grid` when ``fields`` is precomputed fields,
            or medium parameters when ``fields`` is a pulse object.
        params: Kernel parameters (when ``grid`` is a :class:`~gasfir.grids.Grid`).
        return_electron_density: Return the electron density
            :math:`n_e = \\int \\Gamma\\,\\mathrm{d}t` instead of the
            probability :math:`1 - \\exp(-n_e)`.  ``None`` (default) chooses
            :math:`n_e` for a published solid, given by name or as a
            :class:`~gasfir.parameter_sets.ParameterSet`, since those sets are
            fitted to :math:`n_e`.  A bare ``KernelParams`` carries no cell, so
            pass ``True`` for a solid given that way.
        dt: Ionization-moment spacing in a.u. when building an automatic grid.
        dT: Excursion-time spacing in a.u. when building an automatic grid.

    Returns:
        Scalar ionization probability (or electron density).
    """
    if isinstance(fields, (PulseFields, ContractedFields)):
        if not isinstance(grid, Grid):
            raise TypeError(
                "When passing precomputed fields to ionization_probability, the "
                "second argument must be a Grid: ionization_probability(fields, grid, params)."
            )
        return _ionization_probability_jit(
            fields,
            grid,
            _resolve_params(params),
            _electron_density_default(return_electron_density, params),
        )
    return probability_from_pulse(
        fields,
        grid,
        params,
        return_electron_density=return_electron_density,
        dt=dt,
        dT=dT,
    )


def prepare(
    pulse,
    grid: Grid | None = None,
    inv_mass=None,
    alpha=None,
    refine: int = DEFAULT_REFINE,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
):
    """Run the once-only field precompute for a single pulse.

    Returns the **uncontracted** :class:`~gasfir.pulses.PulseFields`, whose
    integrals are stored as tensors.  ``m_eff`` and ``alpha_pol`` are fitted
    parameters and live in :class:`~gasfir.kernel.KernelParams`; the kernel
    contracts them in on every evaluation so ``jax.grad`` reaches them.

    Args:
        pulse: Any pulse spec.
        grid: Optional static :class:`~gasfir.grids.Grid`.  If ``None``, an
            optimal grid is built automatically from the pulse.
        inv_mass: Optional explicit ``(n_pol, n_pol)`` or ``(3, 3)`` inverse-mass
            tensor.  If a ``(3, 3)`` crystal tensor is supplied, it is automatically
            projected into the pulse's polarization basis via :math:`B^T M^{-1} B`.
            Supplying a tensor contracts the fields for a fixed medium, so
            ``m_eff`` and ``alpha_pol`` in the parameters are then ignored.
            Use it for anisotropic media, which the scalar ``KernelParams``
            fields cannot express.  If only ``inv_mass`` is given, ``alpha``
            is set to zero.
        alpha: Optional explicit ``(n_pol, n_pol)`` or ``(3, 3)`` polarisability
            tensor, projected in the same way.  If only ``alpha`` is given,
            ``inv_mass`` is set to the identity (``m_eff = 1``).
        refine: Quadrature refinement, see
            :func:`~gasfir.pulses.precompute_fields`.
        dt: Ionization-moment spacing in a.u. when ``grid=None`` (default ``2.0``).
        dT: Excursion-time spacing in a.u. or ``"auto"`` when ``grid=None``.

    Returns:
        :class:`~gasfir.pulses.PulseFields`, or
        :class:`~gasfir.pulses.ContractedFields` if tensors were supplied.
    """
    if grid is None:
        grid = Grid.from_pulse(pulse, dt=dt, dT=dT)

    basis = pulse_basis(pulse)
    if inv_mass is not None:
        inv_mass = project_tensor(inv_mass, basis)
    if alpha is not None:
        alpha = project_tensor(alpha, basis)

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


def _is_solid(params) -> bool:
    """Whether ``params`` names a published solid (a set that carries a cell).

    A bare ``KernelParams`` or ``dict`` carries no cell, so it counts as an
    atom here; pass ``return_electron_density=True`` explicitly for a solid.
    """
    if isinstance(params, str):
        from .parameter_sets import get_parameters

        return get_parameters(params).cell is not None
    return getattr(params, "cell", None) is not None


def _electron_density_default(flag, params) -> bool:
    """Resolve ``return_electron_density=None`` from the parameters."""
    return _is_solid(params) if flag is None else bool(flag)


def _resolve_params(params) -> KernelParams:
    """Coerce ``KernelParams``, ``ParameterSet``, ``dict``, or medium name ``str`` to ``KernelParams``."""
    if isinstance(params, KernelParams):
        return params
    if hasattr(params, "to_kernel_params"):
        return params.to_kernel_params()
    if isinstance(params, str):
        from .parameter_sets import get_parameters

        return get_parameters(params).to_kernel_params()
    if isinstance(params, dict):
        kw: dict[str, Any] = {}
        for k, v in params.items():
            if k in KernelParams._fields:
                arr = jnp.asarray(v, dtype=jnp.float64)
                kw[k] = (
                    float(v) if arr.ndim == 0 and not isinstance(v, jax.Array) else arr
                )
        if "inv_mass" in params and "m_eff" not in params:
            kw["m_eff"] = jnp.linalg.inv(
                jnp.asarray(params["inv_mass"], dtype=jnp.float64)
            )
        return KernelParams(**kw)
    raise TypeError(
        "Expected KernelParams, ParameterSet, dict, or medium name str; "
        f"got {type(params)!r}"
    )


def probability_from_pulse(
    pulse,
    grid_or_params=None,
    params=None,
    return_electron_density: bool | None = None,
    *,
    grid: Grid | None = None,
    dt: float = 2.0,
    dT: float | str = "auto",
):
    """Probability straight from a pulse and medium parameters.

    Can be called either with an automatic grid::

        P = probability_from_pulse(pulse, params)

    or with an explicit :class:`~gasfir.grids.Grid`::

        P = probability_from_pulse(pulse, grid, params)

    ``params`` may be a :class:`~gasfir.kernel.KernelParams`, a
    :class:`~gasfir.parameter_sets.ParameterSet`, a parameter ``dict``, or a
    published medium name string such as ``"H_diabatic"``.

    The field precompute runs inside the traced region, so ``jax.grad``
    reaches the pulse parameters.  Intensity and CEP work with the automatic
    grid.  FWHM and delay change the grid itself, so differentiating with
    respect to them needs an explicit ``grid`` that covers every value of
    interest.  Each call recomputes the field integrals; when the pulse is
    fixed and many parameter sets are evaluated, call :func:`prepare` once and
    then :func:`ionization_probability`.
    """
    if isinstance(grid_or_params, Grid):
        resolved_grid = grid_or_params
        raw_params = params
    else:
        raw_params = params if grid_or_params is None else grid_or_params
        if grid is not None:
            resolved_grid = grid
        else:
            resolved_grid = Grid.from_pulse(pulse, dt=float(dt), dT=dT)
    resolved_params = _resolve_params(raw_params)
    fields = prepare(pulse, resolved_grid)
    return _ionization_probability_jit(
        fields,
        resolved_grid,
        resolved_params,
        _electron_density_default(return_electron_density, raw_params),
    )


def rate_from_pulse(
    pulse,
    grid_or_params=None,
    params=None,
    *,
    grid: Grid | None = None,
    dt: float = 2.0,
    dT: float | str = "auto",
    return_time: bool = False,
):
    """Sub-cycle ionization rate :math:`\\Gamma(t)` straight from a pulse and medium parameters.

    Can be called with an automatic grid::

        rate = rate_from_pulse(pulse, "H_diabatic")
        t, rate = rate_from_pulse(pulse, "H_diabatic", return_time=True)

    or with an explicit :class:`~gasfir.grids.Grid`::

        rate = rate_from_pulse(pulse, grid, params)

    Args:
        pulse: Any pulse object.
        grid_or_params: Medium parameters (or a :class:`~gasfir.grids.Grid` when
            ``params`` is also supplied).
        params: Medium parameters when ``grid_or_params`` is a :class:`~gasfir.grids.Grid`.
        grid: Optional explicit :class:`~gasfir.grids.Grid`.
        dt: Ionization-moment step in a.u. when building the grid automatically.
        dT: Excursion-time step in a.u. or ``"auto"`` when building the grid automatically.
        return_time: If ``True``, return ``(t_grid, rate)`` instead of ``rate`` alone.

    Returns:
        1-D JAX array ``rate`` of shape ``(n_t,)``, or ``(t_grid, rate)`` if
        ``return_time=True``.
    """
    if isinstance(grid_or_params, Grid):
        resolved_grid = grid_or_params
        resolved_params = _resolve_params(params)
    else:
        resolved_params = _resolve_params(
            params if grid_or_params is None else grid_or_params
        )
        if grid is not None:
            resolved_grid = grid
        else:
            resolved_grid = Grid.from_pulse(pulse, dt=float(dt), dT=dT)
    fields = prepare(pulse, resolved_grid)
    rate = _ionization_rate_jit(fields, resolved_grid, resolved_params)
    if return_time:
        return jnp.asarray(resolved_grid.t_grid), rate
    return rate


def _complete_basis(B0: np.ndarray, target_n_pol: int) -> np.ndarray:
    """Orthonormally complete a basis to ``target_n_pol`` columns in 3D while preserving existing columns."""
    n0 = B0.shape[1]
    if n0 >= target_n_pol:
        return B0[:, :target_n_pol]
    eye = np.eye(3, dtype=np.float64)
    mat = np.column_stack([B0, eye])
    q, _ = np.linalg.qr(mat)
    for i in range(n0):
        if np.dot(q[:, i], B0[:, i]) < 0:
            q[:, i] *= -1.0
    return q[:, :target_n_pol]


@jax.tree_util.register_pytree_node_class
class _PaddedPulse:
    """Internal adapter that pads a lower-``n_pol`` pulse with trailing zeros to match ``target_n_pol``."""

    def __init__(self, pulse, target_n_pol: int):
        self.pulse = pulse
        self.n_pol = int(target_n_pol)
        self._pad = int(target_n_pol) - int(pulse.n_pol)

    def tree_flatten(self):
        return (self.pulse,), (self.n_pol, self._pad)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pulse = children[0]
        obj.n_pol, obj._pad = aux
        return obj

    def vector_potential(self, t, cep_shift=0.0):
        a = self.pulse.vector_potential(t, cep_shift=cep_shift)
        return jnp.pad(a, (0, self._pad))

    def time_interval(self):
        return self.pulse.time_interval()

    @property
    def basis(self):
        b0 = pulse_basis(self.pulse)
        return _complete_basis(b0, self.n_pol)


def prepare_batch(
    pulses,
    grid: Grid | None = None,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
    refine: int = DEFAULT_REFINE,
    inv_mass=None,
    alpha=None,
    dT_target: float = 1e-3,
):
    """Precompute and stack fields for an arbitrary sequence of pulse objects.

    If ``grid`` is not supplied, one is constructed automatically via
    :func:`~gasfir.grids.grid_for_pulses` (covering the widest time window and
    using ``dT="auto"`` spectral step selection by default).  Pulses with fewer
    polarization components than ``grid.n_pol`` are automatically zero-padded to
    ``grid.n_pol``.

    Args:
        pulses: Sequence of pulse objects (can mix :class:`~gasfir.pulses.CosNPulse`,
            :class:`~gasfir.pulses.FlatTopPulse`,
            :class:`~gasfir.pulses.FlatFrequencyPulse`,
            :class:`~gasfir.pulses.DataPulse`,
            :class:`~gasfir.pulses.SumOfPulses`, etc.).
        grid: Optional shared :class:`~gasfir.grids.Grid`.  Built automatically
            if ``None``.
        dt: Ionization-moment spacing in a.u. when building ``grid`` automatically.
        dT: Excursion-time spacing in a.u. (or ``"auto"``) when building ``grid``
            automatically.
        refine: Quadrature refinement factor passed to :func:`prepare`.
        inv_mass: Optional fixed inverse-mass tensor ``(n_pol, n_pol)``.
        alpha: Optional fixed polarisability tensor ``(n_pol, n_pol)``.
        dT_target: Relative accuracy target for ``dT="auto"``.

    Returns:
        Tuple ``(fields_batch, grid)`` ready for :func:`ionization_rate_batch`
        and :func:`ionization_probability_batch`.
    """
    pulses = list(pulses)
    if not pulses:
        raise ValueError("prepare_batch requires at least one pulse")
    if grid is None:
        grid = grid_for_pulses(pulses, dt=dt, dT=dT, dT_target=dT_target)
    per_pulse = []
    for p in pulses:
        p_eff = _PaddedPulse(p, grid.n_pol) if p.n_pol < grid.n_pol else p
        per_pulse.append(
            prepare(p_eff, grid, inv_mass=inv_mass, alpha=alpha, refine=refine)
        )
    return stack_fields(per_pulse), grid


def ionization_rate_batch(
    fields_batch,
    grid=None,
    params=None,
    *,
    chunk_size: int | str | None = None,
    dt: float = 2.0,
    dT: float | str = "auto",
    refine: int = DEFAULT_REFINE,
    return_time: bool = False,
):
    """Sub-cycle ionization rates :math:`\\Gamma(t)` for a batch of pulses.

    Can be called either directly with a sequence of pulse objects::

        rates = ionization_rate_batch(pulses, "H_diabatic")
        t, rates = ionization_rate_batch(pulses, "H_diabatic", return_time=True)

    or with precomputed ``(fields_batch, grid)`` from :func:`prepare_batch`::

        fields_batch, grid = prepare_batch(pulses)
        rates = ionization_rate_batch(fields_batch, grid, params, chunk_size="auto")

    Args:
        fields_batch: Either a stacked :class:`~gasfir.pulses.PulseFields` /
            :class:`~gasfir.pulses.ContractedFields` from :func:`prepare_batch`
            (or :func:`stack_fields`), or a sequence of pulse objects.
        grid: :class:`~gasfir.grids.Grid` when ``fields_batch`` is precomputed
            fields (or when passing an explicit grid with a pulse list), or
            medium parameters when ``fields_batch`` is a sequence of pulses.
        params: Kernel parameters (when ``grid`` is a :class:`~gasfir.grids.Grid`).
        chunk_size: Evaluate this many pulses at a time instead of all at once,
            or ``"auto"`` to size from available device/host memory.
        dt: Ionization-moment spacing in a.u. when building the grid automatically.
        dT: Excursion-time spacing in a.u. (or ``"auto"``) when building the grid
            automatically.
        refine: Quadrature refinement when precomputing from pulse objects.
        return_time: If ``True``, return ``(t_grid, rates)`` instead of ``rates``
            alone.

    Returns:
        Array ``rates`` of shape ``(n_pulses, n_t)``, or ``(t_grid, rates)`` when
        ``return_time=True``.
    """
    if not isinstance(fields_batch, (PulseFields, ContractedFields)):
        if isinstance(grid, Grid):
            resolved_grid = grid
            resolved_params = _resolve_params(params)
            fields_batch, resolved_grid = prepare_batch(
                fields_batch, grid=resolved_grid, refine=refine
            )
        else:
            resolved_params = _resolve_params(params if grid is None else grid)
            fields_batch, resolved_grid = prepare_batch(
                fields_batch, dt=dt, dT=dT, refine=refine
            )
    else:
        if not isinstance(grid, Grid):
            raise TypeError(
                "When passing precomputed fields_batch to ionization_rate_batch, "
                "the second argument must be a Grid."
            )
        resolved_grid = grid
        resolved_params = _resolve_params(params)

    if chunk_size == "auto":
        from .resources import plan_kernel

        n = int(jax.tree.leaves(fields_batch)[0].shape[0])
        chunk_size = plan_kernel(resolved_grid.n_T * resolved_grid.n_t, n).pulse_chunk

    fn = functools.partial(
        _ionization_rate_jit,
        grid=resolved_grid,
        params=resolved_params,
    )
    if chunk_size is None:
        rates = jax.vmap(fn)(fields_batch)
    else:
        rates = jax.lax.map(fn, fields_batch, batch_size=int(chunk_size))
    if return_time:
        return jnp.asarray(resolved_grid.t_grid), rates
    return rates


def ionization_probability_batch(
    fields_batch,
    grid=None,
    params=None,
    return_electron_density: bool | None = None,
    chunk_size: int | str | None = None,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
    refine: int = DEFAULT_REFINE,
):
    """Probabilities for a batch of pulses sharing one grid.

    Can be called either directly with a sequence of pulse objects::

        P = ionization_probability_batch(pulses, "H_diabatic")

    or with precomputed ``(fields_batch, grid)`` from :func:`prepare_batch`::

        fields_batch, grid = prepare_batch(pulses)
        P = ionization_probability_batch(fields_batch, grid, params, chunk_size="auto")

    Args:
        fields_batch: Either a stacked :class:`~gasfir.pulses.PulseFields` /
            :class:`~gasfir.pulses.ContractedFields` whose leaves carry a
            leading batch axis (build with :func:`prepare_batch` or
            :func:`stack_fields`), or a sequence of pulse objects.
        grid: :class:`~gasfir.grids.Grid` when ``fields_batch`` is precomputed
            fields (or when passing an explicit grid with a pulse list), or
            medium parameters when ``fields_batch`` is a sequence of pulses.
        params: Kernel parameters, shared across the batch (when ``grid`` is a
            :class:`~gasfir.grids.Grid`).
        return_electron_density: See :func:`ionization_probability`.
        chunk_size: Evaluate this many pulses at a time instead of all at once.
            The kernel is ``(n_T, n_t)`` *per pulse*, so a plain ``vmap`` over a
            large batch of long pulses needs memory proportional to
            ``n_pulses * n_T * n_t`` and can exceed the RAM; chunking trades a
            little parallelism for a bounded footprint.  ``None`` means one
            ``vmap`` over everything; ``"auto"`` sizes the chunk from available
            memory via :func:`gasfir.resources.plan_kernel`.
        dt: Ionization-moment spacing in a.u. when building the grid automatically.
        dT: Excursion-time spacing in a.u. (or ``"auto"``) when building the grid
            automatically.
        refine: Quadrature refinement when precomputing from pulse objects.

    Returns:
        Shape ``(n_pulses,)``.
    """
    if not isinstance(fields_batch, (PulseFields, ContractedFields)):
        if isinstance(grid, Grid):
            resolved_grid = grid
            raw_params = params
            fields_batch, resolved_grid = prepare_batch(
                fields_batch, grid=resolved_grid, refine=refine
            )
        else:
            raw_params = params if grid is None else grid
            fields_batch, resolved_grid = prepare_batch(
                fields_batch, dt=dt, dT=dT, refine=refine
            )
    else:
        if not isinstance(grid, Grid):
            raise TypeError(
                "When passing precomputed fields_batch to ionization_probability_batch, "
                "the second argument must be a Grid."
            )
        resolved_grid = grid
        raw_params = params
    resolved_params = _resolve_params(raw_params)
    return_electron_density = _electron_density_default(
        return_electron_density, raw_params
    )

    if chunk_size == "auto":
        # Sized from the machine, not a constant: peak memory goes as
        # chunk * n_T * n_t, so the right chunk depends on the memory this
        # process actually has.  See :mod:`gasfir.resources`.
        from .resources import plan_kernel

        n = int(jax.tree.leaves(fields_batch)[0].shape[0])
        chunk_size = plan_kernel(resolved_grid.n_T * resolved_grid.n_t, n).pulse_chunk
    fn = functools.partial(
        _ionization_probability_jit,
        grid=resolved_grid,
        params=resolved_params,
        return_electron_density=return_electron_density,
    )
    if chunk_size is None:
        return jax.vmap(fn)(fields_batch)
    return jax.lax.map(fn, fields_batch, batch_size=int(chunk_size))


def stack_fields(fields_list):
    """Stack per-pulse fields along a new leading axis.

    The entries are what :func:`prepare` returns:
    :class:`~gasfir.pulses.PulseFields`, or
    :class:`~gasfir.pulses.ContractedFields` when medium tensors were given.
    All entries must be of the same type and on the same grid.
    """
    return jax.tree.map(lambda *xs: jnp.stack(xs), *fields_list)


def residuals(
    fields_batch,
    grid: Grid,
    params: KernelParams,
    target,
    sigma=5e-2,
    chunk_size: int | None = None,
    return_electron_density: bool | None = None,
):
    """Normalised residual vector ``(model - target) / sigma``.

    The model is the probability, or for a solid the electron density
    :math:`n_e` (see :func:`ionization_probability`).  A fit usually passes a
    bare ``KernelParams``, which carries no cell, so pass
    ``return_electron_density=True`` when fitting solid data.

    This is the function to hand to a least-squares solver.  Because
    ``n_params`` is small and ``n_pulses`` is large, differentiate it with
    ``jax.jacfwd`` -- forward mode costs ``n_params`` passes and, unlike
    reverse mode, does not have to store the intermediate ``(n_T, n_t)``
    kernel arrays for a backward pass.
    """
    model = ionization_probability_batch(
        fields_batch,
        grid,
        params,
        chunk_size=chunk_size,
        return_electron_density=return_electron_density,
    )
    return (model - target) / sigma


def chi2(
    fields_batch,
    grid: Grid,
    params: KernelParams,
    target,
    sigma=5e-2,
    chunk_size: int | None = None,
    return_electron_density: bool | None = None,
):
    """Scalar sum of squared normalised residuals."""
    r = residuals(
        fields_batch, grid, params, target, sigma, chunk_size, return_electron_density
    )
    return jnp.sum(r * r)
