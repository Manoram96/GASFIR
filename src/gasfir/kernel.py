r"""The GASFIR kernel, written as a polarization bilinear form.

Structure
---------
The pre-exponential factor of the kernel is

.. math::
    f(t,T) = (i\pi)^{3/2} a_0\, \mathrm{term0}^{3/2+a_4}
             \sum_{ij} E_i(t{+}T)\, M_{ij}\, E_j(t{-}T)

with, writing :math:`u = A(t{+}T) - A(t{-}T)` and
:math:`v = A(t{+}T) + A(t{-}T) - 2\bar A`,

.. math::
    M_{ij} = 2\,\mathrm{term0}\,\delta_{ij}
           - a_6 u_i u_j
           - a_5 \mathrm{term0}^2 T^2 v_i v_j
           - i\sqrt{a_5 a_6}\,\mathrm{term0}\,T\,(u_i v_j - v_i u_j).

Setting ``n_pol = 1`` reduces this to
``2*term0 - a6*u^2 - a5*term0^2*T^2*v^2``, the bracket in v1
``gasfir.kernels.Kernel_f_term``, so the linear and circular kernels are the
same expression evaluated at ``n_pol = 1`` and ``n_pol >= 2``.

The last term is antisymmetric in ``i, j``, so it vanishes on the diagonal and
is absent when ``n_pol = 1``; the code skips it at trace time in that case.
For ``n_pol >= 2`` it carries the dependence on helicity.

.. note::
   The weight :math:`\sqrt{a_5 a_6}` on the antisymmetric term is the one that
   makes it consistent with the diagonal ``a5``/``a6`` terms when the bracket
   is written in factored form; see :func:`_helicity_weight`.  It equals 1 at
   ``a5 = a6 = 1``, where it agrees with v1 ``kernels_circ.py`` (which uses 1
   on the off-diagonal terms for all ``a5``, ``a6``).  It only affects
   ``n_pol >= 2``.
"""

from __future__ import annotations

import os as _os
from typing import NamedTuple

import jax.numpy as jnp

#: Grid size (``n_T * n_t`` points per pulse) up to which the kernel's index
#: arrays are "baked".  For each ``(t, T)`` grid point the kernel reads the
#: field at ``t + T`` and ``t - T`` through integer index arrays.  On grids up
#: to this size those arrays are computed once in NumPy and embedded in the
#: compiled program as constants, which makes each evaluation faster.  Above
#: it they are computed inside the program on every call instead, because very
#: large embedded constants make compilation slow while the run-time gain stays
#: small.  The environment variable ``GASFIR_INDEX_MODE`` (``"baked"`` or any
#: other value, e.g. ``"traced"``) overrides this choice.
#: ``benchmarks/profile_hotpath.py`` compares the two on a given machine.
BAKE_INDEX_MAX_ELEMENTS = 2_000_000


class KernelParams(NamedTuple):
    """Fitted kernel parameters.  A ``NamedTuple`` is already a valid pytree.

    Grid-resolution knobs (``div_p``, ``div_theta``) and ``T_thresh``
    deliberately do **not** live here: they are static configuration, and
    putting them in the traced parameter set would force a recompile on every
    resolution change.

    ``m_eff`` and ``alpha_pol`` live here, not outside, because they are
    **fitted** like everything else (every solid-state parameter set varies
    ``m_eff``).  Keeping them here is what lets ``jax.grad`` reach them.  The
    contraction they drive is only ``O(n_dense)``, cheap next to the
    ``(n_T, n_t)`` kernel itself, so redoing it on every evaluation keeps them
    differentiable at little cost.  What stays cached is the expensive part:
    the *tensor* field integrals in :class:`~gasfir.pulses.PulseFields`.

    Attributes:
        a0: Overall normalisation.
        a1: Gaussian-smearing / tunnelling time constant.
        a2: Weight of ``xi1`` in the real damping term.
        E_g: Ionization potential or band gap (a.u.).
        a3: Weight of ``xi2`` in the real damping term.
        a4: Additional power of ``term0`` (Coulomb correction).
        a5: Multiplier of the ``v v`` term in the numerator.
        a6: Multiplier of the ``u u`` term in the numerator.
        m_eff: Effective mass (scalar, 1-D diagonal, or ``(3, 3)`` /
            ``(n_pol, n_pol)`` matrix).
        alpha_pol: Static polarisability driving the Stark shift (scalar,
            1-D diagonal, or ``(3, 3)`` / ``(n_pol, n_pol)`` matrix).
    """

    a0: float
    a1: float
    a2: float
    E_g: float
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 1.0
    a6: float = 1.0
    m_eff: float | jnp.ndarray = 1.0
    alpha_pol: float | jnp.ndarray = 0.0


def gasfir_M(term0, u, v, T, params: KernelParams):
    """Polarization matrix ``M_ij`` of the pre-exponential factor.

    The explicit form of the model.  :func:`kernel_matrices` does not call
    this; it evaluates the same contraction through :func:`gasfir_bilinear`
    without forming ``M``, and ``test_polarization`` checks that the two agree.
    Only ``a5`` and ``a6`` are read from ``params``.

    Args:
        term0: ``i/(T + i a1)``, shape ``(n_T, 1)`` or broadcastable.
        u: ``A(t+T) - A(t-T)``, shape ``(n_T, n_t, n_pol)``.
        v: ``A(t+T) + A(t-T) - 2 Abar``, shape ``(n_T, n_t, n_pol)``.
        T: Excursion half-time, shape ``(n_T, 1)`` or broadcastable.
        params: Kernel parameters.

    Returns:
        ``(n_T, n_t, n_pol, n_pol)`` complex.
    """
    n_pol = u.shape[-1]
    t0 = term0[..., None, None]  # (n_T, 1, 1, 1)
    TT = T[..., None, None]

    uu = u[..., :, None] * u[..., None, :]
    vv = v[..., :, None] * v[..., None, :]
    uv = u[..., :, None] * v[..., None, :]

    M = -params.a6 * uu - params.a5 * (t0 * t0 * TT * TT) * vv
    M = M + 2.0 * t0 * jnp.eye(n_pol, dtype=M.dtype)

    if n_pol > 1:  # structurally zero for n_pol == 1; skip at trace time
        M = M - 1j * _helicity_weight(params) * t0 * TT * (
            uv - jnp.swapaxes(uv, -1, -2)
        )
    return M


def _helicity_weight(params: KernelParams):
    r"""Weight on the antisymmetric term: :math:`\sqrt{a_5 a_6}`.

    v1 ``kernels_circ.py`` puts ``a5``/``a6`` on the diagonal ``ZZ``/``XX``
    terms but uses 1 on the off-diagonal ``ZX``/``XZ`` terms.  The weight used
    here follows from the factored form of the cross term, which v1 builds as

    .. math::  -(u_i - c v_i)(u_j + c v_j),\qquad c = i\,\mathrm{term0}\,T

    Inserting the weights where they belong, :math:`u \to \sqrt{a_6}\,u` and
    :math:`v \to \sqrt{a_5}\,v`,

    .. math::
        -(\sqrt{a_6}u_i - c\sqrt{a_5}v_i)(\sqrt{a_6}u_j + c\sqrt{a_5}v_j)
        = -a_6 u_iu_j + c^2 a_5 v_iv_j
          - c\sqrt{a_5a_6}\,(u_iv_j - v_iu_j)

    whose ``i = j`` case reproduces the diagonal exactly (with
    :math:`c^2 = -\mathrm{term0}^2T^2`).  So :math:`\sqrt{a_5a_6}` is the only
    weight consistent with the diagonal, and it reduces to 1 at ``a5 = a6 = 1``
    -- the value these are almost always held at.

    Note:
        Mixed-sign ``a5``/``a6`` would make the factorisation complex and is not
        supported for ``n_pol > 1``; the product is taken under ``abs`` so the
        result stays finite rather than ``NaN``, but the physics is undefined
        there.
    """
    return jnp.sqrt(jnp.abs(params.a5 * params.a6))


def gasfir_bilinear(Ep, Em, term0, u, v, T, params: KernelParams):
    """``sum_ij E_i(t+T) M_ij E_j(t-T)`` without ever forming ``M``.

    Every term of :func:`gasfir_M` is an outer product, so the full contraction
    factors into five dot products of length ``n_pol``:

    .. math::
        2\\,\\mathrm{term0}\\,(E_+\\!\\cdot\\!E_-)
        - a_6 (E_+\\!\\cdot\\!u)(u\\!\\cdot\\!E_-)
        - a_5 \\mathrm{term0}^2T^2 (E_+\\!\\cdot\\!v)(v\\!\\cdot\\!E_-)
        - i\\sqrt{a_5a_6}\\,\\mathrm{term0}\\,T\\,[(E_+\\!\\cdot\\!u)(v\\!\\cdot\\!E_-)
                                  - (E_+\\!\\cdot\\!v)(u\\!\\cdot\\!E_-)]

    That turns an ``O(n_pol^2)`` tensor over the whole ``(n_T, n_t)`` grid into
    ``O(n_pol)`` reductions, which is a large saving for ``n_pol > 1`` and
    changes nothing for ``n_pol == 1``.

    This is what :func:`kernel_matrices` calls.  :func:`gasfir_M` is the
    explicit matrix form of the same model; ``test_polarization`` checks that
    the two agree.
    """
    dot = jnp.vecdot

    epem = dot(Ep, Em)
    epu, uem = dot(Ep, u), dot(u, Em)
    epv, vem = dot(Ep, v), dot(v, Em)

    c = term0 * T
    out = 2.0 * term0 * epem - params.a6 * epu * uem - params.a5 * (c * c) * epv * vem
    if u.shape[-1] > 1:  # helicity term; structurally zero in 1-D
        out = out - 1j * _helicity_weight(params) * c * (epu * vem - epv * uem)
    return out


def _apply_medium(fields, params: KernelParams):
    """Contract ``m_eff`` / ``alpha_pol`` into the dense arrays -- ``O(n_dense)``.

    Runs inside the differentiated computation so both are fittable.  It is
    cheap compared with the kernel; the expensive tensor integrals stay cached
    upstream.

    Passing an already-contracted object short-circuits this (fixed medium).
    """
    from .pulses import ContractedFields, contract_medium, isotropic_tensors

    if isinstance(fields, ContractedFields):
        return fields
    inv_mass, alpha = isotropic_tensors(
        fields.n_pol,
        params.m_eff,
        params.alpha_pol,
        basis=getattr(fields, "basis", None),
    )
    return contract_medium(fields, inv_mass, alpha)


def kernel_matrices(fields, grid, params: KernelParams):
    """Build ``(f0, phase0)`` on the ``(n_T, n_t)`` grid.

    Args:
        fields: :class:`~gasfir.pulses.PulseFields` -- the cached tensor
            integrals.  The medium tensors are contracted in *here*, inside the
            traced region, so ``m_eff`` and ``alpha_pol`` are differentiable
            like every other parameter.  A pre-contracted
            :class:`~gasfir.pulses.ContractedFields` is also accepted, in
            which case its stored tensors are used as-is (the fast path for a
            fixed medium).
        grid: Static :class:`~gasfir.grids.Grid`.
        params: Kernel parameters, including ``m_eff`` and ``alpha_pol``.

    Returns:
        ``(f0, phase0)``, both ``(n_T, n_t)`` complex.  The observable is
        ``2 * Re integral f0 * exp(phase0) dT``.
    """
    fields = _apply_medium(fields, params)

    T = jnp.asarray(grid.T_grid)[:, None]  # (n_T, 1)
    is_zero = T == 0.0

    # Index arrays tp, tm (positions of t+T and t-T on the dense field grid)
    # and the mask `valid`.  Up to BAKE_INDEX_MAX_ELEMENTS grid points (or with
    # GASFIR_INDEX_MODE=baked) they are computed once in NumPy and embedded in
    # the compiled program as constants: compilation takes a little longer but
    # every evaluation is faster, which pays off over a fit's many evaluations.
    # Above the threshold they are rebuilt from ``arange`` on each call, which
    # keeps compilation fast on very large grids.  See BAKE_INDEX_MAX_ELEMENTS.
    # The indices keep NumPy's default integer width; int32 gave no speed-up.
    hi = grid.n_dense - 1
    mode = (
        _os.environ.get("GASFIR_INDEX_MODE")
        or _os.environ.get("GASFIR_JAX_INDEX_MODE")
        or "auto"
    )
    if mode == "baked" or (
        mode == "auto" and grid.n_T * grid.n_t <= BAKE_INDEX_MAX_ELEMENTS
    ):
        tp_np, tm_np, valid_np = grid.indices()
        tp, tm = jnp.asarray(tp_np), jnp.asarray(tm_np)
        valid = jnp.asarray(valid_np)
    else:
        Ti = jnp.asarray(grid.Ti_index)[:, None]
        tj = grid.N + grid.nmin + jnp.arange(grid.n_t)[None, :] * grid.n
        tp_raw, tm_raw = tj + Ti, tj - Ti
        valid = (tp_raw >= 0) & (tp_raw <= hi) & (tm_raw >= 0) & (tm_raw <= hi)
        tp, tm = jnp.clip(tp_raw, 0, hi), jnp.clip(tm_raw, 0, hi)

    a1 = params.a1
    # term0 = i/(T + i a1) = (a1 + iT)/(T^2 + a1^2) -- finite at T = 0, so no
    # branch is needed here (v1's explicit T == 0 case is the same value).
    inv_den = 1.0 / (T * T + a1 * a1)
    term0 = (a1 * inv_den) + 1j * (T * inv_den)

    # --- gathers (clipped indices; `valid` masks the garbage afterwards) ---
    Ap = fields.A[tp]  # (n_T, n_t, n_pol)
    Am = fields.A[tm]
    Ep = fields.E[tp]
    Em = fields.E[tm]
    d_intA = fields.intA[tp] - fields.intA[tm]  # (n_T, n_t, n_pol)
    d_intA2 = fields.intA2_eff[tp] - fields.intA2_eff[tm]  # (n_T, n_t)
    d_intE2 = fields.intE2_eff[tp] - fields.intE2_eff[tm]  # (n_T, n_t)

    # --- double-where around the 1/(2T) singularity at T = 0 ---------------
    # (Divide by a safe stand-in where T == 0, then mask the result, so neither
    # the value nor its gradient ever sees 1/0.)  At T -> 0 the true limits are Abar -> A(t) and v -> 0; both the Abar and
    # A2bar terms enter the phase multiplied by T, so forcing them to zero at
    # T == 0 (as v1 does) gives the identical result while keeping the
    # derivative finite.
    safe_2T = jnp.where(is_zero, 1.0, 2.0 * T)
    zero_v = is_zero[..., None]

    Abar = jnp.where(zero_v, 0.0, d_intA / safe_2T[..., None])  # (n_T,n_t,n_pol)
    A2bar = jnp.where(is_zero, 0.0, d_intA2 / safe_2T)  # (n_T,n_t)
    E2bar = jnp.where(is_zero, 0.0, d_intE2 / safe_2T)  # (n_T,n_t)

    u = Ap - Am
    v = Ap + Am - 2.0 * Abar

    # xi1 = |u|^2/4, xi2 = |v|^2/4 -- the traces of the tensor terms.
    xi1 = jnp.sum(u * u, axis=-1) / 4.0
    xi2 = jnp.sum(v * v, axis=-1) / 4.0

    # Abar . M^-1 . Abar cannot be pre-contracted (it is a product of two
    # gathered differences), but it is only an n_pol-length contraction.
    Abar2 = jnp.einsum("...i,ij,...j->...", Abar, fields.inv_mass, Abar)

    # ---------------- phase ----------------
    phase = (
        1j * T * (2.0 * params.E_g + A2bar - Abar2 + E2bar)
        - a1 * (params.a2 * xi1 + params.a3 * xi2 * T / (T + 1j * a1))
        - 3j * jnp.pi / 4.0
    )

    # ---------------- pre-exponential ----------------
    bilinear = gasfir_bilinear(Ep, Em, term0, u, v, T, params)

    prefactor = (1j * jnp.pi) ** 1.5 * params.a0 * term0 ** (1.5 + params.a4)
    f0 = prefactor * bilinear

    f0 = jnp.where(valid, f0, 0.0)
    phase0 = jnp.where(valid, phase, 0.0)
    return f0, phase0
