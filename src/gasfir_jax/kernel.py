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
           - i\,\mathrm{term0}\,T\,(u_i v_j - v_i u_j).

Setting ``n_pol = 1`` collapses this to
``2*term0 - a6*u^2 - a5*term0^2*T^2*v^2``, which is *exactly* the bracket in
legacy ``gasfir.kernels.Kernel_f_term``.  The linear and circular kernels are
one model at two ranks, not two models.

The final term is antisymmetric and therefore identically zero when ``i == j``:
it carries the helicity, and costs 1-D nothing because it is *structurally*
absent, not numerically small.

.. note::
   The antisymmetric coefficient is taken from legacy ``kernels_circ.py``,
   where the ``ZX``/``XZ`` terms carry no ``a5``/``a6`` factors even though the
   diagonal terms do.  Whether ``a5``/``a6`` should also weight the
   antisymmetric part is an open physics question; it only matters for
   ``n_pol >= 2``.  See PORTING_PLAN.md section 7.3.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class KernelParams(NamedTuple):
    """Fitted kernel parameters.  A ``NamedTuple`` is already a valid pytree.

    Grid-resolution knobs (``div_p``, ``div_theta``) and ``T_thresh``
    deliberately do **not** live here: they are static configuration, and
    putting them in the traced parameter set would force a recompile on every
    resolution change.

    Attributes:
        a0: Overall normalisation.
        a1: Gaussian-smearing / tunnelling time constant.
        a2: Weight of ``xi1`` in the real damping term.
        E_g: Ionization potential or band gap (a.u.).
        a3: Weight of ``xi2`` in the real damping term.
        a4: Additional power of ``term0`` (Coulomb correction).
        a5: Multiplier of the ``v v`` term in the numerator.
        a6: Multiplier of the ``u u`` term in the numerator.
    """

    a0: float
    a1: float
    a2: float
    E_g: float
    a3: float = 0.0
    a4: float = 0.0
    a5: float = 1.0
    a6: float = 1.0


def gasfir_M(term0, u, v, T, params: KernelParams):
    """Polarization matrix ``M_ij`` of the pre-exponential factor.

    This is the swappable model function: everything around it is fixed
    harness.  ``params`` is treated as an opaque pytree, so it can equally be a
    :class:`KernelParams` or a learned module -- nothing here introspects it
    beyond reading ``a5``/``a6``.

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
        M = M - 1j * t0 * TT * (uv - jnp.swapaxes(uv, -1, -2))
    return M


def gasfir_bilinear(Ep, Em, term0, u, v, T, params: KernelParams):
    """``sum_ij E_i(t+T) M_ij E_j(t-T)`` without ever forming ``M``.

    Every term of :func:`gasfir_M` is an outer product, so the full contraction
    factors into five dot products of length ``n_pol``:

    .. math::
        2\\,\\mathrm{term0}\\,(E_+\\!\\cdot\\!E_-)
        - a_6 (E_+\\!\\cdot\\!u)(u\\!\\cdot\\!E_-)
        - a_5 \\mathrm{term0}^2T^2 (E_+\\!\\cdot\\!v)(v\\!\\cdot\\!E_-)
        - i\\,\\mathrm{term0}\\,T\\,[(E_+\\!\\cdot\\!u)(v\\!\\cdot\\!E_-)
                                  - (E_+\\!\\cdot\\!v)(u\\!\\cdot\\!E_-)]

    That turns an ``O(n_pol^2)`` tensor over the whole ``(n_T, n_t)`` grid into
    ``O(n_pol)`` reductions, which is a large saving for ``n_pol > 1`` and
    changes nothing for ``n_pol == 1``.

    :func:`gasfir_M` remains the readable statement of the model (and the
    swappable surface for a learned kernel); ``test_polarization`` asserts the
    two agree.
    """
    dot = lambda a, b: jnp.sum(a * b, axis=-1)

    epem = dot(Ep, Em)
    epu, uem = dot(Ep, u), dot(u, Em)
    epv, vem = dot(Ep, v), dot(v, Em)

    out = (
        2.0 * term0 * epem
        - params.a6 * epu * uem
        - params.a5 * (term0 * term0 * T * T) * epv * vem
    )
    if u.shape[-1] > 1:  # helicity term; structurally zero in 1-D
        out = out - 1j * term0 * T * (epu * vem - epv * uem)
    return out


def kernel_matrices(fields, grid, params: KernelParams):
    """Build ``(f0, phase0)`` on the ``(n_T, n_t)`` grid.

    Args:
        fields: :class:`~gasfir_jax.pulses.ContractedFields` -- medium tensors
            already folded in, so all gathers here are on scalars or short
            ``n_pol`` vectors.
        grid: Static :class:`~gasfir_jax.grids.Grid`.
        params: Kernel parameters.

    Returns:
        ``(f0, phase0)``, both ``(n_T, n_t)`` complex.  The observable is
        ``2 * Re integral f0 * exp(phase0) dT``.
    """
    tp_np, tm_np, valid_np = grid.indices()
    tp = jnp.asarray(tp_np)
    tm = jnp.asarray(tm_np)
    valid = jnp.asarray(valid_np)

    T = jnp.asarray(grid.T_grid)[:, None]  # (n_T, 1)
    is_zero = jnp.asarray(grid.Ti_index == 0)[:, None]  # (n_T, 1), static

    a1 = params.a1
    # term0 = i/(T + i a1) = (a1 + iT)/(T^2 + a1^2) -- finite at T = 0, so no
    # branch is needed here (legacy's explicit T == 0 case is the same value).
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
    # At T -> 0 the true limits are Abar -> A(t) and v -> 0; both the Abar and
    # A2bar terms enter the phase multiplied by T, so forcing them to zero at
    # T == 0 (as legacy does) gives the identical result while keeping the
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
        1j * (T * (2.0 * params.E_g + A2bar - Abar2) + 0.5 * E2bar)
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
