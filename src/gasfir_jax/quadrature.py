"""Differentiable quadrature.

Three routines:

* :func:`integrate_oscillating` -- the oscillatory-integral rule that is the
  numerical heart of GASFIR.  Its branch is the single most dangerous spot in
  the whole port; see the note below.
* :func:`cumulative_simpson` / :func:`simpson` -- replacements for the SciPy
  functions, matching their edge conventions.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

# --------------------------------------------------------------------------
# Oscillatory integral
# --------------------------------------------------------------------------


def integrate_oscillating(
    X: jnp.ndarray,
    f: jnp.ndarray,
    phi: jnp.ndarray,
    phase_step_threshold: float = 1e-3,
) -> jnp.ndarray:
    r"""Evaluate :math:`\int dx\, f(x)\, e^{i\phi(x)}` for oscillatory integrands.

    Port of legacy ``utils.integrate_oscillating_function_jit``.  Over each
    interval the integrand is approximated by a linear ``f`` and a linear
    ``phi``, which is integrated exactly; when the phase step is tiny the exact
    form loses precision to cancellation, so a Taylor form is used instead.

    Args:
        X: Sorted abscissae, shape ``(n,)``.
        f: Integrand amplitude, shape ``(n,)`` or ``(n, m)``.
        phi: Complex phase, same shape as ``f``.  The legacy convention is that
            the *stored* phase is ``-1j`` times the phase used in the formula;
            that factor is applied here, exactly as legacy does.
        phase_step_threshold: Below this |Re dphi| the Taylor branch is used.

    Returns:
        Shape ``(m,)`` for 2-D input, scalar for 1-D input.

    Note:
        **Gradient safety.**  A plain ``jnp.where`` here yields correct values
        but ``NaN`` gradients: the discarded exact branch evaluates
        ``1/dphi**2``, which is ``inf`` when ``dphi == 0``, and AD then forms
        ``0 * inf``.  The fix is the double-``where`` idiom -- sanitise ``dphi``
        *before* it reaches the dangerous expression so its derivative is
        finite even where the result is thrown away.
    """
    squeeze = f.ndim == 1
    if squeeze:
        f = f[:, None]
        phi = phi[:, None]

    if X.shape[0] != f.shape[0] or X.shape[0] != phi.shape[0]:
        raise ValueError(
            f"leading dimensions must match: X{X.shape}, f{f.shape}, phi{phi.shape}"
        )

    dx = (X[1:] - X[:-1])[:, None]

    f1, f2 = f[:-1], f[1:]
    # legacy applies the -1j scaling to the stored phase, and pairs
    # phi1 <- index k+1, phi2 <- index k
    phi1 = -1j * phi[1:]
    phi2 = -1j * phi[:-1]

    df = f2 - f1
    dphi = phi1 - phi2

    is_small = jnp.abs(dphi.real) < phase_step_threshold

    # --- double-where: never let dphi==0 reach the 1/dphi**2 expression ---
    safe_dphi = jnp.where(is_small, jnp.ones_like(dphi), dphi)

    # ``exp(1j*phi1)`` and ``exp(1j*phi2)`` are ``exp(phi[1:])`` and
    # ``exp(phi[:-1])`` -- overlapping slices of one array.  Evaluating them
    # separately costs 2(n-1) complex exponentials where n suffice; the
    # exponentials dominate this routine, which in turn dominates a residual
    # evaluation.  Compute once, slice twice.
    e_all = jnp.exp(phi)
    e2_, e1_ = e_all[:-1], e_all[1:]

    exact = (1.0 / (safe_dphi * safe_dphi)) * (
        e1_ * (df - 1j * f2 * safe_dphi) - (df - 1j * f1 * safe_dphi) * e2_
    )
    # Coefficient is 1/12, NOT legacy's 0.125.  Expanding the exact branch
    # about dphi = 0 gives
    #     exp(i phi_mid) * [ (f1+f2)/2  +  i dphi df / 12  -  (f1+f2) dphi^2/48 + ...]
    # so 1/8 leaves an O(dphi) residual -- the Taylor branch is only
    # first-order accurate in legacy, and at the 1e-3 crossover it is ~260x
    # worse than it should be.  See DIVERGENCES.md.
    taylor = (0.5 * (f1 + f2) + (1.0 / 12.0) * 1j * dphi * df) * jnp.exp(
        0.5j * (phi1 + phi2)
    )

    Z = jnp.where(is_small, taylor, exact)
    out = jnp.sum(Z * dx, axis=0)
    return out[0] if squeeze else out


# --------------------------------------------------------------------------
# Newton-Cotes
# --------------------------------------------------------------------------


def _forward_subintegrals(y: jnp.ndarray, d) -> jnp.ndarray:
    """Integral over each ``[x_i, x_i+1]`` using the parabola through i, i+1, i+2.

    Returns ``n-2`` values, indexed by the left endpoint.
    """
    return (d / 3.0) * (1.25 * y[:-2] + 2.0 * y[1:-1] - 0.25 * y[2:])


def cumulative_simpson(
    y: jnp.ndarray, x: jnp.ndarray, axis: int = 0
) -> jnp.ndarray:
    """Cumulative Simpson integral with a leading zero, on a **uniform** grid.

    Reproduces ``scipy.integrate.cumulative_simpson(y, x=x, initial=0.0)``:
    same length as the input, starting at 0.

    Each sub-interval is integrated with a parabola through three consecutive
    points, but the *direction* of the stencil alternates -- even intervals use
    the forward parabola ``(i, i+1, i+2)``, odd ones the backward parabola
    ``(i-1, i, i+1)``.  The alternation makes the leading error terms cancel
    pairwise, giving ``O(h^4)`` global accuracy instead of the ``O(h^3)`` a
    single fixed direction would yield.

    Args:
        y: Integrand, integrated along ``axis``.
        x: Abscissae, 1-D, uniformly spaced, matching ``y.shape[axis]``.
        axis: Axis to integrate along.

    Returns:
        Array with the same shape as ``y``.

    Note:
        Uniform spacing is assumed and is guaranteed by
        :class:`~gasfir_jax.grids.Grid`, whose dense grid is an ``arange``.
    """
    y = jnp.moveaxis(y, axis, 0)
    n = x.shape[0]
    if n < 2:
        return jnp.moveaxis(jnp.zeros_like(y), 0, axis)

    d = x[1] - x[0]
    if n == 2:  # a single interval admits nothing better than a trapezoid
        step = 0.5 * d * (y[0] + y[1])
        out = jnp.stack([jnp.zeros_like(y[0]), step], axis=0)
        return jnp.moveaxis(out, 0, axis)

    h1 = _forward_subintegrals(y, d)  # h1[i]: interval i, forward stencil
    # Backward stencil: run the forward rule on the reversed array.  Entry k of
    # the flipped result is the integral over interval k+1.
    h2 = jnp.flip(_forward_subintegrals(jnp.flip(y, axis=0), d), axis=0)

    n_int = n - 1
    # `n` is static, so the index sets are built in NumPy at trace time.
    # h1 only reaches interval n-3, so when n_int is odd (even `n`) the final
    # even interval has no forward stencil -- it is filled by the h2 overwrite.
    even = np.arange(0, min(n_int, n - 2), 2)
    odd = np.arange(1, n_int, 2)

    steps = jnp.zeros((n_int,) + y.shape[1:], dtype=y.dtype)
    steps = steps.at[even].set(h1[even])
    steps = steps.at[odd].set(h2[odd - 1])
    steps = steps.at[-1].set(h2[-1])  # last interval: backward stencil only

    out = jnp.concatenate(
        [jnp.zeros_like(y[:1]), jnp.cumsum(steps, axis=0)], axis=0
    )
    return jnp.moveaxis(out, 0, axis)


def simpson(y: jnp.ndarray, x: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """Definite Simpson integral, equivalent to ``scipy.integrate.simpson``.

    For an even number of intervals this is composite Simpson.  For an odd
    number SciPy's default (``even='simpson'``) handles the trailing interval
    with a correction term; that is reproduced here.
    """
    y = jnp.moveaxis(y, axis, 0)
    n = x.shape[0]
    if n < 2:
        return jnp.zeros(y.shape[1:], dtype=y.dtype)
    if n == 2:
        return 0.5 * (x[1] - x[0]) * (y[0] + y[1])

    n_int = n - 1
    even_end = n_int - (n_int % 2)  # largest even interval count

    def _shape(v):
        return v.reshape((-1,) + (1,) * (y.ndim - 1))

    # composite Simpson over pairs of intervals [2k, 2k+2]
    k = jnp.arange(even_end // 2)
    x0, x1, x2 = x[2 * k], x[2 * k + 1], x[2 * k + 2]
    y0, y1, y2 = y[2 * k], y[2 * k + 1], y[2 * k + 2]
    h0, h1 = x1 - x0, x2 - x1
    hsum, hprod = h0 + h1, h0 * h1
    # Exact integral of the parabola through the three points.  For a uniform
    # grid the weights collapse to the familiar h/3 * (1, 4, 1).
    contrib = _shape(hsum / 6.0) * (
        y0 * _shape(2.0 - h1 / h0)
        + y1 * _shape(hsum * hsum / hprod)
        + y2 * _shape(2.0 - h0 / h1)
    )
    total = jnp.sum(contrib, axis=0)

    if n_int % 2 == 1:
        # trailing odd interval: SciPy's cubic-fit correction
        h0 = x[-2] - x[-3]
        h1 = x[-1] - x[-2]
        alpha = (2.0 * h1 * h1 + 3.0 * h0 * h1) / (6.0 * (h0 + h1))
        beta = (h1 * h1 + 3.0 * h0 * h1) / (6.0 * h0)
        eta = h1 * h1 * h1 / (6.0 * h0 * (h0 + h1))
        total = total + alpha * y[-1] + beta * y[-2] - eta * y[-3]

    return total
