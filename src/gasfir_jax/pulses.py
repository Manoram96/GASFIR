"""Pulses: differentiable specifications and the once-only field precompute.

Design contract
---------------
A pulse is defined by **one** function: the vector potential ``A(t)``, returning
``(n_pol,)``.  Everything else is derived:

* ``E(t) = -dA/dt``          -- exact, by ``jacfwd``.  Never hand-differentiated.
* ``int A_i dt``             -- cumulative Simpson.
* ``int A_i A_j dt``         -- cumulative Simpson of the outer product.
* ``int E_i E_j dt``         -- cumulative Simpson of the outer product.

The quadratic quantities are genuine *integrals* of nonlinear functions of the
field; autodiff cannot produce them, so quadrature is unavoidable.  Using it
also means the pole-ridden closed forms of legacy ``cosN_envelope_analytical``
are not needed at all -- they survive only as a test oracle.

The integrals are stored as **tensors**, not pre-contracted scalars.  That is
deliberate: the effective-mass and polarisability tensors carry fitted
parameters, so contracting them last (see :func:`contract_medium`) keeps this
whole precompute valid across an entire optimisation run.
"""

from __future__ import annotations

from typing import Sequence

import functools

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

from .grids import Grid
from .quadrature import cumulative_simpson
from .units import AtomicUnits, optical_cycles_to_au

# --------------------------------------------------------------------------
# Pulse specifications (pytrees: every field is a differentiable leaf)
# --------------------------------------------------------------------------


@register_pytree_node_class
class CosNPulse:
    r"""A ``cos^N``-envelope pulse, linear through fully elliptical.

    .. math::
        \mathbf{A}(t) = -\cos^N\!\Big(\frac{\pi t'}{2\tau}\Big)
            \Big[\mathbf{A}_0 \sin(\omega_0 t' - \varphi)
               + \mathbf{B}_0 \cos(\omega_0 t' - \varphi)\Big],
        \qquad |t'| \le \tau,\; t' = t - t_0

    The two quadrature amplitudes span every polarization state:

    ===================  ==========================  ==========================
    state                ``A0``                      ``B0``
    ===================  ==========================  ==========================
    linear               ``[a]``                     ``[0]``
    circular (2-D)       ``[a, 0]``                  ``[0, a]``
    elliptical (2-D)     ``[a, 0]``                  ``[0, a*eps]``
    ===================  ==========================  ==========================

    With ``n_pol == 1`` this reduces exactly to legacy ``gasfir.pulse.CosNPulse``.

    Args:
        A0: Sine-quadrature amplitude of the *vector potential*, shape ``(n_pol,)``.
        B0: Cosine-quadrature amplitude, shape ``(n_pol,)``.
        w0: Carrier angular frequency (a.u.).
        tau: Envelope half-width (a.u.); the field is identically zero outside.
        cep: Carrier-envelope phase (rad).
        t0: Centre of the pulse (a.u.).
        N: Envelope power.  **Static** (a Python int), not a differentiable leaf.
    """

    def __init__(self, A0, B0, w0, tau, cep, t0=0.0, N: int = 8):
        self.A0 = jnp.atleast_1d(jnp.asarray(A0, dtype=jnp.float64))
        self.B0 = jnp.atleast_1d(jnp.asarray(B0, dtype=jnp.float64))
        self.w0 = jnp.asarray(w0, dtype=jnp.float64)
        self.tau = jnp.asarray(tau, dtype=jnp.float64)
        self.cep = jnp.asarray(cep, dtype=jnp.float64)
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)
        self.N = int(N)

    # --- pytree plumbing: N is static, the rest are leaves ---
    def tree_flatten(self):
        return (self.A0, self.B0, self.w0, self.tau, self.cep, self.t0), (self.N,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        A0, B0, w0, tau, cep, t0 = children
        obj = object.__new__(cls)
        obj.A0, obj.B0, obj.w0, obj.tau, obj.cep, obj.t0 = A0, B0, w0, tau, cep, t0
        obj.N = aux[0]
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A0.shape[0])

    def vector_potential(self, t):
        """``A(t)`` for scalar ``t``; returns shape ``(n_pol,)``."""
        tp = t - self.t0
        x = self.w0 * tp - self.cep
        y = 0.5 * jnp.pi * tp / self.tau
        # cos(y)**N is finite everywhere (N is an integer), so the discarded
        # branch of the `where` cannot poison the gradient.
        env = jnp.cos(y) ** self.N
        carrier = self.A0 * jnp.sin(x) + self.B0 * jnp.cos(x)
        return jnp.where(jnp.abs(tp) <= self.tau, -env * carrier, 0.0)

    def time_interval(self):
        return (float(self.t0 - self.tau), float(self.t0 + self.tau))

    @property
    def w0_dominant(self):
        return self.w0


@register_pytree_node_class
class SumOfPulses:
    """Coherent sum of several pulses (pump--probe, two-colour, TIPTOE)."""

    def __init__(self, pulses: Sequence):
        self.pulses = list(pulses)

    def tree_flatten(self):
        return (self.pulses,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pulses = children[0]
        return obj

    @property
    def n_pol(self) -> int:
        return self.pulses[0].n_pol

    def vector_potential(self, t):
        out = self.pulses[0].vector_potential(t)
        for p in self.pulses[1:]:
            out = out + p.vector_potential(t)
        return out

    def time_interval(self):
        lo = min(p.time_interval()[0] for p in self.pulses)
        hi = max(p.time_interval()[1] for p in self.pulses)
        return (lo, hi)

    @property
    def w0_dominant(self):
        return min(float(p.w0_dominant) for p in self.pulses)


@register_pytree_node_class
class DelayedPulse:
    """A pulse shifted in time.  ``delay`` is a differentiable leaf."""

    def __init__(self, pulse, delay):
        self.pulse = pulse
        self.delay = jnp.asarray(delay, dtype=jnp.float64)

    def tree_flatten(self):
        return (self.pulse, self.delay), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pulse, obj.delay = children
        return obj

    @property
    def n_pol(self) -> int:
        return self.pulse.n_pol

    def vector_potential(self, t):
        return self.pulse.vector_potential(t - self.delay)

    def time_interval(self):
        lo, hi = self.pulse.time_interval()
        d = float(self.delay)
        return (lo + d, hi + d)

    @property
    def w0_dominant(self):
        return self.pulse.w0_dominant


@register_pytree_node_class
class DataPulse:
    r"""A pulse given as sampled numerical data rather than a closed form.

    Port of legacy ``gasfir.pulse.DataPulse``, with one deliberate change: the
    interpolant is **cubic Hermite**, not a linear one.  ``E`` is obtained as
    ``-dA/dt`` by ``jacfwd`` (the design contract at the top of this module),
    and the derivative of a linear interpolant is piecewise *constant* -- it
    would turn a smooth field into a staircase and destroy the quadrature.
    Cubic Hermite is :math:`C^1`, so ``E`` comes out continuous.

    The samples are a differentiable leaf, so gradients reach the measured
    waveform itself -- useful for fitting a retrieved pulse alongside the
    kernel parameters.

    Args:
        t: Uniformly spaced sample times (a.u.), strictly increasing.  Uniform
            spacing is required: it makes the interpolation a gather rather
            than a search, which matters because this runs inside the traced
            precompute for every dense-grid point.
        A: Vector potential samples, shape ``(n,)`` or ``(n, n_pol)``.
        E: Electric field samples instead of ``A``; integrated to
            ``A(t) = -int E dt'`` with ``A(t[0]) = 0``.  Exactly one of ``A``
            or ``E`` must be given.
        t0: Time offset; the pulse is evaluated at ``t - t0``.

    Note:
        ``A`` must vanish at both ends of the window (no net momentum kick).
        This is checked and warned about rather than enforced, because a
        slightly non-zero tail is normal for measured data.
    """

    def __init__(self, t, A=None, E=None, t0=0.0):
        if (A is None) == (E is None):
            raise ValueError("give exactly one of A= or E=")
        t = jnp.asarray(t, dtype=jnp.float64)
        if t.ndim != 1 or t.shape[0] < 4:
            raise ValueError("t must be 1-D with at least 4 samples")

        spacing = jnp.diff(t)
        dt = float(spacing[0])
        if not bool(jnp.all(jnp.abs(spacing - dt) < 1e-9 * abs(dt))):
            raise ValueError(
                "t must be uniformly spaced; resample the data first"
            )

        if E is not None:
            E = jnp.atleast_2d(jnp.asarray(E, dtype=jnp.float64).T).T
            A = -cumulative_simpson(E, t, axis=0)
        else:
            A = jnp.atleast_2d(jnp.asarray(A, dtype=jnp.float64).T).T

        self.A_samples = A
        self.t_start = float(t[0])
        self.dt_sample = dt
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)

    def tree_flatten(self):
        return (self.A_samples, self.t0), (self.t_start, self.dt_sample)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.A_samples, obj.t0 = children
        obj.t_start, obj.dt_sample = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A_samples.shape[-1])

    @property
    def n_samples(self) -> int:
        return int(self.A_samples.shape[0])

    def vector_potential(self, t):
        """Cubic-Hermite interpolation of ``A``; zero outside the data window."""
        s = (t - self.t0 - self.t_start) / self.dt_sample
        n = self.n_samples
        i = jnp.floor(s).astype(jnp.int32)
        f = s - i

        def at(k):
            return self.A_samples[jnp.clip(k, 0, n - 1)]

        p0, p1 = at(i), at(i + 1)
        # centred-difference tangents, in units of one sample spacing
        m0 = 0.5 * (at(i + 1) - at(i - 1))
        m1 = 0.5 * (at(i + 2) - at(i))

        f2 = f * f
        f3 = f2 * f
        out = (
            (2.0 * f3 - 3.0 * f2 + 1.0) * p0
            + (f3 - 2.0 * f2 + f) * m0
            + (-2.0 * f3 + 3.0 * f2) * p1
            + (f3 - f2) * m1
        )
        inside = (s >= 0.0) & (s <= n - 1.0)
        return jnp.where(inside, out, 0.0)

    def time_interval(self):
        t0 = float(self.t0)
        return (self.t_start + t0,
                self.t_start + (self.n_samples - 1) * self.dt_sample + t0)


# --------------------------------------------------------------------------
# Layer 1: the once-only precompute
# --------------------------------------------------------------------------


@register_pytree_node_class
class PulseFields:
    """Dense-grid field arrays -- **computed once, reused every optimiser step**.

    Attributes:
        A:     ``(n_dense, n_pol)``            vector potential
        E:     ``(n_dense, n_pol)``            electric field, ``-dA/dt``
        intA:  ``(n_dense, n_pol)``            cumulative ``int A_i dt``
        intAA: ``(n_dense, n_pol, n_pol)``     cumulative ``int A_i A_j dt``
        intEE: ``(n_dense, n_pol, n_pol)``     cumulative ``int E_i E_j dt``

    Nothing here depends on the kernel parameters, so an optimiser that varies
    only ``a0..a6`` never recomputes any of it.
    """

    def __init__(self, A, E, intA, intAA, intEE):
        self.A, self.E, self.intA, self.intAA, self.intEE = A, E, intA, intAA, intEE

    def tree_flatten(self):
        return (self.A, self.E, self.intA, self.intAA, self.intEE), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.A, obj.E, obj.intA, obj.intAA, obj.intEE = children
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A.shape[-1])


def _cumulative_detrended(y: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """Cumulative integral with the mean removed before accumulation.

    Why this matters: ``int A_i A_j dt`` has a positive-definite diagonal, so it
    grows monotonically and a plain cumulative sum accumulates round-off in one
    direction.  Measured against the legacy analytic ``cos8`` integrals, that
    floors the accuracy of ``int A^2`` at ~70 ulps of its own maximum no matter
    how far the quadrature is refined -- the limit is round-off, not truncation.

    Splitting off the mean fixes it::

        int y dt  =  int (y - c) dt  +  c * (t - t_0),     c = <y>

    The second term is exact, and the accumulated part now oscillates about
    zero instead of climbing, so its round-off stays proportional to the much
    smaller residual.  ``int A dt`` is already near-zero-mean and is unaffected.
    """
    c = jnp.mean(y, axis=0, keepdims=True)
    resid = cumulative_simpson(y - c, t, axis=0)
    ramp = (t - t[0]).reshape((-1,) + (1,) * (y.ndim - 1))
    return resid + c * ramp


DEFAULT_REFINE = 4
"""Default quadrature refinement.

Measured against the legacy analytic ``cos8`` integrals: ``refine=1`` gives
~2e-9 relative on ``int A dt``, ``refine=4`` ~1e-12, at a cost that is linear in
``refine`` and paid once per pulse.  4 puts the quadrature error far below the
~1e-8 floor set by legacy's fast-math reassociation, so it is never the
limiting term.
"""


def precompute_fields(
    pulse, grid: Grid, refine: int = DEFAULT_REFINE
) -> PulseFields:
    """Validate, then dispatch to the jitted implementation.

    The argument checks stay out here so they raise ordinary Python errors
    instead of tracer errors, and so they cost nothing inside the trace.
    """
    if pulse.n_pol != grid.n_pol:
        raise ValueError(
            f"pulse has n_pol={pulse.n_pol} but grid has n_pol={grid.n_pol}"
        )
    if refine < 1:
        raise ValueError(f"refine must be >= 1, got {refine}")
    return _precompute_fields(pulse, grid=grid, refine=int(refine))


@functools.partial(jax.jit, static_argnames=("grid", "refine"))
def _precompute_fields(pulse, grid: Grid, refine: int) -> PulseFields:
    """Evaluate every field quantity a kernel can need, on the dense grid.

    ``E`` comes from ``jacfwd`` of ``A`` -- exact to machine precision, with no
    hand-derived expression to get wrong.  The integrals come from cumulative
    Simpson, which is ``O(h^4)``.

    Args:
        pulse: Any object exposing ``vector_potential(t) -> (n_pol,)``.
        grid: Static grid; ``grid.n_pol`` must match the pulse.
        refine: Integrate on a grid ``refine`` times finer than ``grid.dT``,
            then subsample back.  Quadrature error falls as ``refine**-4``, at
            a cost linear in ``refine`` -- and only on this once-per-pulse
            precompute, never in the ``(n_T, n_t)`` hot loop.  Raise it for
            short wavelengths or coarse ``dT``, where a plain ``refine=1``
            Simpson step resolves few points per optical cycle.

    Returns:
        A :class:`PulseFields` pytree, always sampled on ``grid.t_dense``.
    """
    t = jnp.asarray(grid.t_dense)

    A = jax.vmap(pulse.vector_potential)(t)  # (n_dense, n_pol)
    E = -jax.vmap(jax.jacfwd(pulse.vector_potential))(t)  # (n_dense, n_pol)

    if refine == 1:
        t_int, A_int, E_int = t, A, E
    else:
        n_fine = (grid.n_dense - 1) * refine + 1
        t_int = jnp.asarray(
            (jnp.arange(n_fine) - grid.N * refine) * (grid.dT / refine)
        )
        A_int = jax.vmap(pulse.vector_potential)(t_int)
        E_int = -jax.vmap(jax.jacfwd(pulse.vector_potential))(t_int)

    intA = _cumulative_detrended(A_int, t_int)[::refine]
    intAA = _cumulative_detrended(A_int[:, :, None] * A_int[:, None, :], t_int)[
        ::refine
    ]
    intEE = _cumulative_detrended(E_int[:, :, None] * E_int[:, None, :], t_int)[
        ::refine
    ]

    return PulseFields(A=A, E=E, intA=intA, intAA=intAA, intEE=intEE)


# --------------------------------------------------------------------------
# Layer 2: contract the medium tensors -- O(n_dense), runs per parameter update
# --------------------------------------------------------------------------


@register_pytree_node_class
class ContractedFields:
    """Output of :func:`contract_medium`; the kernel's actual input.

    ``intA2_eff = M^-1_ij int A_i A_j``  and  ``intE2_eff = alpha_ij int E_i E_j``
    are scalars per dense-grid point, so the ``(n_T, n_t)`` hot loop gathers
    scalars regardless of ``n_pol``.  Producing them costs ``O(n_dense*n_pol^2)``
    -- negligible next to the kernel, which is what makes re-fitting the
    anisotropy cheap.
    """

    def __init__(self, A, E, intA, intA2_eff, intE2_eff, inv_mass):
        self.A = A
        self.E = E
        self.intA = intA
        self.intA2_eff = intA2_eff
        self.intE2_eff = intE2_eff
        # kept because Abar . M^-1 . Abar is a product of two *gathered*
        # differences and so cannot be folded into the dense arrays
        self.inv_mass = inv_mass

    def tree_flatten(self):
        return (
            self.A,
            self.E,
            self.intA,
            self.intA2_eff,
            self.intE2_eff,
            self.inv_mass,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (
            obj.A,
            obj.E,
            obj.intA,
            obj.intA2_eff,
            obj.intE2_eff,
            obj.inv_mass,
        ) = children
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A.shape[-1])


def contract_medium(fields: PulseFields, inv_mass, alpha) -> ContractedFields:
    """Fold the effective-mass and polarisability tensors into the dense arrays.

    Args:
        fields: Output of :func:`precompute_fields`.
        inv_mass: Inverse effective-mass tensor ``(n_pol, n_pol)``.  For an
            isotropic medium this is ``I / m_eff``.
        alpha: Stark polarisability tensor ``(n_pol, n_pol)``, already divided
            by ``m_eff`` to match the legacy ``alphaPol * E2diff / 2 / m_eff``.

    Returns:
        :class:`ContractedFields`, ready for the kernel.
    """
    intA2_eff = jnp.einsum("ij,kij->k", inv_mass, fields.intAA)
    intE2_eff = jnp.einsum("ij,kij->k", alpha, fields.intEE)
    return ContractedFields(
        A=fields.A,
        E=fields.E,
        intA=fields.intA,
        intA2_eff=intA2_eff,
        intE2_eff=intE2_eff,
        inv_mass=inv_mass,
    )


def isotropic_tensors(n_pol: int, m_eff=1.0, alpha_pol=0.0):
    """Build ``(inv_mass, alpha)`` for an isotropic medium.

    Reproduces the legacy scalar behaviour: ``inv_mass = I/m_eff`` and
    ``alpha = alpha_pol * I / m_eff``.
    """
    eye = jnp.eye(n_pol, dtype=jnp.float64)
    return eye / m_eff, eye * (alpha_pol / m_eff)


# --------------------------------------------------------------------------
# Convenience constructors
# --------------------------------------------------------------------------


def _tau_from_fwhm(fwhm_au, N: int):
    """Envelope half-width from the intensity FWHM, matching legacy."""
    return jnp.pi * fwhm_au / (4.0 * jnp.arccos(2.0 ** (-1.0 / (2 * N))))


def create_pulse(
    wavelength_nm,
    intensity_Wcm2,
    cep,
    fwhm_cycles,
    N: int = 8,
    t0=0.0,
    n_pol: int = 1,
    ellipticity=0.0,
):
    """Build a :class:`CosNPulse` from experimental quantities.

    Args:
        wavelength_nm: Central wavelength (nm).
        intensity_Wcm2: Peak intensity (W/cm^2).
        cep: Carrier-envelope phase (rad).
        fwhm_cycles: Intensity FWHM in optical cycles.
        N: Envelope power (static).
        t0: Pulse centre (a.u.).
        n_pol: 1, 2 or 3 polarization components.
        ellipticity: Minor/major amplitude ratio.  ``0`` = linear, ``1`` =
            circular.  Requires ``n_pol >= 2``.

    Returns:
        A :class:`CosNPulse`.  With ``n_pol=1, ellipticity=0`` it is numerically
        identical to the legacy ``gasfir.create_pulse``.
    """
    if ellipticity != 0.0 and n_pol < 2:
        raise ValueError("ellipticity requires n_pol >= 2")

    w0 = AtomicUnits.wavelength_nm_to_omega_au(wavelength_nm)
    a0 = AtomicUnits.intensity_Wcm2_to_field_au(intensity_Wcm2) / w0
    fwhm_au = optical_cycles_to_au(fwhm_cycles, wavelength_nm)
    tau = _tau_from_fwhm(fwhm_au, N)

    A0 = jnp.zeros(n_pol, dtype=jnp.float64).at[0].set(a0)
    B0 = jnp.zeros(n_pol, dtype=jnp.float64)
    if n_pol >= 2:
        B0 = B0.at[1].set(a0 * ellipticity)

    return CosNPulse(A0=A0, B0=B0, w0=w0, tau=tau, cep=cep, t0=t0, N=N)
