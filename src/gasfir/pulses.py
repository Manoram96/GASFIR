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
also means v1's closed forms (``cosN_envelope_analytical``), which contain
poles that need special handling, are not needed.

The integrals are stored as **tensors**, not pre-contracted scalars.  That is
deliberate: the effective-mass and polarisability tensors carry fitted
parameters, so contracting them last (see :func:`contract_medium`) keeps this
whole precompute valid across an entire optimisation run.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from .grids import Grid, dT_for_pulses
from .quadrature import cumulative_simpson, simpson
from .units import AtomicUnits, optical_cycles_to_au

# --------------------------------------------------------------------------
# Polarization frames
# --------------------------------------------------------------------------
#
# Every pulse carries a *frame*: an orthonormal ``(3, n_pol)`` matrix whose
# columns are the crystal-Cartesian directions its ``n_pol`` field components
# point along.  ``A_cart(t) = basis @ A(t)``.
#
# This is what lets a field use the smallest dimension it actually occupies.
# A linear pulse along [1, 1, 1] is one-dimensional (``n_pol = 1``, basis =
# the unit [1, 1, 1] vector), and an elliptical pulse is two-dimensional in
# whatever plane it lies in.  Medium tensors defined in the 3-D crystal frame
# are projected into the pulse frame, ``M_frame = B^T M B``, which is exact:
# every tensor contraction in the kernel only ever sees the field components.
# The isotropic scalars ``m_eff`` / ``alpha_pol`` are invariant under the
# projection and need no special handling.
#
# The frame is static (stored as a hashable tuple in the pytree aux data), so
# it never becomes a tracer and costs nothing at run time.


def _freeze_basis(basis) -> Optional[tuple]:
    """Store a ``(3, k)`` frame as a hashable nested tuple (``None`` = default)."""
    if basis is None:
        return None
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] != 3 or not (1 <= arr.shape[1] <= 3):
        raise ValueError(
            f"basis must have shape (3, k) with k in 1..3; got {arr.shape}"
        )
    gram = arr.T @ arr
    if not np.allclose(gram, np.eye(arr.shape[1]), atol=1e-10):
        raise ValueError("basis columns must be orthonormal")
    return tuple(tuple(float(x) for x in row) for row in arr)


def _frame_array(frozen, n_pol: int) -> np.ndarray:
    """Expand a frozen frame; the default is the first ``n_pol`` Cartesian axes."""
    if frozen is None:
        return np.eye(3, dtype=np.float64)[:, : int(n_pol)]
    return np.asarray(frozen, dtype=np.float64)


def pulse_basis(pulse) -> np.ndarray:
    """The ``(3, n_pol)`` crystal-Cartesian frame of ``pulse``'s field components."""
    if hasattr(pulse, "basis"):
        return np.asarray(pulse.basis, dtype=np.float64)
    return np.eye(3, dtype=np.float64)[:, : int(pulse.n_pol)]


def project_tensor(tensor, basis) -> jnp.ndarray:
    r"""Project a medium tensor into a pulse frame: :math:`B^T T B`.

    Args:
        tensor: ``(3, 3)`` tensor in the crystal-Cartesian frame, or an
            ``(n_pol, n_pol)`` tensor already expressed in the pulse frame
            (returned unchanged).
        basis: ``(3, n_pol)`` frame from :func:`pulse_basis`.

    Returns:
        ``(n_pol, n_pol)`` tensor.
    """
    B = np.asarray(basis, dtype=np.float64)
    T = jnp.asarray(tensor, dtype=jnp.float64)
    n = B.shape[1]
    if T.shape == (n, n) and n != 3:
        return T
    if T.shape == (3, 3):
        Bj = jnp.asarray(B)
        return Bj.T @ T @ Bj
    if T.shape == (n, n):
        return T
    raise ValueError(
        f"tensor must be (3, 3) or ({n}, {n}) for a pulse with n_pol={n}; got {T.shape}"
    )


# --------------------------------------------------------------------------
# Shared diagnostics mixin
# --------------------------------------------------------------------------


class _PulseDiagnosticsMixin:
    """Common diagnostic and inspection methods for all pulse classes."""

    #: Frozen ``(3, n_pol)`` frame; ``None`` means the first ``n_pol`` axes.
    _basis: Optional[tuple] = None

    @property
    def basis(self) -> np.ndarray:
        """``(3, n_pol)`` crystal-Cartesian directions of the field components."""
        return _frame_array(self._basis, self.n_pol)  # type: ignore[attr-defined]

    def cartesian_vector_potential(self, t):
        """``A(t)`` expressed in the 3-D crystal-Cartesian frame, shape ``(3,)``."""
        return jnp.asarray(self.basis) @ self.vector_potential(t)  # type: ignore[attr-defined]

    def get_time_interval(self) -> tuple[float, float]:
        """Return ``(t_min, t_max)`` in atomic units."""
        return self.time_interval()  # type: ignore[attr-defined]

    def get_w0(self) -> float:
        """Carrier angular frequency in atomic units.

        Returns ``w0`` for pulses that define a carrier; otherwise the angular
        frequency at the median (50th percentile) of the cumulative power
        spectrum.  :class:`FlatFrequencyPulse` returns its cutoff
        ``bandwidth_au`` and :class:`SumOfPulses` the smallest constituent value.
        """
        if hasattr(self, "w0"):
            return float(self.w0)
        from .grids import spectral_wavelength_nm

        lam = spectral_wavelength_nm(self, percentile=50.0)
        return float(AtomicUnits.wavelength_nm_to_omega_au(lam))

    def electric_field(self, t):
        """Evaluate ``E(t) = -dA/dt`` at scalar or 1-D array ``t``."""
        dA_dt = jax.jacfwd(self.vector_potential)  # type: ignore[attr-defined]
        t_arr = jnp.asarray(t, dtype=jnp.float64)
        if t_arr.ndim == 0:
            return -dA_dt(t_arr)
        return -jax.vmap(dA_dt)(t_arr)

    def get_electric_field(self, t):
        """Evaluate electric field on ``t`` (1-D array or scalar)."""
        out = self.electric_field(t)
        if getattr(self, "n_pol", 1) == 1 and out.ndim >= 1:
            return out[..., 0]
        return out

    def get_vector_potential(self, t):
        """Evaluate vector potential on ``t`` (1-D array or scalar)."""
        t_arr = jnp.asarray(t, dtype=jnp.float64)
        vp = self.vector_potential  # type: ignore[attr-defined]
        out = vp(t_arr) if t_arr.ndim == 0 else jax.vmap(vp)(t_arr)
        if getattr(self, "n_pol", 1) == 1 and out.ndim >= 1:
            return out[..., 0]
        return out

    def ponderomotive_energy(self, n_samples: int = 2049) -> float:
        r"""Cycle-averaged ponderomotive energy at the pulse peak (a.u.).

        .. math:: U_p = \tfrac12\langle|\mathbf{A}|^2\rangle
            = \tfrac14 \sum_i \max_t A_i(t)^2,

        exact for a linear, elliptical or circular carrier in any frame (each
        component is a sinusoid whose squared amplitude is ``max A_i^2``).
        For linear polarization this is ``max |A|^2 / 4``; for circular it is
        ``max |A|^2 / 2``.  For a multi-colour field it is an estimate.
        """
        lo, hi = self.time_interval()  # type: ignore[attr-defined]
        t = jnp.linspace(float(lo), float(hi), int(n_samples), dtype=jnp.float64)
        A = jax.vmap(self.vector_potential)(t)  # type: ignore[attr-defined]
        A = A.reshape(A.shape[0], -1)
        return float(jnp.sum(jnp.max(A * A, axis=0)) / 4.0)

    get_ponderomotive_energy = ponderomotive_energy

    def keldysh_parameter(self, Ip: float | str) -> float:
        r"""Keldysh adiabaticity parameter :math:`\gamma = \sqrt{I_p / (2 U_p)}`.

        Args:
            Ip: Ionization potential / bandgap in atomic units, or an element /
                parameter-set name resolved via
                :func:`~gasfir.atomic_data.get_ionization_potential`.
        """
        if isinstance(Ip, str):
            from .atomic_data import get_ionization_potential

            resolved = get_ionization_potential(Ip, unit="au")
            if resolved is None:
                raise KeyError(f"Unknown element or target {Ip!r}")
            ip_au = resolved
        else:
            ip_au = float(Ip)
        up = self.ponderomotive_energy()
        return float(np.sqrt(ip_au / (2.0 * up)))

    get_keldysh_parameter = keldysh_parameter

    def peak_field_au(self, n_samples: int = 2049) -> float:
        """Peak electric-field magnitude ``max_t |E(t)|`` in atomic units."""
        lo, hi = self.time_interval()  # type: ignore[attr-defined]
        t = jnp.linspace(float(lo), float(hi), int(n_samples), dtype=jnp.float64)
        E = self.electric_field(t)
        return float(jnp.max(jnp.linalg.norm(E, axis=-1)))

    get_max_field_strength = peak_field_au

    def peak_intensity_Wcm2(self, n_samples: int = 2049) -> float:
        """Peak laser intensity in W/cm^2."""
        return float(
            AtomicUnits.field_au_to_intensity_Wcm2(self.peak_field_au(n_samples))
        )

    get_intensity = peak_intensity_Wcm2

    def central_wavelength_nm(self) -> float:
        """Central wavelength in nanometres."""
        return float(AtomicUnits.omega_au_to_wavelength_nm(self.get_w0()))

    get_central_wavelength = central_wavelength_nm

    def ionization_probability(
        self,
        params,
        *,
        dt: float = 2.0,
        dT: float | str = "auto",
        return_electron_density: bool | None = None,
    ):
        """Total ionization probability for this pulse in ``params``.

        For a published solid this is the electron density :math:`n_e`; see
        :func:`~gasfir.observables.ionization_probability`.
        """
        from .observables import probability_from_pulse

        return probability_from_pulse(
            self,
            params,
            return_electron_density=return_electron_density,
            dt=dt,
            dT=dT,
        )

    def ionization_rate(
        self,
        params,
        *,
        dt: float = 2.0,
        dT: float | str = "auto",
        return_time: bool = False,
    ):
        """Sub-cycle diabatic ionization rate :math:`\\Gamma(t)` for this pulse in ``params``."""
        from .observables import rate_from_pulse

        return rate_from_pulse(
            self,
            params,
            dt=dt,
            dT=dT,
            return_time=return_time,
        )

    def prepare(
        self,
        grid=None,
        inv_mass=None,
        alpha=None,
        refine: int = 4,
        *,
        dt: float = 2.0,
        dT: float | str = "auto",
    ):
        """Precompute field integrals for this pulse, automatically configuring grid and tensors."""
        from .observables import prepare

        return prepare(
            self,
            grid=grid,
            inv_mass=inv_mass,
            alpha=alpha,
            refine=refine,
            dt=dt,
            dT=dT,
        )


# --------------------------------------------------------------------------
# Pulse specifications (pytrees: every field is a differentiable leaf)
# --------------------------------------------------------------------------


@register_pytree_node_class
class CosNPulse(_PulseDiagnosticsMixin):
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

    With ``n_pol == 1`` this reduces exactly to v1 ``gasfir.pulse.CosNPulse``.

    Args:
        A0: Sine-quadrature amplitude of the *vector potential*, shape ``(n_pol,)``.
        B0: Cosine-quadrature amplitude, shape ``(n_pol,)``.
        w0: Carrier angular frequency (a.u.).
        tau: Envelope half-width (a.u.); the field is identically zero outside.
        cep: Carrier-envelope phase (rad).
        t0: Centre of the pulse (a.u.).
        N: Envelope power.  **Static** (a Python int), not a differentiable leaf.
        basis: Optional ``(3, n_pol)`` orthonormal crystal-Cartesian frame of the
            ``n_pol`` components (static).  Default: the first ``n_pol`` axes.
    """

    def __init__(self, A0, B0, w0, tau, cep, t0=0.0, N: int = 8, *, basis=None):
        self.A0 = jnp.atleast_1d(jnp.asarray(A0, dtype=jnp.float64))
        self.B0 = jnp.atleast_1d(jnp.asarray(B0, dtype=jnp.float64))
        self.w0 = jnp.asarray(w0, dtype=jnp.float64)
        self.tau = jnp.asarray(tau, dtype=jnp.float64)
        self.cep = jnp.asarray(cep, dtype=jnp.float64)
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)
        self.N = int(N)
        self._basis = _freeze_basis(basis)

    # --- pytree plumbing: N and the frame are static, the rest are leaves ---
    def tree_flatten(self):
        return (self.A0, self.B0, self.w0, self.tau, self.cep, self.t0), (
            self.N,
            self._basis,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        A0, B0, w0, tau, cep, t0 = children
        obj = object.__new__(cls)
        obj.A0, obj.B0, obj.w0, obj.tau, obj.cep, obj.t0 = A0, B0, w0, tau, cep, t0
        obj.N, obj._basis = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A0.shape[0])

    def vector_potential(self, t, cep_shift=0.0):
        """``A(t)`` for scalar ``t``; returns shape ``(n_pol,)``."""
        tp = t - self.t0
        x = self.w0 * tp - (self.cep + cep_shift)
        y = 0.5 * jnp.pi * tp / self.tau
        # cos(y)**N is finite everywhere (N is an integer), so the discarded
        # branch of the `where` cannot poison the gradient.
        env = jnp.cos(y) ** self.N
        carrier = self.A0 * jnp.sin(x) + self.B0 * jnp.cos(x)
        return jnp.where(jnp.abs(tp) <= self.tau, -env * carrier, 0.0)

    def time_interval(self):
        return (float(self.t0 - self.tau), float(self.t0 + self.tau))


@register_pytree_node_class
class FlatTopPulse(_PulseDiagnosticsMixin):
    r"""A flat-top pulse with smooth :math:`C^1` cubic Hermite rise and fall.

    The envelope is ``1`` on the flat region :math:`|t'| \le T_{\mathrm{flat}}/2`,
    rolls off smoothly via :math:`S(q) = 3q^2 - 2q^3` over
    :math:`T_{\mathrm{rise}}`, and is identically zero outside
    :math:`|t'| \ge T_{\mathrm{flat}}/2 + T_{\mathrm{rise}}`:

    .. math::
        \mathbf{A}(t) = S(q)\,
            \Big[\mathbf{A}_0 \sin(\omega_0 t' - \varphi)
               + \mathbf{B}_0 \cos(\omega_0 t' - \varphi)\Big],
        \qquad q = \frac{b - |t'|}{b - a},\;
        a = \frac{T_{\mathrm{flat}}}{2},\;
        b = a + T_{\mathrm{rise}}.

    Supports both the direct JAX tensor form
    ``FlatTopPulse(A0, B0, w0, rise_fall_time, flat_time, cep=0.0, t0=0.0)``
    and the experimental form
    ``FlatTopPulse(central_wavelength=..., peak_intensity=..., cep=..., rise_fall_time=..., flat_time=...)``,
    whose arguments must be passed by keyword.  ``A0`` is the vector-potential
    amplitude ``E0 / w0``.
    """

    def __init__(
        self,
        A0=None,
        B0=None,
        w0=None,
        rise_fall_time=None,
        flat_time=None,
        cep=0.0,
        t0=0.0,
        *,
        central_wavelength=None,
        peak_intensity=None,
        basis=None,
    ):
        if central_wavelength is not None and peak_intensity is not None:
            w0_val = AtomicUnits.wavelength_nm_to_omega_au(central_wavelength)
            a0_val = AtomicUnits.intensity_Wcm2_to_field_au(peak_intensity) / w0_val
            A0 = jnp.asarray([a0_val], dtype=jnp.float64)
            B0 = jnp.zeros(1, dtype=jnp.float64)
            w0 = w0_val

        if A0 is None or w0 is None or rise_fall_time is None or flat_time is None:
            raise ValueError(
                "FlatTopPulse requires (A0, B0, w0, rise_fall_time, flat_time) or "
                "(central_wavelength=..., peak_intensity=..., cep=..., rise_fall_time=..., flat_time=...)"
            )
        self.A0 = jnp.atleast_1d(jnp.asarray(A0, dtype=jnp.float64))
        self.B0 = (
            jnp.zeros_like(self.A0)
            if B0 is None
            else jnp.atleast_1d(jnp.asarray(B0, dtype=jnp.float64))
        )
        self.w0 = jnp.asarray(w0, dtype=jnp.float64)
        self.rise_fall_time = jnp.asarray(rise_fall_time, dtype=jnp.float64)
        self.flat_time = jnp.asarray(flat_time, dtype=jnp.float64)
        self.cep = jnp.asarray(cep, dtype=jnp.float64)
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)
        self._basis = _freeze_basis(basis)

    def tree_flatten(self):
        return (
            self.A0,
            self.B0,
            self.w0,
            self.rise_fall_time,
            self.flat_time,
            self.cep,
            self.t0,
        ), self._basis

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (
            obj.A0,
            obj.B0,
            obj.w0,
            obj.rise_fall_time,
            obj.flat_time,
            obj.cep,
            obj.t0,
        ) = children
        obj._basis = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A0.shape[0])

    def vector_potential(self, t, cep_shift=0.0):
        """``A(t)`` for scalar ``t``; returns shape ``(n_pol,)``."""
        tp = t - self.t0
        x = self.w0 * tp - (self.cep + cep_shift)
        a = 0.5 * self.flat_time
        b = a + self.rise_fall_time
        # Smooth abs(tp) inside q so jacfwd at tp == 0 never sees a kink.
        abs_tp = jnp.sqrt(tp * tp + 1e-30)
        denom = jnp.maximum(b - a, 1e-30)
        q = jnp.clip((b - abs_tp) / denom, 0.0, 1.0)
        ramp = 3.0 * q * q - 2.0 * q * q * q
        env = jnp.where(tp * tp <= a * a, 1.0, jnp.where(tp * tp >= b * b, 0.0, ramp))
        carrier = self.A0 * jnp.sin(x) + self.B0 * jnp.cos(x)
        return env * carrier

    def time_interval(self):
        half = float(0.5 * self.flat_time + self.rise_fall_time)
        t0 = float(self.t0)
        return (t0 - half, t0 + half)


#: Alias retained for v1 compatibility.
flatTopPulse = FlatTopPulse


@register_pytree_node_class
class FlatFrequencyPulse(_PulseDiagnosticsMixin):
    r"""A flat-spectrum (sinc) pulse tapered by a smooth Tukey window.

    In the frequency domain a rectangular spectrum up to cutoff angular
    frequency :math:`\omega_c` (``bandwidth_au``) transforms to a sinc pulse in
    time:

    .. math::
        \mathbf{E}(t) = W(t - t_0)\,\mathbf{E}_0\,
            \left[\frac{\sin x}{x}\cos\varphi
                + \frac{1 - \cos x}{x}\sin\varphi\right],
        \qquad x = \omega_c (t - t_0),

    where :math:`W` is a cosine-tapered Tukey window of full width
    ``time_window_au`` and taper ratio ``taper_fraction``.  The vector potential
    :math:`\mathbf{A}(t)` is obtained by cumulative Simpson integration of
    :math:`-\mathbf{E}(t)` with its mean removed so :math:`\mathbf{A}` vanishes
    at both ends of the window.

    Also available under the alias :class:`SincPulse`.
    """

    def __init__(
        self,
        peak_intensity: float,
        bandwidth_au: float,
        time_window_au: float = 500.0,
        taper_fraction: float = 0.2,
        cep: float = 0.0,
        t0: float = 0.0,
        *,
        n_samples: int = 4097,
        n_pol: int | None = None,
        polarization=None,
        cell=None,
        basis=None,
    ):
        self.peak_intensity = float(peak_intensity)
        self.bandwidth_au = float(bandwidth_au)
        self.time_window_au = float(time_window_au)
        self.taper_fraction = float(taper_fraction)
        self.cep = jnp.asarray(cep, dtype=jnp.float64)
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)

        e0 = float(AtomicUnits.intensity_Wcm2_to_field_au(peak_intensity))
        e_major, _, basis_res = resolve_polarization(
            polarization, ellipticity=0.0, cell=cell, n_pol=n_pol, return_basis=True
        )
        self.E0 = e0 * e_major
        self._basis = _freeze_basis(basis if basis is not None else basis_res)

        n_pts = int(n_samples) if int(n_samples) % 2 == 1 else int(n_samples) + 1
        half = 0.5 * self.time_window_au
        t_grid = jnp.linspace(-half, half, n_pts, dtype=jnp.float64)
        e_even_grid, e_odd_grid = jax.vmap(self._raw_basis_fields_centered)(t_grid)
        # Remove DC component via Simpson integral so A(-L/2) == A(+L/2) == 0 (no net momentum kick).
        dc_even = simpson(e_even_grid, t_grid, axis=0) / self.time_window_au
        dc_odd = simpson(e_odd_grid, t_grid, axis=0) / self.time_window_au
        self.A_even_samples = -cumulative_simpson(
            e_even_grid - dc_even[None, :], t_grid, axis=0
        )
        self.A_odd_samples = -cumulative_simpson(
            e_odd_grid - dc_odd[None, :], t_grid, axis=0
        )
        self.t_start = -half
        self.dt_sample = float(t_grid[1] - t_grid[0])

    def _raw_basis_fields_centered(self, tc):
        """Analytical windowed even/odd sinc basis fields at centered time ``tc = t - t0``."""
        x = self.bandwidth_au * tc
        # sin(x)/x via jnp.sinc(x / pi)
        e_even = jnp.sinc(x / jnp.pi)
        # (1 - cos(x))/x with Taylor expansion near x = 0 so AD has no 0/0.
        x2 = x * x
        e_odd_taylor = 0.5 * x * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0))
        safe_x = jnp.where(jnp.abs(x) > 1e-4, x, 1.0)
        e_odd = jnp.where(
            jnp.abs(x) > 1e-4, (1.0 - jnp.cos(safe_x)) / safe_x, e_odd_taylor
        )

        L = self.time_window_au
        alpha = self.taper_fraction
        flat_limit = 0.5 * L * (1.0 - alpha)
        abs_tc = jnp.sqrt(tc * tc + 1e-30)
        taper_width = jnp.maximum(0.5 * alpha * L, 1e-30)
        taper_arg = jnp.clip((abs_tc - flat_limit) / taper_width, 0.0, 1.0)
        window = jnp.where(
            tc * tc <= flat_limit * flat_limit,
            1.0,
            jnp.where(
                tc * tc >= (0.5 * L) ** 2,
                0.0,
                0.5 * (1.0 + jnp.cos(jnp.pi * taper_arg)),
            ),
        )
        return window * e_even * self.E0, window * e_odd * self.E0

    def _raw_electric_field_centered(self, tc):
        """Analytical windowed sinc field at centered time ``tc = t - t0``."""
        f_even, f_odd = self._raw_basis_fields_centered(tc)
        return f_even * jnp.cos(self.cep) + f_odd * jnp.sin(self.cep)

    @property
    def A_samples(self):
        return self.A_even_samples * jnp.cos(self.cep) + self.A_odd_samples * jnp.sin(
            self.cep
        )

    def tree_flatten(self):
        return (self.A_even_samples, self.A_odd_samples, self.E0, self.cep, self.t0), (
            self.peak_intensity,
            self.bandwidth_au,
            self.time_window_au,
            self.taper_fraction,
            self.t_start,
            self.dt_sample,
            self._basis,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.A_even_samples, obj.A_odd_samples, obj.E0, obj.cep, obj.t0 = children
        (
            obj.peak_intensity,
            obj.bandwidth_au,
            obj.time_window_au,
            obj.taper_fraction,
            obj.t_start,
            obj.dt_sample,
            obj._basis,
        ) = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A_even_samples.shape[-1])

    @property
    def n_samples(self) -> int:
        return int(self.A_even_samples.shape[0])

    def get_w0(self) -> float:
        return float(self.bandwidth_au)

    def vector_potential(self, t, cep_shift=0.0):
        """Cubic-Hermite interpolation of ``A(t)``; zero outside the window."""
        s = (t - self.t0 - self.t_start) / self.dt_sample
        n = self.n_samples
        i = jnp.floor(s).astype(jnp.int32)
        f = s - i
        phi = self.cep + cep_shift
        c_phi = jnp.cos(phi)
        s_phi = jnp.sin(phi)

        def at(k):
            idx = jnp.clip(k, 0, n - 1)
            return self.A_even_samples[idx] * c_phi + self.A_odd_samples[idx] * s_phi

        p0, p1 = at(i), at(i + 1)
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
        half = 0.5 * self.time_window_au
        t0 = float(self.t0)
        return (t0 - half, t0 + half)


#: Alias for :class:`FlatFrequencyPulse` (a flat frequency spectrum is a sinc in time).
SincPulse = FlatFrequencyPulse


@register_pytree_node_class
class PolarizedPulse(_PulseDiagnosticsMixin):
    """Embed a 1-D pulse along a crystallographic or Cartesian polarization vector.

    Args:
        pulse: A 1-D pulse (``n_pol=1``).
        polarization: Direction vector of length 1, 2, or 3 (e.g. ``[1, 0, 0]``,
            ``[1, 1, 0]``, ``[1, 1, 1]``).  A 3-element direction (or any direction
            when ``cell`` is given) becomes a 1-D frame along that unit vector, so
            the result has ``n_pol=1`` and ``basis`` holds the direction; pass
            ``reduce_dim=False`` to keep all three components (``n_pol=3``).  A 1-
            or 2-element vector is used as-is in the first ``len(polarization)``
            Cartesian axes (``[0, 1]`` gives ``n_pol=2`` with ``A_x = 0``).
        cell: Optional :class:`~gasfir.normalization.Cell`,
            :class:`~gasfir.parameter_sets.ParameterSet`, or medium name string
            used to transform crystallographic directions ``[u, v, w]`` into the
            orthonormal crystal Cartesian frame.
        reduce_dim: Reduce a 3-element (or ``cell``-mapped) direction to the 1-D
            frame described above (default ``True``).  Ignored for 1- and
            2-element vectors.
    """

    def __init__(
        self, pulse, polarization, *, cell=None, reduce_dim: bool | None = None
    ):
        if pulse.n_pol != 1:
            raise ValueError(
                f"PolarizedPulse wraps a 1-D pulse (n_pol=1); got n_pol={pulse.n_pol}"
            )
        raw = np.atleast_1d(np.asarray(polarization, dtype=np.float64))
        if raw.ndim != 1 or raw.shape[0] not in (1, 2, 3):
            raise ValueError(
                f"polarization must be 1-D of length 1, 2, or 3; got {raw.shape}"
            )
        if cell is not None or raw.shape[0] == 3:
            should_reduce = True if reduce_dim is None else bool(reduce_dim)
            e_major, _, basis = resolve_polarization(
                raw,
                ellipticity=0.0,
                cell=cell,
                n_pol=None if should_reduce else int(raw.shape[0]),
                return_basis=True,
            )
            pol = e_major
            self._basis = _freeze_basis(basis)
        else:
            norm = float(np.linalg.norm(raw))
            pol = jnp.asarray(raw / norm if norm > 0.0 else raw, dtype=jnp.float64)
            self._basis = _freeze_basis(np.eye(3, dtype=np.float64)[:, : raw.shape[0]])
        self.pulse = pulse
        self.polarization = pol

    def tree_flatten(self):
        return (self.pulse, self.polarization), self._basis

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pulse, obj.polarization = children
        obj._basis = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.polarization.shape[0])

    def get_w0(self) -> float:
        return self.pulse.get_w0()

    def vector_potential(self, t, cep_shift=0.0):
        a_scalar = self.pulse.vector_potential(t, cep_shift=cep_shift)[0]
        return a_scalar * self.polarization

    def time_interval(self):
        return self.pulse.time_interval()


def _freeze_matrix(m) -> tuple[tuple[float, ...], ...]:
    arr = np.asarray(m, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return tuple(tuple(float(x) for x in row) for row in arr)


def _combine_pulse_bases(
    pulses,
) -> tuple[np.ndarray, tuple[tuple[tuple[float, ...], ...], ...]]:
    """Compute the joint orthonormal basis for a sequence of pulses."""
    bases = [pulse_basis(p) for p in pulses]
    if all(
        b.shape == bases[0].shape and np.allclose(b, bases[0], atol=1e-10)
        for b in bases[1:]
    ):
        n = bases[0].shape[1]
        eye = np.eye(n, dtype=np.float64)
        return bases[0], tuple(_freeze_matrix(eye) for _ in bases)

    stacked = np.column_stack(bases)
    u, s, _ = np.linalg.svd(stacked, full_matrices=False)
    rank = int(np.sum(s > 1e-7))
    if rank == 0:
        comb = np.eye(3, dtype=np.float64)[:, :1]
        rank = 1
    else:
        comb = u[:, :rank]
    proj_matrices = tuple(_freeze_matrix(comb.T @ b) for b in bases)
    return comb, proj_matrices


@register_pytree_node_class
class SumOfPulses(_PulseDiagnosticsMixin):
    """Coherent sum of several pulses with optional per-pulse delays and CEP shifts.

    Constituent pulses are projected into their joint minimal subspace:
    collinear pulses remain 1-D (scalar kernel), coplanar pulses use 2-D,
    and out-of-plane fields use 3-D.

    Args:
        pulses: Sequence of pulse objects.
        delays: Optional sequence of per-pulse time delays in a.u. (default ``0.0``
            for each pulse).  Differentiable JAX leaf.
        cep_shifts: Optional sequence of per-pulse carrier-envelope phase shifts in
            radians (default ``0.0`` for each pulse).  Differentiable JAX leaf.
    """

    def __init__(self, pulses: Sequence, delays=None, cep_shifts=None):
        self.pulses = list(pulses)
        if not self.pulses:
            raise ValueError("SumOfPulses requires at least one pulse")
        n = len(self.pulses)
        if delays is None:
            self.delays = jnp.zeros(n, dtype=jnp.float64)
        else:
            d = jnp.atleast_1d(jnp.asarray(delays, dtype=jnp.float64))
            if d.shape != (n,):
                raise ValueError(
                    f"delays must have length {n} to match pulses; got shape {d.shape}"
                )
            self.delays = d
        if cep_shifts is None:
            self.cep_shifts = jnp.zeros(n, dtype=jnp.float64)
        else:
            c = jnp.atleast_1d(jnp.asarray(cep_shifts, dtype=jnp.float64))
            if c.shape != (n,):
                raise ValueError(
                    f"cep_shifts must have length {n} to match pulses; got shape {c.shape}"
                )
            self.cep_shifts = c
        comb_basis, proj_mats = _combine_pulse_bases(self.pulses)
        self._basis = _freeze_basis(comb_basis)
        self._proj_matrices = proj_mats

    def tree_flatten(self):
        return (self.pulses, self.delays, self.cep_shifts), (
            self._basis,
            self._proj_matrices,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pulses, obj.delays, obj.cep_shifts = children
        obj._basis, obj._proj_matrices = aux
        return obj

    @property
    def n_pol(self) -> int:
        if self._basis is not None:
            return len(self._basis[0])
        return max(int(p.n_pol) for p in self.pulses)

    def get_w0(self) -> float:
        return min(p.get_w0() for p in self.pulses)

    def vector_potential(self, t, cep_shift=0.0):
        def eval_p(p, proj_frozen, delay, shift):
            proj = jnp.asarray(proj_frozen, dtype=jnp.float64)
            v = p.vector_potential(t - delay, cep_shift=shift + cep_shift)
            return proj @ v

        out = eval_p(
            self.pulses[0],
            self._proj_matrices[0],
            self.delays[0],
            self.cep_shifts[0],
        )
        for idx, p in enumerate(self.pulses[1:], start=1):
            out = out + eval_p(
                p,
                self._proj_matrices[idx],
                self.delays[idx],
                self.cep_shifts[idx],
            )
        return out

    def time_interval(self):
        lo = min(
            p.time_interval()[0] + float(self.delays[i])
            for i, p in enumerate(self.pulses)
        )
        hi = max(
            p.time_interval()[1] + float(self.delays[i])
            for i, p in enumerate(self.pulses)
        )
        return (lo, hi)


@register_pytree_node_class
class DataPulse(_PulseDiagnosticsMixin):
    r"""A pulse given as sampled numerical data rather than a closed form.

    Port of v1 ``gasfir.pulse.DataPulse``, with one deliberate change: the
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

    def __init__(self, t, A=None, E=None, t0=0.0, *, basis=None):
        if (A is None) == (E is None):
            raise ValueError("give exactly one of A= or E=")
        t = jnp.asarray(t, dtype=jnp.float64)
        if t.ndim != 1 or t.shape[0] < 4:
            raise ValueError("t must be 1-D with at least 4 samples")

        spacing = jnp.diff(t)
        dt = float(spacing[0])
        if not bool(jnp.all(jnp.abs(spacing - dt) < 1e-9 * abs(dt))):
            raise ValueError("t must be uniformly spaced; resample the data first")

        if E is not None:
            E = jnp.atleast_2d(jnp.asarray(E, dtype=jnp.float64).T).T
            A = -cumulative_simpson(E, t, axis=0)
        else:
            A = jnp.atleast_2d(jnp.asarray(A, dtype=jnp.float64).T).T

        # Data-quality warning only -- skipped under jit/grad tracing, where the
        # samples are abstract and cannot be inspected.  The samples are a
        # differentiable leaf by design (fitting a retrieved waveform, or
        # d(rate)/dE(t) sensitivities), so construction must stay traceable.
        try:
            peak_a = float(jnp.max(jnp.abs(A)))
            end_max = float(
                jnp.maximum(jnp.max(jnp.abs(A[0])), jnp.max(jnp.abs(A[-1])))
            )
        except jax.errors.ConcretizationTypeError:
            peak_a, end_max = 0.0, 0.0
        if peak_a > 0.0 and end_max > 0.05 * peak_a:
            warnings.warn(
                f"DataPulse: vector potential does not vanish at window boundaries "
                f"(max(|A[0]|, |A[-1]|) = {end_max:.3e}, {end_max / peak_a:.1%} of peak).",
                UserWarning,
                stacklevel=2,
            )

        self.A_samples = A
        self.t_start = float(t[0])
        self.dt_sample = dt
        self.t0 = jnp.asarray(t0, dtype=jnp.float64)
        self._basis = _freeze_basis(basis)

    def tree_flatten(self):
        return (self.A_samples, self.t0), (
            self.t_start,
            self.dt_sample,
            self._basis,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.A_samples, obj.t0 = children
        obj.t_start, obj.dt_sample, obj._basis = aux
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A_samples.shape[-1])

    @property
    def n_samples(self) -> int:
        return int(self.A_samples.shape[0])

    def _shifted_samples(self, cep_shift):
        r"""Samples with the carrier phase shifted by ``cep_shift``.

        Uses the analytic signal: :math:`A \cos\delta + \mathcal{H}[A] \sin\delta`,
        with the Hilbert transform taken over the sample window by FFT.  For
        :math:`A = \sin(\omega t - \varphi)` this gives
        :math:`\sin(\omega t - \varphi - \delta)`, the same sign convention as
        the closed-form pulses.
        """
        if isinstance(cep_shift, (int, float)) and cep_shift == 0.0:
            return self.A_samples
        A = self.A_samples
        n = A.shape[0]
        sgn = jnp.sign(jnp.fft.fftfreq(n))[:, None]
        hilbert = jnp.real(jnp.fft.ifft(-1j * sgn * jnp.fft.fft(A, axis=0), axis=0))
        return jnp.cos(cep_shift) * A + jnp.sin(cep_shift) * hilbert

    def vector_potential(self, t, cep_shift=0.0):
        """Cubic-Hermite interpolation of ``A``; zero outside the data window.

        A non-zero ``cep_shift`` rotates the carrier phase of the samples
        (see ``_shifted_samples``).  For a pulse only a few cycles long the
        result differs slightly from shifting a closed-form carrier under a
        fixed envelope, because the two definitions of CEP differ there.
        """
        samples = self._shifted_samples(cep_shift)
        s = (t - self.t0 - self.t_start) / self.dt_sample
        n = self.n_samples
        i = jnp.floor(s).astype(jnp.int32)
        f = s - i

        def at(k):
            return samples[jnp.clip(k, 0, n - 1)]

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
        return (
            self.t_start + t0,
            self.t_start + (self.n_samples - 1) * self.dt_sample + t0,
        )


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

    def __init__(self, A, E, intA, intAA, intEE, basis=None):
        self.A, self.E, self.intA, self.intAA, self.intEE = A, E, intA, intAA, intEE
        self.basis = basis

    def tree_flatten(self):
        return (self.A, self.E, self.intA, self.intAA, self.intEE, self.basis), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (
            obj.A,
            obj.E,
            obj.intA,
            obj.intAA,
            obj.intEE,
            obj.basis,
        ) = children
        return obj

    @property
    def n_pol(self) -> int:
        return int(self.A.shape[-1])


def _cumulative_detrended(y: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """Cumulative integral with the mean removed before accumulation.

    Why this matters: ``int A_i A_j dt`` has a positive-definite diagonal, so it
    grows monotonically and a plain cumulative sum accumulates round-off in one
    direction.  Measured against the v1 analytic ``cos8`` integrals, that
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

The cumulative Simpson error of the field integrals falls as ``refine**-4``,
while the cost grows only linearly in ``refine`` and is paid once per pulse,
not in the ``(n_T, n_t)`` kernel.  A modest refinement therefore makes the
quadrature of the fields a negligible error source next to the ``dT``
discretisation of the kernel, which is what the grid is sized for.
"""


def precompute_fields(pulse, grid: Grid, refine: int = DEFAULT_REFINE) -> PulseFields:
    """Evaluate every field quantity a kernel can need, on the dense grid.

    ``E`` is ``-dA/dt`` from ``jax.jacfwd`` of the vector potential, exact to
    machine precision.  The cumulative integrals use mean-detrended cumulative
    Simpson quadrature, which is ``O(h^4)``.

    Args:
        pulse: Any object exposing ``vector_potential(t) -> (n_pol,)``.
        grid: Static grid; ``grid.n_pol`` must match the pulse.
        refine: Integrate on a grid ``refine`` times finer than ``grid.dT``,
            then subsample back.  Quadrature error falls as ``refine**-4`` at a
            cost linear in ``refine``, paid only in this once-per-pulse step,
            not in the ``(n_T, n_t)`` kernel.  Raise it for short wavelengths
            or coarse ``dT``.

    Returns:
        A :class:`PulseFields` pytree sampled on ``grid.t_dense``.

    Raises:
        ValueError: if ``pulse.n_pol != grid.n_pol`` or ``refine < 1``.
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
    """Jitted body of :func:`precompute_fields` (arguments already validated)."""
    t = jnp.asarray(grid.t_dense)

    A = jax.vmap(pulse.vector_potential)(t)  # (n_dense, n_pol)
    E = -jax.vmap(jax.jacfwd(pulse.vector_potential))(t)  # (n_dense, n_pol)

    if refine == 1:
        t_int, A_int, E_int = t, A, E
    else:
        n_fine = (grid.n_dense - 1) * refine + 1
        t_int = jnp.asarray((jnp.arange(n_fine) - grid.N * refine) * (grid.dT / refine))
        A_int = jax.vmap(pulse.vector_potential)(t_int)
        E_int = -jax.vmap(jax.jacfwd(pulse.vector_potential))(t_int)

    intA = _cumulative_detrended(A_int, t_int)[::refine]
    intAA = _cumulative_detrended(A_int[:, :, None] * A_int[:, None, :], t_int)[
        ::refine
    ]
    intEE = _cumulative_detrended(E_int[:, :, None] * E_int[:, None, :], t_int)[
        ::refine
    ]

    basis = jnp.asarray(pulse_basis(pulse), dtype=jnp.float64)
    return PulseFields(A=A, E=E, intA=intA, intAA=intAA, intEE=intEE, basis=basis)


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


def contract_medium(fields: PulseFields, inv_mass, alpha=None) -> ContractedFields:
    """Fold the effective-mass and polarisability tensors into the dense arrays.

    If ``inv_mass`` or ``alpha`` is supplied as a full ``(3, 3)`` crystal tensor
    while ``fields.n_pol`` is ``1`` or ``2``, it is projected into the pulse frame
    as :math:`B^T T B` with ``B = fields.basis`` (see :func:`project_tensor`), so a
    pulse along e.g. ``[1, 1, 1]`` sees the correct directional mass.  For
    ``n_pol == 3`` the shape cannot tell the two frames apart, so a ``(3, 3)``
    tensor is taken as already in the pulse frame.  A 3-component pulse built
    by :class:`SumOfPulses` can have a rotated frame, so project a crystal
    tensor first with :func:`project_tensor` (``observables.prepare`` and the
    kernel's own medium contraction already do this).  Supports both single
    fields and batched fields with a leading batch dimension.

    Args:
        fields: Output of :func:`precompute_fields` or :func:`~gasfir.observables.prepare_batch`.
        inv_mass: Inverse effective-mass tensor ``(n_pol, n_pol)`` (or ``(3, 3)``).
            For an isotropic medium this is ``I / m_eff``.
        alpha: Stark polarisability tensor ``(n_pol, n_pol)`` (or ``(3, 3)``),
            already divided by ``m_eff`` to match the v1
            ``alphaPol * E2diff / 2 / m_eff``. Defaults to zero tensor if ``None``.

    Returns:
        :class:`ContractedFields`, ready for the kernel.
    """
    n = fields.n_pol
    inv_mass_n = jnp.asarray(inv_mass, dtype=jnp.float64)
    if alpha is None:
        alpha_n = jnp.zeros_like(inv_mass_n)
    else:
        alpha_n = jnp.asarray(alpha, dtype=jnp.float64)
    if n != 3:
        inv_mass_n = _project_crystal_tensor(inv_mass_n, n, fields.basis)
        alpha_n = _project_crystal_tensor(alpha_n, n, fields.basis)
    intA2_eff = jnp.einsum("...ij,...kij->...k", inv_mass_n, fields.intAA)
    intE2_eff = jnp.einsum("...ij,...kij->...k", alpha_n, fields.intEE)
    batch_dims = fields.intAA.shape[:-3]
    if batch_dims:
        inv_mass_n = jnp.broadcast_to(inv_mass_n, batch_dims + (n, n))
    return ContractedFields(
        A=fields.A,
        E=fields.E,
        intA=fields.intA,
        intA2_eff=intA2_eff,
        intE2_eff=intE2_eff,
        inv_mass=inv_mass_n,
    )


def _project_crystal_tensor(mat: jnp.ndarray, n_pol: int, basis) -> jnp.ndarray:
    """Project a ``(3, 3)`` tensor with a (possibly batched) ``(..., 3, n_pol)`` basis."""
    if mat.shape != (3, 3):
        return mat
    if basis is None:
        return mat[:n_pol, :n_pol]
    B = jnp.asarray(basis, dtype=jnp.float64)
    return jnp.einsum("...ai,ab,...bj->...ij", B, mat, B)


def _project_tensor_for_basis(mat: jnp.ndarray, n_pol: int, basis) -> jnp.ndarray:
    """Project a ``(3, 3)`` crystal tensor into ``basis`` or keep an ``(n_pol, n_pol)`` matrix."""
    if mat.shape == (3, 3):
        if basis is not None:
            Bj = jnp.asarray(basis, dtype=jnp.float64)
            return Bj.T @ mat @ Bj
        return mat[:n_pol, :n_pol]
    return mat


def isotropic_tensors(n_pol: int, m_eff=1.0, alpha_pol=0.0, basis=None):
    """Build ``(inv_mass, alpha)`` in the pulse frame for scalar, vector, or matrix inputs.

    ``m_eff`` and ``alpha_pol`` may each be a scalar float, a 1-D diagonal
    ``(3,)`` / ``(n_pol,)``, or a 2-D ``(3, 3)`` / ``(n_pol, n_pol)`` matrix.
    Full ``(3, 3)`` crystal tensors are projected into ``basis`` when given.
    """
    m_arr = jnp.asarray(m_eff, dtype=jnp.float64)
    if m_arr.ndim == 0:
        inv_mass = jnp.eye(n_pol, dtype=jnp.float64) / m_arr
    elif m_arr.ndim == 1:
        inv_mass = _project_tensor_for_basis(jnp.diag(1.0 / m_arr), n_pol, basis)
    elif m_arr.ndim == 2:
        inv_mass = _project_tensor_for_basis(jnp.linalg.inv(m_arr), n_pol, basis)
    else:
        raise ValueError(f"m_eff must be scalar, 1-D, or 2-D; got shape {m_arr.shape}")

    a_arr = jnp.asarray(alpha_pol, dtype=jnp.float64)
    if a_arr.ndim == 0:
        alpha = a_arr * inv_mass
    elif a_arr.ndim == 1:
        alpha_proj = _project_tensor_for_basis(jnp.diag(a_arr), n_pol, basis)
        alpha = 0.5 * (inv_mass @ alpha_proj + alpha_proj @ inv_mass)
    elif a_arr.ndim == 2:
        alpha_proj = _project_tensor_for_basis(a_arr, n_pol, basis)
        alpha = 0.5 * (inv_mass @ alpha_proj + alpha_proj @ inv_mass)
    else:
        raise ValueError(
            f"alpha_pol must be scalar, 1-D, or 2-D; got shape {a_arr.shape}"
        )
    return inv_mass, alpha


# --------------------------------------------------------------------------
# Crystallographic / Cartesian polarization helpers & convenience constructors
# --------------------------------------------------------------------------


def _resolve_cell(cell):
    """Coerce a ``Cell``, ``ParameterSet``, or medium name ``str`` to ``Cell | None``."""
    if cell is None:
        return None
    from .normalization import Cell

    if isinstance(cell, Cell):
        return cell
    if hasattr(cell, "cell"):
        return cell.cell
    if isinstance(cell, str):
        from .parameter_sets import get_parameters

        return get_parameters(cell).cell
    raise TypeError(
        f"Expected Cell, ParameterSet, medium name str, or None; got {type(cell)!r}"
    )


def _direction_to_unit_3d(uvw, cell=None) -> np.ndarray:
    """Convert a 1-, 2-, or 3-component direction ``[u, v, w]`` to a 3-D unit Cartesian vector."""
    resolved_cell = _resolve_cell(cell)
    if resolved_cell is not None:
        return np.asarray(resolved_cell.direction_to_cartesian(uvw), dtype=np.float64)
    raw = np.atleast_1d(np.asarray(uvw, dtype=np.float64))
    if raw.ndim != 1 or not (1 <= raw.shape[0] <= 3):
        raise ValueError(
            f"polarization direction must be 1-D of length 1..3; got {raw.shape}"
        )
    vec = np.zeros(3, dtype=np.float64)
    vec[: raw.shape[0]] = raw
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("polarization direction vector must be non-zero")
    return vec / norm


# The overloads tell the type checker how many values come back: two by
# default, three with return_basis=True.
@overload
def resolve_polarization(
    polarization=...,
    *,
    ellipticity=...,
    angle_deg: float = ...,
    minor_axis=...,
    cell=...,
    n_pol: int | None = ...,
    return_basis: Literal[False] = ...,
) -> tuple[jnp.ndarray, jnp.ndarray]: ...


@overload
def resolve_polarization(
    polarization=...,
    *,
    ellipticity=...,
    angle_deg: float = ...,
    minor_axis=...,
    cell=...,
    n_pol: int | None = ...,
    return_basis: Literal[True],
) -> tuple[jnp.ndarray, jnp.ndarray, np.ndarray]: ...


def resolve_polarization(
    polarization=None,
    *,
    ellipticity=0.0,
    angle_deg: float = 0.0,
    minor_axis=None,
    cell=None,
    n_pol: int | None = None,
    return_basis: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray] | tuple[jnp.ndarray, jnp.ndarray, np.ndarray]:
    """Resolve major and minor polarization vectors and basis in the minimal active dimension.

    Linear pulses along any direction ``[u, v, w]`` are represented as 1-D scalar
    fields along their direction vector, compiling to the fastest scalar kernel
    while retaining exact crystal coordinate tensor projection.
    Elliptical and circular pulses are represented as 2-D fields in their
    polarization plane.

    Directions are specified in crystallographic Miller notation ``[u, v, w]``
    (e.g. ``[1, 0, 0]``, ``[0, 1, 0]``, ``[1, 1, 0]``, ``[1, 1, 1]``).  For
    atoms or cubic crystals (``cell=None``), these coincide with standard
    Cartesian axes; when ``cell`` is given, ``[u, v, w]`` is transformed by the
    crystal's lattice matrix :attr:`~gasfir.normalization.Cell.lattice_matrix`
    into the orthonormal crystal Cartesian frame.

    ``angle_deg`` rotates the default ``x`` major axis in the ``xy`` plane and is
    used only when ``polarization`` is ``None``.  With an explicit ``n_pol`` the
    vectors are given in the first ``n_pol`` Cartesian axes: components outside
    them are dropped without renormalising, so the direction should lie in
    those axes.  Without ``n_pol`` the returned vectors are unit vectors in the
    reduced frame and ``basis`` maps them back to 3-D.

    Returns:
        Tuple ``(e_major, e_minor)`` of 1-D JAX arrays, or ``(e_major, e_minor, basis)``
        if ``return_basis=True``.
    """
    if polarization is None and abs(angle_deg) > 1e-12:
        th = np.deg2rad(angle_deg)
        e1_3d = np.array([np.cos(th), np.sin(th), 0.0], dtype=np.float64)
    else:
        e1_3d = _direction_to_unit_3d(
            [1.0, 0.0, 0.0] if polarization is None else polarization, cell=cell
        )

    is_zero_ellip = isinstance(ellipticity, (int, float)) and float(ellipticity) == 0.0
    if not is_zero_ellip or minor_axis is not None:
        if minor_axis is not None:
            d2 = _direction_to_unit_3d(minor_axis, cell=cell)
        elif polarization is None and abs(angle_deg) > 1e-12:
            th = np.deg2rad(angle_deg)
            d2 = np.array([-np.sin(th), np.cos(th), 0.0], dtype=np.float64)
        else:
            minor_dir = (
                [0.0, 1.0, 0.0]
                if (abs(e1_3d[0]) > 1e-6 or abs(e1_3d[2]) > 1e-6)
                else [1.0, 0.0, 0.0]
            )
            d2 = _direction_to_unit_3d(minor_dir, cell=cell)
        v2 = d2 - np.dot(d2, e1_3d) * e1_3d
        norm2 = float(np.linalg.norm(v2))
        if norm2 <= 1e-12:
            raise ValueError("minor_axis must not be parallel to polarization")
        e2_3d = v2 / norm2
    else:
        e2_3d = np.zeros(3, dtype=np.float64)

    if n_pol is not None:
        req = int(n_pol)
        if req not in (1, 2, 3):
            raise ValueError(f"n_pol must be 1, 2, or 3; got {n_pol}")
        if not is_zero_ellip and req < 2:
            raise ValueError("ellipticity requires n_pol >= 2")
        eff_dim = req
        e_major = jnp.asarray(e1_3d[:eff_dim], dtype=jnp.float64)
        e_minor = jnp.asarray(e2_3d[:eff_dim], dtype=jnp.float64)
        basis = np.eye(3, dtype=np.float64)[:, :eff_dim]
    else:
        if is_zero_ellip and minor_axis is None:
            eff_dim = 1
            e_major = jnp.asarray([1.0], dtype=jnp.float64)
            e_minor = jnp.asarray([0.0], dtype=jnp.float64)
            basis = e1_3d[:, None]
        else:
            eff_dim = 2
            e_major = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
            e_minor = jnp.asarray([0.0, 1.0], dtype=jnp.float64)
            basis = np.column_stack([e1_3d, e2_3d])

    if return_basis:
        return e_major, e_minor, basis
    return e_major, e_minor


def _tau_from_fwhm(fwhm_au, N: int):
    """Envelope half-width from the intensity FWHM, matching v1."""
    return jnp.pi * fwhm_au / (4.0 * jnp.arccos(2.0 ** (-1.0 / (2 * N))))


def create_pulse(
    wavelength_nm,
    intensity_Wcm2,
    cep,
    fwhm_cycles,
    N: int = 8,
    t0=0.0,
    n_pol: int | None = None,
    ellipticity=0.0,
    *,
    angle_deg: float = 0.0,
    polarization=None,
    minor_axis=None,
    cell=None,
):
    """Build a :class:`CosNPulse` from experimental quantities.

    Args:
        wavelength_nm: Central wavelength (nm).
        intensity_Wcm2: Peak intensity (W/cm^2).
        cep: Carrier-envelope phase (rad).
        fwhm_cycles: Intensity FWHM in optical cycles.
        N: Envelope power (static).
        t0: Pulse centre (a.u.).
        n_pol: Optional explicit number of polarization components (1, 2, or 3).
            When ``None`` (default), linear pulses automatically use ``1`` (scalar
            kernel) along their direction vector, and elliptical pulses use ``2``.
        ellipticity: Minor/major amplitude ratio.  ``0`` = linear, ``1`` = circular.
        angle_deg: Rotation of the major axis from ``x`` in the ``xy`` plane, in
            degrees.  Used only when ``polarization`` is ``None``.
        polarization: Crystallographic or Cartesian major-axis direction
            ``[u, v, w]`` (default ``[1, 0, 0]``).
        minor_axis: Optional second direction ``[u2, v2, w2]`` defining the
            polarization plane when ``ellipticity != 0`` (default ``[0, 1, 0]``,
            orthogonalised against ``polarization``).
        cell: Optional :class:`~gasfir.normalization.Cell`,
            :class:`~gasfir.parameter_sets.ParameterSet`, or medium name string
            for non-cubic crystal directions.

    Returns:
        A :class:`CosNPulse`.
    """
    e_major, e_minor, basis = resolve_polarization(
        polarization,
        ellipticity=ellipticity,
        angle_deg=angle_deg,
        minor_axis=minor_axis,
        cell=cell,
        n_pol=n_pol,
        return_basis=True,
    )

    w0 = AtomicUnits.wavelength_nm_to_omega_au(wavelength_nm)
    a0 = AtomicUnits.intensity_Wcm2_to_field_au(intensity_Wcm2) / w0
    fwhm_au = optical_cycles_to_au(fwhm_cycles, wavelength_nm)
    tau = _tau_from_fwhm(fwhm_au, N)

    A0 = a0 * e_major
    B0 = (a0 * ellipticity) * e_minor

    return CosNPulse(A0=A0, B0=B0, w0=w0, tau=tau, cep=cep, t0=t0, N=N, basis=basis)


def create_flattop_pulse(
    wavelength_nm,
    intensity_Wcm2,
    cep,
    rise_fall_cycles: float = 1.0,
    flat_cycles: float = 4.0,
    t0=0.0,
    n_pol: int | None = None,
    ellipticity=0.0,
    *,
    angle_deg: float = 0.0,
    polarization=None,
    minor_axis=None,
    cell=None,
) -> FlatTopPulse:
    """Build a :class:`FlatTopPulse` from experimental quantities in optical cycles."""
    e_major, e_minor, basis = resolve_polarization(
        polarization,
        ellipticity=ellipticity,
        angle_deg=angle_deg,
        minor_axis=minor_axis,
        cell=cell,
        n_pol=n_pol,
        return_basis=True,
    )

    w0 = AtomicUnits.wavelength_nm_to_omega_au(wavelength_nm)
    a0 = AtomicUnits.intensity_Wcm2_to_field_au(intensity_Wcm2) / w0
    rise_au = optical_cycles_to_au(rise_fall_cycles, wavelength_nm)
    flat_au = optical_cycles_to_au(flat_cycles, wavelength_nm)

    A0 = a0 * e_major
    B0 = (a0 * ellipticity) * e_minor

    return FlatTopPulse(
        A0=A0,
        B0=B0,
        w0=w0,
        rise_fall_time=rise_au,
        flat_time=flat_au,
        cep=cep,
        t0=t0,
        basis=basis,
    )


def create_elliptical_pulse(
    wavelength_nm: float,
    intensity_Wcm2: float,
    cep: float = 0.0,
    fwhm_cycles: float = 2.0,
    ellipticity: float = 0.0,
    *,
    angle_deg: float = 0.0,
    polarization=None,
    minor_axis=None,
    cell=None,
    t0: float = 0.0,
    N: int = 8,
) -> CosNPulse:
    """Build an elliptical (or circular) pulse with cos^N envelope.

    Args:
        wavelength_nm: Central wavelength (nm).
        intensity_Wcm2: Peak intensity (W/cm^2) along the major axis.
        cep: Carrier-envelope phase (rad).
        fwhm_cycles: Intensity FWHM in optical cycles.
        ellipticity: Ratio of minor to major field amplitude (0 = linear, 1 = circular).
        angle_deg: Rotation of the ellipse major axis from ``x`` in the ``xy``
            plane, in degrees (default 0.0).  Used only when ``polarization`` is
            ``None``.
        polarization: Crystallographic or Cartesian major-axis direction ``[u, v, w]``.
        minor_axis: Crystallographic or Cartesian minor-axis direction ``[u2, v2, w2]``.
        cell: Optional crystal Cell or medium name for crystallographic axes.
        t0: Pulse centre (a.u.).
        N: Envelope power (static).

    Returns:
        A 2-D :class:`CosNPulse` (or 1-D if ``ellipticity == 0.0``).
    """
    return create_pulse(
        wavelength_nm=wavelength_nm,
        intensity_Wcm2=intensity_Wcm2,
        cep=cep,
        fwhm_cycles=fwhm_cycles,
        N=N,
        t0=t0,
        ellipticity=ellipticity,
        angle_deg=angle_deg,
        polarization=polarization,
        minor_axis=minor_axis,
        cell=cell,
    )


def create_circular_pulse(
    wavelength_nm: float,
    intensity_Wcm2: float,
    cep: float = 0.0,
    fwhm_cycles: float = 2.0,
    *,
    handedness: str = "right",
    polarization=None,
    minor_axis=None,
    cell=None,
    t0: float = 0.0,
    N: int = 8,
) -> CosNPulse:
    """Build a circularly polarized pulse with cos^N envelope.

    Args:
        wavelength_nm: Central wavelength (nm).
        intensity_Wcm2: Peak intensity (W/cm^2).
        cep: Carrier-envelope phase (rad).
        fwhm_cycles: Intensity FWHM in optical cycles.
        handedness: ``"right"`` (default, ellipticity = +1.0) or ``"left"`` (ellipticity = -1.0).
        polarization: Optional major axis direction ``[u, v, w]`` (default ``[1, 0, 0]``).
        minor_axis: Optional minor axis direction ``[u2, v2, w2]`` (default ``[0, 1, 0]``).
        cell: Optional crystal Cell or medium name.
        t0: Pulse centre (a.u.).
        N: Envelope power (static).

    Returns:
        A 2-D :class:`CosNPulse` with circular polarization.
    """
    sign = -1.0 if str(handedness).lower() in ("left", "l", "lh", "lcp") else 1.0
    return create_pulse(
        wavelength_nm=wavelength_nm,
        intensity_Wcm2=intensity_Wcm2,
        cep=cep,
        fwhm_cycles=fwhm_cycles,
        N=N,
        t0=t0,
        ellipticity=sign,
        polarization=polarization,
        minor_axis=minor_axis,
        cell=cell,
    )


# --------------------------------------------------------------------------
# Pump--Probe, TIPTOE, and NPS
# --------------------------------------------------------------------------


def _resolve_eg_au(E_g=None, params=None) -> float:
    """Extract bandgap / ionization potential in a.u. from ``E_g`` or ``params``."""
    if E_g is not None:
        if isinstance(E_g, str):
            from .atomic_data import get_ionization_potential

            val = get_ionization_potential(E_g, unit="au")
            if val is None:
                raise KeyError(f"Unknown element or target {E_g!r}")
            return float(val)
        return float(E_g)
    if params is not None:
        if hasattr(params, "E_g"):
            return float(params.E_g)
        if isinstance(params, dict) and "E_g" in params:
            return float(params["E_g"])
    return 0.0


def _ensure_kernel_params(params):
    """Coerce ``KernelParams``, ``ParameterSet``, ``dict`` or a medium name ``str``.

    The pump--probe methods share :func:`gasfir.observables._resolve_params`
    rather than keeping their own copy.  An earlier copy here lacked the
    medium-name branch, so ``tiptoe.signal("H_diabatic", delays)`` -- the call
    the README and user guide show -- raised ``TypeError``.
    """
    from .observables import _resolve_params

    return _resolve_params(params)


#: Extra time, in a.u., added on each side of the pump's interval to form the
#: weak-probe (``fast``) window of :meth:`PumpProbe.time_window`.
PUMP_PROBE_MARGIN_AU = 20.0


@dataclass(frozen=True)
class PumpProbeBatch:
    """Precomputed pump--probe delay scan ready for fast kernel evaluation.

    Attributes:
        delays: 1-D NumPy array of pump--probe delays in a.u., shape ``(n_delays,)``.
        grid: Static :class:`~gasfir.grids.Grid` shared across the scan.
        pump_fields: :class:`PulseFields` for the pump alone on ``grid``.
        fields_batch: Batched :class:`PulseFields` with leading axis ``n_delays``.
        mode: ``"general"``, ``"tiptoe"``, or ``"nps"``.
        direction: ``"collinear"`` or ``"orthogonal"``.
    """

    delays: np.ndarray
    grid: Grid
    pump_fields: PulseFields
    fields_batch: PulseFields
    mode: str = "general"
    direction: str = "collinear"


class PumpProbe:
    r"""General two-pulse pump--probe setup with precomputation and TIPTOE/NPS support.

    Combines a fixed ``pump`` pulse with a time-delayed ``probe`` pulse,
    supports both ``"collinear"`` (same polarization) and ``"orthogonal"``
    (perpendicular 2-D polarization) geometries, precomputes the delay scan
    onto a shared :class:`~gasfir.grids.Grid` in vectorised, memory-budgeted
    batches (see :meth:`precompute`), and evaluates:

    * **Total ionization probability** :math:`P(\tau)` across all delays.
    * **TIPTOE signal** (``mode="tiptoe"``, collinear):
      :math:`S_{\mathrm{TIPTOE}}(\tau) = P(\text{pump} + \text{probe}(\tau)) - P(\text{pump})`.
    * **NPS drift current** (``mode="nps"``, orthogonal):

      .. math::
          J_i(\tau) = \int_{-\infty}^{\infty} \Gamma(t_b; \tau)\,
              \sum_j (M^{-1})_{ij}\, A_j(t_b; \tau)\, \mathrm{d}t_b,

      where :math:`(M^{-1})_{ij}` defaults to the isotropic inverse effective
      mass :math:`\delta_{ij} / m_{\mathrm{eff}}` from ``params`` or accepts a
      general :math:`(n_{\mathrm{pol}}, n_{\mathrm{pol}})` inverse mass tensor.

    Args:
        pump: Fixed pump pulse.
        probe: Probe pulse to be delayed by :math:`\tau`.
        mode: ``"general"`` (default), ``"tiptoe"``, or ``"nps"``.
        direction: ``"collinear"`` or ``"orthogonal"`` (alias
            ``"perpendicular"``).  Defaults to ``"orthogonal"`` when
            ``mode="nps"`` and ``"collinear"`` otherwise.
        fast: Space the default delay grid by the probe frequency alone
            instead of the fastest of pump, probe and band gap; see
            :meth:`return_delay_array`.  Defaults to ``True`` for
            ``"tiptoe"`` and ``"nps"``, which assume a weak probe, and to
            ``False`` for ``"general"``.
    """

    def __init__(
        self,
        pump,
        probe,
        *,
        mode: str = "general",
        direction: Optional[str] = None,
        fast: Optional[bool] = None,
    ) -> None:
        mode_norm = mode.strip().lower()
        if mode_norm not in ("general", "tiptoe", "nps"):
            raise ValueError(
                f"mode must be 'general', 'tiptoe', or 'nps'; got {mode!r}"
            )
        if direction is None:
            dir_norm = "orthogonal" if mode_norm == "nps" else "collinear"
        else:
            dir_norm = direction.strip().lower()
            if dir_norm == "perpendicular":
                dir_norm = "orthogonal"
        if dir_norm not in ("collinear", "orthogonal"):
            raise ValueError(
                f"direction must be 'collinear' or 'orthogonal'; got {direction!r}"
            )

        self.pump = pump
        self.probe = probe
        self.mode = mode_norm
        self.direction = dir_norm
        self.fast = (mode_norm in ("tiptoe", "nps")) if fast is None else bool(fast)

        if dir_norm == "orthogonal":
            if pump.n_pol == 1 and probe.n_pol == 1:
                self.pump_polarized = PolarizedPulse(pump, [1.0, 0.0])
                self.probe_polarized = PolarizedPulse(probe, [0.0, 1.0])
            elif max(pump.n_pol, probe.n_pol) >= 2:
                self.pump_polarized = pump
                self.probe_polarized = probe
            else:
                raise ValueError(
                    f"Cannot form orthogonal PumpProbe from pump (n_pol={pump.n_pol}) "
                    f"and probe (n_pol={probe.n_pol})"
                )
        else:
            self.pump_polarized = pump
            self.probe_polarized = probe

    @property
    def n_pol(self) -> int:
        return max(int(self.pump_polarized.n_pol), int(self.probe_polarized.n_pol))

    def at_delay(self, delay: float, cep_shift: float = 0.0) -> SumOfPulses:
        """Return a :class:`SumOfPulses` with the probe delayed by ``delay`` a.u."""
        return SumOfPulses(
            [self.pump_polarized, self.probe_polarized],
            delays=[0.0, delay],
            cep_shifts=[0.0, cep_shift],
        )

    def return_delay_array(
        self,
        delay_min: float | None = None,
        delay_max: float | None = None,
        oversample: Optional[float] = None,
        *,
        E_g: float | str | None = None,
        params=None,
        fast: Optional[bool] = None,
    ) -> np.ndarray:
        r"""Evenly spaced delays covering the pump--probe overlap.

        The delay step is :math:`\Delta\tau = T_0 / \text{oversample}`, where
        :math:`T_0 = 2\pi / \omega_{\max}` (``oversample=2`` is the Nyquist
        rate of :math:`\omega_{\max}`).  Which frequency sets
        :math:`\omega_{\max}` depends on ``fast``:

        * ``fast=True``: :math:`\omega_{\max} = \omega_{\mathrm{probe}}`.  With
          a weak probe, the TIPTOE yield and the NPS drift current respond
          linearly to the probe field, so as functions of the delay they
          contain the probe's frequencies, plus a weak second harmonic from
          the next, quadratic term (relative amplitude about the ratio of
          probe to pump field).  The default ``oversample=6`` puts the
          Nyquist frequency at three times the probe carrier, above that
          harmonic; at ``oversample=4`` it would sit exactly on it.
          ``E_g`` and ``params`` are not used.
        * ``fast=False``: :math:`\omega_{\max} = \max(\omega_{\mathrm{pump}},
          \omega_{\mathrm{probe}}, E_g)`.  Use this when the probe is strong
          enough to respond nonlinearly, or to resolve the total
          probability in ``"general"`` mode.  :math:`E_g` is usually the
          largest, so this grid is several times denser.

        Args:
            delay_min: Start of the delay range in a.u. (default: ``-1.5`` times
                the touching distance of pump and probe).
            delay_max: End of the delay range in a.u. (default: ``+1.5`` times
                the touching distance).
            oversample: Samples per period :math:`T_0`.  Default 6 with
                ``fast``, 4 without (twice the Nyquist rate of
                :math:`\omega_{\max}`).
            E_g: Material bandgap / ionization potential in a.u. (or an element /
                parameter-set name such as ``"Ar"`` or ``"SiO2_Ulmic"``).
            params: Optional :class:`~gasfir.kernel.KernelParams` or
                :class:`~gasfir.parameter_sets.ParameterSet` from which ``E_g``
                is read if ``E_g`` is not passed directly.
            fast: Override ``self.fast`` for this call.
        """
        use_fast = self.fast if fast is None else bool(fast)
        w_probe = float(self.probe.get_w0())
        if use_fast:
            w_max = w_probe
        else:
            w_pump = float(self.pump.get_w0())
            eg_au = _resolve_eg_au(E_g=E_g, params=params)
            w_max = max(w_pump, w_probe, eg_au)

        if oversample is None:
            oversample = 6 if use_fast else 4
        t0_period = 2.0 * np.pi / w_max
        dt_step = t0_period / float(oversample)

        if delay_min is None or delay_max is None:
            p_min, p_max = self.pump.time_interval()
            r_min, r_max = self.probe.time_interval()
            pump_half = 0.5 * (p_max - p_min)
            probe_half = 0.5 * (r_max - r_min)
            half_range = 1.5 * (pump_half + probe_half)
            if delay_min is None:
                delay_min = -half_range
            if delay_max is None:
                delay_max = +half_range

        n_steps = int(np.ceil((delay_max - delay_min) / dt_step)) + 1
        return np.linspace(float(delay_min), float(delay_max), max(2, n_steps))

    def time_window(
        self, delays: Sequence[float] | np.ndarray, *, fast: Optional[bool] = None
    ) -> tuple[float, float]:
        r"""Window of ionization moments, ``(t_min, t_max)`` in a.u., for a delay scan.

        Taken from the pulse durations (``time_interval()``) rather than a
        fixed multiple of them.  The excursion times then extend, for each
        ionization moment :math:`t`, as long as both :math:`t - T` and
        :math:`t + T` stay inside the window, which is where the fields end.

        * ``fast=True`` (weak probe, the default for ``TIPTOE`` and ``NPS``):
          the pump's own interval, widened by :data:`PUMP_PROBE_MARGIN_AU` on
          each side.  A weak probe ionizes nothing without the pump, so the
          part of the probe outside the pump does not change the signal, and
          the window need not follow the probe across the scan.
        * ``fast=False``: the union of the pump and the probe at every delay in
          ``delays``, i.e. the :class:`SumOfPulses` interval at the earliest
          and the latest delay.  A strong probe ionizes by itself, so the
          window has to contain it wherever it is.

        Args:
            delays: The delays of the scan, in a.u.
            fast: Override ``self.fast`` for this call.
        """
        use_fast = self.fast if fast is None else bool(fast)
        p_min, p_max = self.pump.time_interval()
        if use_fast:
            return (
                float(p_min) - PUMP_PROBE_MARGIN_AU,
                float(p_max) + PUMP_PROBE_MARGIN_AU,
            )
        d = np.asarray(delays, dtype=np.float64)
        r_min, r_max = self.probe.time_interval()
        return (
            float(min(p_min, d.min() + r_min)),
            float(max(p_max, d.max() + r_max)),
        )

    def precompute(
        self,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        grid: Optional[Grid] = None,
        E_g: float | str | None = None,
        params=None,
        dt: float = 2.0,
        dT: Optional[float] = None,
        refine: int = DEFAULT_REFINE,
        oversample: Optional[float] = None,
        chunk_size: int | str | None = "auto",
        fast: Optional[bool] = None,
    ) -> PumpProbeBatch:
        """Precompute the pump and all delayed pump+probe fields on a shared grid.

        Because :class:`SumOfPulses` treats ``delays`` as a differentiable
        pytree leaf, the Layer-1 precompute compiles once and is evaluated
        across the delay array in vectorised batches.

        Without an explicit ``grid``, the time window comes from the pulse
        durations, through :meth:`time_window`.

        The delay axis is **chunked against the machine's memory budget** by
        default: each delay carries the full refined dense-grid field pipeline,
        and vectorising a long delay scan (a fine ``oversample`` over a wide
        overlap window easily reaches thousands of delays) through that
        pipeline in a single call exhausts process memory.  That failure is
        the operating system killing the process, not a Python
        ``MemoryError`` that could be caught.  See
        :func:`gasfir.resources.plan_delay_chunk`.

        Args:
            chunk_size: Delays evaluated per vectorised batch.  ``"auto"``
                (default) sizes the chunk from the memory budget
                (``GASFIR_MEM_BUDGET`` / ``GASFIR_DELAY_CHUNK`` override);
                an ``int`` forces it; ``None`` evaluates all delays in one
                call (the pre-2.0 behaviour -- unsafe for long scans).
            fast: Override ``self.fast`` for this call: it picks the default
                delay grid when ``delays`` is ``None`` (see
                :meth:`return_delay_array`) and the time window when ``grid``
                is ``None`` (see :meth:`time_window`).
        """
        if delays is None:
            delays_arr = self.return_delay_array(
                oversample=oversample, E_g=E_g, params=params, fast=fast
            )
        else:
            delays_arr = np.asarray(delays, dtype=np.float64)

        if grid is None:
            dT_val = (
                float(dT)
                if dT is not None
                else dT_for_pulses([self.pump, self.probe], dt)
            )
            t_min, t_max = self.time_window(delays_arr, fast=fast)
            grid = Grid(
                t_min=t_min,
                t_max=t_max,
                dt=float(dt),
                dT=dT_val,
                n_pol=self.n_pol,
                exact_window=True,
            )
        elif grid.n_pol != self.n_pol:
            grid = grid.with_n_pol(self.n_pol)

        from .observables import _PaddedPulse

        pump_for_grid = (
            _PaddedPulse(self.pump_polarized, grid.n_pol)
            if self.pump_polarized.n_pol < grid.n_pol
            else self.pump_polarized
        )
        pump_fields = precompute_fields(pump_for_grid, grid, refine=refine)

        def _one_delay(tau):
            combined = SumOfPulses(
                [self.pump_polarized, self.probe_polarized],
                delays=jnp.stack([jnp.asarray(0.0, dtype=jnp.float64), tau]),
            )
            return _precompute_fields(combined, grid=grid, refine=int(refine))

        chunk: int | None
        if chunk_size == "auto":
            from .resources import plan_delay_chunk

            chunk = plan_delay_chunk(
                grid.n_dense, int(refine), grid.n_pol, len(delays_arr)
            )
        else:
            chunk = None if chunk_size is None else max(1, int(chunk_size))

        delays_dev = jnp.asarray(delays_arr, dtype=jnp.float64)
        if chunk is None or chunk >= len(delays_arr):
            fields_batch = jax.jit(jax.vmap(_one_delay))(delays_dev)
        else:
            fields_batch = jax.lax.map(_one_delay, delays_dev, batch_size=chunk)
        return PumpProbeBatch(
            delays=delays_arr,
            grid=grid,
            pump_fields=pump_fields,
            fields_batch=fields_batch,
            mode=self.mode,
            direction=self.direction,
        )

    def probabilities(
        self,
        params,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        batch: Optional[PumpProbeBatch] = None,
        chunk_size: int | str | None = "auto",
    ) -> jnp.ndarray:
        """Compute total ionization probability ``P(tau)`` across all delays.

        For a published solid this is the electron density :math:`n_e`; see
        :func:`~gasfir.observables.ionization_probability`.
        """
        from .observables import _is_solid, ionization_probability_batch

        n_e = _is_solid(params)
        kparams = _ensure_kernel_params(params)
        if batch is None:
            batch = self.precompute(delays, params=kparams)
        return ionization_probability_batch(
            batch.fields_batch,
            batch.grid,
            kparams,
            chunk_size=chunk_size,
            return_electron_density=n_e,
        )

    def tiptoe_signal(
        self,
        params,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        batch: Optional[PumpProbeBatch] = None,
        chunk_size: int | str | None = "auto",
    ) -> jnp.ndarray:
        """Compute the differential TIPTOE yield ``P(pump + probe(tau)) - P(pump)``.

        For a published solid ``P`` is the electron density :math:`n_e`; see
        :func:`~gasfir.observables.ionization_probability`.
        """
        from .observables import (
            _is_solid,
            ionization_probability,
            ionization_probability_batch,
        )

        n_e = _is_solid(params)
        kparams = _ensure_kernel_params(params)
        if batch is None:
            batch = self.precompute(delays, params=kparams)
        p_pump = ionization_probability(
            batch.pump_fields, batch.grid, kparams, return_electron_density=n_e
        )
        p_tot = ionization_probability_batch(
            batch.fields_batch,
            batch.grid,
            kparams,
            chunk_size=chunk_size,
            return_electron_density=n_e,
        )
        return p_tot - p_pump

    def drift_current(
        self,
        params,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        batch: Optional[PumpProbeBatch] = None,
        inv_mass: Optional[jnp.ndarray] = None,
        gate_only: bool = False,
    ) -> jnp.ndarray:
        r"""Compute the delay-dependent residual drift current :math:`\mathbf{J}(\tau)`.

        Evaluates:

        .. math::
            J_i(\tau) = \int_{-\infty}^{\infty} \Gamma(t_b; \tau)\,
                \sum_j (M^{-1})_{ij}\, A_j(t_b; \tau)\, \mathrm{d}t_b

        over the ionization-moment grid ``t_b = grid.t_grid``, returning an
        array of shape ``(n_delays, n_pol)`` in atomic units.

        Args:
            params: :class:`~gasfir.kernel.KernelParams`,
                :class:`~gasfir.parameter_sets.ParameterSet`, a ``dict``, or a
                stored medium name such as ``"SiO2_Ulmic"``.
            delays: Delay array in a.u. (ignored if ``batch`` is supplied).
            batch: Precomputed :class:`PumpProbeBatch`.
            inv_mass: Optional ``(n_pol, n_pol)`` inverse effective-mass tensor
                :math:`(M^{-1})_{ij}`.  Defaults to ``I / params.m_eff``.
            gate_only: If ``True``, use the impulsive pump-gate approximation
                :math:`\Gamma(t_b; \tau) \approx \Gamma_{\mathrm{pump}}(t_b)`,
                which requires only a single kernel evaluation for the pump.
        """
        from .observables import ionization_rate

        kparams = _ensure_kernel_params(params)
        if batch is None:
            batch = self.precompute(delays, params=kparams)

        grid = batch.grid
        tj = jnp.asarray(grid.tj_index)
        m_inv = (
            isotropic_tensors(
                self.n_pol,
                kparams.m_eff,
                kparams.alpha_pol,
                basis=getattr(batch.pump_fields, "basis", None),
            )[0]
            if inv_mass is None
            else jnp.asarray(inv_mass, dtype=jnp.float64)
        )

        t_tb = jnp.asarray(grid.t_grid)
        if gate_only:
            gamma_pump = ionization_rate(batch.pump_fields, grid, kparams)  # (n_t,)
            a_at_tb = batch.fields_batch.A[:, tj, :]  # (n_delays, n_t, n_pol)
            v_at_tb = jnp.einsum("ij,dtj->dti", m_inv, a_at_tb)
            integrand = gamma_pump[None, :, None] * v_at_tb
            return simpson(integrand, t_tb, axis=1)

        @jax.jit
        def _one_current(fields_d):
            gamma_tb = ionization_rate(fields_d, grid, kparams)  # (n_t,)
            a_tb = fields_d.A[tj, :]  # (n_t, n_pol)
            v_tb = jnp.einsum("ij,tj->ti", m_inv, a_tb)  # (n_t, n_pol)
            return simpson(gamma_tb[:, None] * v_tb, t_tb, axis=0)

        return jax.lax.map(_one_current, batch.fields_batch)

    def nps_signal(
        self,
        params,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        batch: Optional[PumpProbeBatch] = None,
        inv_mass: Optional[jnp.ndarray] = None,
        gate_only: bool = False,
    ) -> jnp.ndarray:
        """Probe-direction component of the NPS drift current, shape ``(n_delays,)``."""
        j_vec = self.drift_current(
            params,
            delays=delays,
            batch=batch,
            inv_mass=inv_mass,
            gate_only=gate_only,
        )
        probe_axis = 1 if self.n_pol >= 2 else 0
        return j_vec[:, probe_axis]

    def signal(
        self,
        params,
        delays: Optional[Sequence[float] | np.ndarray] = None,
        *,
        batch: Optional[PumpProbeBatch] = None,
        **kwargs,
    ) -> jnp.ndarray:
        """Compute the default observable for ``self.mode``."""
        if self.mode == "tiptoe":
            return self.tiptoe_signal(params, delays=delays, batch=batch, **kwargs)
        if self.mode == "nps":
            return self.nps_signal(params, delays=delays, batch=batch, **kwargs)
        return self.probabilities(params, delays=delays, batch=batch, **kwargs)


class TIPTOE(PumpProbe):
    """Collinear pump--probe wrapper configured for TIPTOE yield-modulation scans.

    ``fast=True`` (default) samples delays at the probe's rate alone; see
    :meth:`PumpProbe.return_delay_array`.
    """

    def __init__(
        self, pump, probe, *, direction: str = "collinear", fast: bool = True
    ) -> None:
        super().__init__(pump, probe, mode="tiptoe", direction=direction, fast=fast)


class NPS(PumpProbe):
    """Orthogonal pump--probe wrapper configured for NPS drift-current scans.

    ``fast=True`` (default) samples delays at the probe's rate alone; see
    :meth:`PumpProbe.return_delay_array`.
    """

    def __init__(
        self, pump, probe, *, direction: str = "orthogonal", fast: bool = True
    ) -> None:
        super().__init__(pump, probe, mode="nps", direction=direction, fast=fast)
