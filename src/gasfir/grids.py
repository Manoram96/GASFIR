"""Static grid geometry.

Everything here is static: plain Python and NumPy, never a JAX tracer.  JAX
fixes array shapes when it compiles a function, so the grid cannot depend on a
quantity being differentiated, such as the pulse duration.  To differentiate
with respect to the duration, pass a fixed :class:`Grid` that covers every
duration of interest.

Index convention (the same as v1)::

    tAr[k]  = (k - N) * dT              dense field grid, k = 0 .. 2N
    tj[j]   = N + nmin + j * n          index into tAr of the j-th ionization moment
    tp      = tj + Ti,  tm = tj - Ti    the two field-sampling points

``tp``/``tm`` routinely fall outside ``[0, 2N]``; those entries are masked, not
clipped-and-used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """Static time-grid geometry shared by a batch of pulses.

    Args:
        t_min: Start of the ionization-moment window (a.u.).
        t_max: End of the ionization-moment window (a.u.).
        dt: Spacing of the ionization-moment grid (a.u.).
        dT: Spacing of the excursion-time grid (a.u.).  ``dt`` must be an
            integer multiple of ``dT``.
        n_pol: Number of polarization components (1 = linear, 2 = in-plane,
            3 = full 3-D).  Static, so ``n_pol == 1`` compiles to scalar code.

    A single ``Grid`` must cover every pulse in a batch -- ``vmap`` requires
    identical shapes.  Use :meth:`covering` to build one from several pulses.
    """

    t_min: float
    t_max: float
    dt: float = 2.0
    dT: float = 0.25
    n_pol: int = 1
    exact_window: bool = False

    def __post_init__(self) -> None:
        ratio = self.dt / self.dT
        if abs(ratio - round(ratio)) > 1e-8:
            raise ValueError(
                f"dt must be an integer multiple of dT; got dt={self.dt}, "
                f"dT={self.dT} (ratio {ratio})"
            )
        if self.n_pol not in (1, 2, 3):
            raise ValueError(f"n_pol must be 1, 2 or 3; got {self.n_pol}")
        if self.t_max <= self.t_min:
            raise ValueError(f"need t_max > t_min; got {self.t_min}, {self.t_max}")

    # ------------------------------------------------------------------
    # derived integers (all static)
    # ------------------------------------------------------------------

    @property
    def a1_injection(self) -> float | int:
        """Half-width of the dense field grid, in a.u. (name kept from v1).

        With ``exact_window=False`` the half-width is truncated to an integer
        plus one, as in v1, so ``t_dense``/``t_grid``/``T_grid`` match the v1
        grids exactly.  With ``exact_window=True`` it is the pulse half-width
        itself, which is what a general (non fixed-cycle) pulse set needs.  The
        two differ only by a sub-``dt`` sliver where the envelope is already
        zero.
        """
        if self.exact_window:
            return float(max(abs(self.t_min), abs(self.t_max)))
        return int(max(abs(self.t_min), abs(self.t_max))) + 1

    @property
    def n(self) -> int:
        """Number of dT steps between consecutive ionization moments."""
        return int(round(self.dt / self.dT))

    @property
    def N(self) -> int:
        """Dense grid runs over indices 0 .. 2N, i.e. times -N*dT .. +N*dT."""
        if self.exact_window:
            return int(np.ceil(self.a1_injection / self.dT - 1e-9))
        return int(self.a1_injection // self.dT) + 1

    @property
    def n_dense(self) -> int:
        return 2 * self.N + 1

    @property
    def t_grid(self) -> np.ndarray:
        """Ionization moments (a.u.), shape ``(n_t,)``.

        In exact mode the moments are generated *from the integer lattice*
        (``(nmin + j*n) * dT``) rather than from ``t_min`` independently.  That
        is what lets ``dT`` be an arbitrary float: the kernel gathers fields at
        integer indices, so the only real requirement is that ``t_grid`` and
        those indices describe the same times.  Deriving one from the other
        makes that true by construction instead of by arithmetic luck.
        """
        if self.exact_window:
            start = int(round(self.t_min / self.dT))
            span = self.t_max - start * self.dT
            n_t = int(np.floor(span / self.dt + 1e-9)) + 1
            return (start + np.arange(n_t, dtype=np.int64) * self.n) * self.dT
        return np.arange(
            int(self.t_min), int(self.t_max) + self.dt, self.dt, dtype=np.float64
        )

    @property
    def T_grid(self) -> np.ndarray:
        """Excursion half-times T >= 0 (a.u.), shape ``(n_T,)``."""
        if self.exact_window:
            # Straight off the integer lattice.  ``arange(0, T_max+dT, dT)``
            # admits an extra point whenever ``T_max + dT`` rounds up, which
            # would make ``n_T`` depend on floating-point luck.
            return np.arange(self.N + 1, dtype=np.int64) * self.dT
        return np.arange(
            0.0, float(self.a1_injection) + self.dT, self.dT, dtype=np.float64
        )

    @property
    def t_dense(self) -> np.ndarray:
        """Dense field grid (a.u.), shape ``(n_dense,)``."""
        return np.arange(-self.N, self.N + 1, dtype=np.float64) * self.dT

    @property
    def nmin(self) -> int:
        if self.exact_window:
            return int(round(self.t_min / self.dT))
        # ``round``, not ``//``: floor on a float ratio is off by one whenever
        # the true quotient lands a hair below an integer.  dT = 1/3 gives
        # -340/dT = -1020.0000000000001 -> floor -1021, which silently shifts
        # every gathered field sample one dT away from where ``t_grid`` says
        # the ionization moment is.  Same fix already applied to ``Ti_index``.
        return int(round(self.t_grid[0] / self.dT))

    @property
    def n_t(self) -> int:
        return int(self.t_grid.size)

    @property
    def n_T(self) -> int:
        return int(self.T_grid.size)

    @property
    def Ti_index(self) -> np.ndarray:
        """Integer excursion offsets, shape ``(n_T,)``."""
        return np.round(self.T_grid / self.dT).astype(np.int64)

    @property
    def tj_index(self) -> np.ndarray:
        """Dense-grid index of each ionization moment, shape ``(n_t,)``."""
        return self.N + self.nmin + np.arange(self.n_t, dtype=np.int64) * self.n

    def indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(tp, tm, valid)``, each of shape ``(n_T, n_t)``.

        ``tp``/``tm`` are *clipped* into range so a gather can never read out of
        bounds; ``valid`` records where the unclipped index was legitimate.
        Always apply ``valid`` after gathering -- clipped values are garbage.
        """
        Ti = self.Ti_index[:, None]
        tj = self.tj_index[None, :]
        tp_raw = tj + Ti
        tm_raw = tj - Ti
        hi = self.n_dense - 1
        valid = (tp_raw >= 0) & (tp_raw <= hi) & (tm_raw >= 0) & (tm_raw <= hi)
        return np.clip(tp_raw, 0, hi), np.clip(tm_raw, 0, hi), valid

    # ------------------------------------------------------------------

    @classmethod
    def covering(
        cls,
        intervals,
        dt: float = 2.0,
        dT: float = 0.25,
        n_pol: int = 1,
        exact_window: bool = False,
    ) -> "Grid":
        """Build the smallest grid containing every ``(t_min, t_max)`` given.

        Batching with ``vmap`` requires one shared grid, so a heterogeneous
        pulse set must be widened to a common window.
        """
        intervals = list(intervals)
        if not intervals:
            raise ValueError("need at least one (t_min, t_max) interval")
        t_min = min(float(a) for a, _ in intervals)
        t_max = max(float(b) for _, b in intervals)
        return cls(
            t_min=t_min,
            t_max=t_max,
            dt=dt,
            dT=dT,
            n_pol=n_pol,
            exact_window=exact_window,
        )

    @classmethod
    def from_pulse(
        cls,
        pulse,
        dt: float = 2.0,
        dT: float | str = "auto",
        n_pol: int | None = None,
        exact_window: bool | None = None,
        dT_target: float = 1e-3,
    ) -> "Grid":
        """Build a Grid for a single pulse.

        Window bounds (t_min, t_max) and active polarization dimension
        (n_pol) are inferred directly from the pulse.
        """
        return grid_for_pulses(
            [pulse],
            dt=dt,
            dT=dT,
            n_pol=n_pol,
            exact_window=exact_window,
            dT_target=dT_target,
        )

    def with_n_pol(self, n_pol: int) -> "Grid":
        return Grid(self.t_min, self.t_max, self.dt, self.dT, n_pol, self.exact_window)


# ---------------------------------------------------------------------------
# Choosing dT from the pulse itself
# ---------------------------------------------------------------------------

#: ``dT_required = DT_LAW_A * lambda_eff**DT_LAW_B`` for 1e-3 relative accuracy,
#: fitted to a measured convergence ladder (six wavelengths over 200-1200 nm,
#: clean second-order convergence with p = 2.13 at every one).  Script:
#: ``benchmarks/probe_dT_wavelength_scaling.py``; results in
#: ``benchmarks/RESULTS_argon_step1.md``.
DT_LAW_A, DT_LAW_B = 0.0164, 0.409

#: Multiplies the law above.  The law sees only the pulse, but how fine ``dT``
#: must be also depends on the kernel parameters: a small ``a1`` makes the
#: integrand vary faster in ``T`` than the law assumes.  The kernel term
#: ``(a1 + iT) / (T^2 + a1^2)`` has a peak of half-width ``a1``, so resolving
#: it needs roughly ``dT <~ a1/4`` whatever the wavelength
#: (``benchmarks/RESULTS_argon_step1.md``, "a1 has a resolution floor").  An
#: under-resolved ``dT`` does not fail loudly: it shifts the fitted optimum.
#: The law is therefore halved, and :data:`DT_MAX` caps the result, because
#: the law grows with wavelength while the ``a1`` requirement does not.
DT_SAFETY = 0.5

#: Absolute ceiling on the automatic ``dT``.  The wavelength law, even halved,
#: allows ``dT`` above this for long-wavelength pulses, which is too coarse
#: once a fit of a solid explores ``a1`` below about 0.5.  The ceiling holds
#: every bucket to it; pass ``dT`` explicitly to go finer or coarser.
DT_MAX = 0.0625

#: Spectral-power percentile used as "the" wavelength.  Not the peak, not the
#: centroid, and not the spectral edge:
#:
#: * peak/centroid/p50 track the *red* component of a two-colour field and
#:   under-resolve the blue one by 1.2-1.4x (measured on 800 + 400 nm);
#: * the edge (~p99) over-corrects, mispredicting by 14% on narrowband pulses
#:   because it moves with cycle count while the requirement does not.
#:
#: p90 lands within 2% on a bimodal spectrum and is 3-8% *conservative* on
#: narrowband ones -- the safe direction, since under-resolving is a silent
#: correctness failure while over-resolving only costs time.  Measurements in
#: ``benchmarks/RESULTS_argon_step1.md``.
DT_SPECTRAL_PERCENTILE = 90.0


def spectral_wavelength_nm(
    pulse, percentile: float = DT_SPECTRAL_PERCENTILE, n_fft: int = 8192
) -> float:
    r"""Effective wavelength from the pulse's own spectrum, in nm.

    Computed from ``E(t) = -dA/dt`` by FFT, so it is defined for *any* pulse --
    measured data, a chirped waveform, a two-colour sum -- not only for a closed
    form with a nominal carrier.  That generality is the point: ``FWHM_OC`` and
    "the" wavelength do not exist for an arbitrary field.
    """
    import jax
    import jax.numpy as jnp

    from .units import AtomicUnits

    lo, hi = pulse.time_interval()
    t = np.linspace(float(lo), float(hi), int(n_fft))
    dt = t[1] - t[0]
    A = np.asarray(jax.vmap(pulse.vector_potential)(jnp.asarray(t)))
    w = 2.0 * np.pi * np.fft.rfftfreq(int(n_fft), d=dt)
    if A.ndim > 1:
        power = np.sum(np.abs(w[:, None] * np.fft.rfft(A, axis=0)) ** 2, axis=-1)
    else:
        power = np.abs(w * np.fft.rfft(A)) ** 2  # |E(w)|^2, since E = -dA/dt
    c = np.cumsum(power)
    if c[-1] <= 0:
        raise ValueError("pulse has no spectral power")
    w_p = float(np.interp(percentile / 100.0, c / c[-1], w))
    return float(AtomicUnits.wavelength_nm_to_omega_au(1.0) / w_p)


def dT_for_pulses(
    pulses, dt: float, target: float = 1e-3, percentile: float = DT_SPECTRAL_PERCENTILE
) -> float:
    r"""Largest ``dT`` meeting ``target`` for every pulse, given ``dt``.

    Keyed to the shortest effective wavelength in the batch, because that pulse
    sets the requirement.  Snapped down to the largest ``dt / m`` (integer
    ``m``) that does not exceed the target or :data:`DT_MAX` -- ``dt`` must be
    an integer multiple of ``dT`` -- so it can be handed straight to
    :class:`Grid`.

    Calling it once per wavelength bucket gives each bucket its own ``dT``,
    instead of one value fine enough for the bluest pulse of the whole data
    set (as in v1).  That only matters where the law, times
    :data:`DT_SAFETY`, comes out below :data:`DT_MAX`: at the default
    ``target`` this happens only below about 150 nm, so on an optical or
    infrared scan every bucket gets ``DT_MAX``.  A tighter ``target`` moves
    that crossover to longer wavelengths.

    A pulse whose spectrum cannot be read because it is being traced (built
    inside a function passed to ``jax.grad``) is skipped, so a batch of only
    such pulses gets :data:`DT_MAX`.  That is the same step as outside the
    trace for pulses above about 150 nm; for shorter wavelengths pass ``dT``
    explicitly when differentiating.

    Note:
        Pair this with ``exact_window=True``.  In the v1 integer-snapped
        mode only ``dT = dt/m`` with *even* ``m`` is safe: odd ``m`` leaves the
        integer-truncated ``t_min`` on a half-lattice point, ``nmin`` rounds,
        and every gathered field lands up to ``dT/2`` from where ``t_grid`` says
        the ionization moment is.  ``exact_window=True`` derives ``t_grid``
        *from* the lattice and is safe for any ``m``.
    """
    import jax

    pulses = list(pulses)
    if not pulses:
        raise ValueError("need at least one pulse")
    lams = []
    for p in pulses:
        try:
            lams.append(spectral_wavelength_nm(p, percentile))
        except ValueError:
            continue
        except (
            jax.errors.ConcretizationTypeError,
            jax.errors.TracerArrayConversionError,
        ):
            # The pulse is being traced (e.g. under jax.grad), so its spectrum
            # cannot be read.  Fall back to DT_MAX, which is what the law gives
            # for any pulse above about 150 nm at the default target.
            continue
    if not lams:
        m = max(1, int(np.ceil(dt / DT_MAX - 1e-9)))
        return dt / m
    lam = min(lams)
    want = min(DT_SAFETY * DT_LAW_A * lam**DT_LAW_B * np.sqrt(target / 1e-3), DT_MAX)
    m = max(1, int(np.ceil(dt / want - 1e-9)))
    return dt / m


def grid_for_pulses(
    pulses,
    *,
    dt: float = 2.0,
    dT: float | str = "auto",
    n_pol: int | None = None,
    exact_window: bool | None = None,
    dT_target: float = 1e-3,
) -> Grid:
    """Build a shared :class:`Grid` covering an arbitrary sequence of pulse objects.

    Args:
        pulses: Sequence of pulse objects (can mix :class:`~gasfir.pulses.CosNPulse`,
            :class:`~gasfir.pulses.FlatTopPulse`,
            :class:`~gasfir.pulses.FlatFrequencyPulse`,
            :class:`~gasfir.pulses.DataPulse`,
            :class:`~gasfir.pulses.SumOfPulses`, etc.).
        dt: Ionization-moment spacing in a.u. (default ``2.0``).
        dT: Excursion-time spacing in a.u., or ``"auto"`` (default) to choose it
            from the shortest effective spectral wavelength across ``pulses`` via
            :func:`dT_for_pulses`.
        n_pol: Polarization components (``1``, ``2``, or ``3``).  Defaults to the
            maximum ``p.n_pol`` across ``pulses``.
        exact_window: Whether to derive ``t_grid`` from the integer ``dT`` lattice.
            Defaults to ``True`` when ``dT="auto"`` and ``False`` otherwise.
        dT_target: Relative accuracy target for ``dT="auto"``.

    Returns:
        A :class:`Grid` covering all pulses in ``pulses``.
    """
    pulses = list(pulses)
    if not pulses:
        raise ValueError("need at least one pulse")
    resolved_n_pol = (
        int(n_pol)
        if n_pol is not None
        else max(int(getattr(p, "n_pol", 1)) for p in pulses)
    )
    if dT == "auto":
        dT_val = float(dT_for_pulses(pulses, float(dt), target=dT_target))
        resolved_exact = True if exact_window is None else bool(exact_window)
    else:
        dT_val = float(dT)
        resolved_exact = False if exact_window is None else bool(exact_window)
    return Grid.covering(
        [p.time_interval() for p in pulses],
        dt=float(dt),
        dT=dT_val,
        n_pol=resolved_n_pol,
        exact_window=resolved_exact,
    )
