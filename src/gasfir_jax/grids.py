"""Static grid geometry.

Everything here is *static*: plain Python/NumPy, never a JAX tracer.  Array
shapes in JAX must be known at trace time, so the grid cannot depend on any
quantity we want to differentiate (notably the pulse duration).  Decoupling the
grid from the pulse is what makes ``d/d(FWHM)`` possible at all -- see
PORTING_PLAN.md section 2.2.

The index convention reproduces legacy ``gasfir.kernels.Kernel_jit`` exactly so
that golden-file comparisons are meaningful:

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
    dT_sparse: float | None = None
    T_sparse_threshold: float = 50.0
    sparse_schedule: tuple[tuple[float, float], ...] | None = None
    exact_window: bool = False
    #: Fraction of ``a1_injection`` the excursion-time grid extends to.  The
    #: integrand is 99.99%% converged by 0.5 (measured: rel. err <= 1e-4 at
    #: 200-990 nm, vs 1e-3 targets), so half the T points are pure waste.
    #: Default 1.0 preserves legacy T_grid for the golden tests; set 0.5 for a
    #: ~2x speedup.  Legacy has the same idea as ``T_thresh`` but the branch
    #: using it is commented out (kernels.py:313).
    T_fraction: float = 1.0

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
        if self.dT_sparse is not None:
            ratio_sparse = self.dT_sparse / self.dT
            if abs(ratio_sparse - round(ratio_sparse)) > 1e-8:
                raise ValueError(
                    f"dT_sparse must be an integer multiple of dT; got {self.dT_sparse} and {self.dT}"
                )
        if self.sparse_schedule is not None:
            for _, dt_val in self.sparse_schedule:
                ratio_sparse = dt_val / self.dT
                if abs(ratio_sparse - round(ratio_sparse)) > 1e-8:
                    raise ValueError(
                        f"sparse_schedule step must be an integer multiple of dT; got {dt_val} and {self.dT}"
                    )

    # ------------------------------------------------------------------
    # derived integers (all static)
    # ------------------------------------------------------------------

    @property
    def a1_injection(self) -> float:
        """Half-width of the dense field grid, in a.u. (legacy name kept).

        Legacy mode truncates to an integer and adds 1 (``kernels.py:918``);
        that is reproduced exactly because ``test_grid_matches_legacy``
        compares ``t_dense``/``t_grid``/``T_grid`` against golden files.  The
        truncation carries no numerical weight -- it trims a sub-dt sliver
        where the envelope is already zero -- so ``exact_window=True`` uses the
        real pulse half-width instead, which is what a general (non
        fixed-cycle) pulse set needs.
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
        # In exact mode pin T_max to the lattice point N*dT, so the largest
        # Ti_index is exactly N and the dense grid is never over-run.
        T_max = self.N * self.dT if self.exact_window else float(self.a1_injection)
        T_max *= self.T_fraction
        if self.sparse_schedule is not None:
            pieces = []
            T_prev = 0.0
            dt_curr = self.dT
            for T_thresh, dt_next in self.sparse_schedule:
                if T_prev >= T_max:
                    break
                T_end = min(T_max, T_thresh)
                pieces.append(np.arange(T_prev, T_end + dt_curr, dt_curr, dtype=np.float64))
                T_prev = T_thresh
                dt_curr = dt_next
            if T_prev < T_max:
                pieces.append(np.arange(T_prev, T_max + dt_curr, dt_curr, dtype=np.float64))
            return np.unique(np.concatenate(pieces))

        if self.dT_sparse is not None and self.T_sparse_threshold < T_max:
            t1 = np.arange(0.0, self.T_sparse_threshold, self.dT, dtype=np.float64)
            t2 = np.arange(self.T_sparse_threshold, T_max + self.dT_sparse, self.dT_sparse, dtype=np.float64)
            return np.unique(np.concatenate([t1, t2]))
        
        if self.exact_window:
            # From the integer lattice, not arange(0, T_max+dT, dT): the latter
            # admits an extra point whenever T_max+dT rounds up, which makes
            # n_T wavelength-dependent by one and breaks shape sharing.
            n_keep = int(round(T_max / self.dT)) + 1
            return np.arange(n_keep, dtype=np.int64) * self.dT
        return np.arange(
            0.0, T_max + self.dT, self.dT, dtype=np.float64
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
        dT_sparse: float | None = None,
        T_sparse_threshold: float = 50.0,
        sparse_schedule: tuple[tuple[float, float], ...] | None = None,
        exact_window: bool = False,
        T_fraction: float = 1.0,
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
            t_min=t_min, t_max=t_max, dt=dt, dT=dT, n_pol=n_pol,
            dT_sparse=dT_sparse, T_sparse_threshold=T_sparse_threshold,
            sparse_schedule=sparse_schedule, exact_window=exact_window,
            T_fraction=T_fraction,
        )

    def with_n_pol(self, n_pol: int) -> "Grid":
        return Grid(
            self.t_min, self.t_max, self.dt, self.dT, n_pol,
            self.dT_sparse, self.T_sparse_threshold, self.sparse_schedule,
            self.exact_window, self.T_fraction,
        )
