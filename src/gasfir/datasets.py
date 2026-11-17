"""Building pulses from stored measurement/simulation tables.

This is the JAX counterpart of v1 ``gasfir.pulse.ret_pulse_from_pandas_table``
and doubles as the template for wiring your own data in.

A table needs the columns ``wavel`` (nm), ``intens`` (W/cm^2), ``cep`` (rad),
``Y`` (target), and a duration -- either ``FWHM_OC`` (optical cycles) or
``fwhmau`` (atomic units).

``vmap`` needs every pulse in a batch to live on the **same grid**, so
:func:`build_dataset` builds one :class:`~gasfir.grids.Grid` whose window
contains every pulse's time interval and evaluates all of them on it, with one
``dt`` and one ``dT`` for the whole batch.  (v1 chose ``dt``/``dT`` per pulse from its wavelength.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .atomic_data import ALPHA_POL, IP_EV  # noqa: F401
from .grids import Grid
from .observables import prepare, stack_fields
from .pulses import create_pulse
from .units import AtomicUnits, optical_cycles_to_au


@dataclass
class Dataset:
    """A batch of pulses with targets, ready for fitting.

    Attributes:
        fields: Stacked :class:`~gasfir.pulses.PulseFields` with a leading
            batch axis -- the cached Layer-1 field integrals.  The medium
            contraction (Layer 2) runs inside the kernel on each evaluation.
        grid: The shared static grid.
        target: Measured/simulated ionization probabilities, shape ``(n,)``.
        sigma: Per-point uncertainty, shape ``(n,)`` or scalar.
        table: The rows used, for plotting and bookkeeping.
    """

    fields: object
    grid: Grid
    target: jnp.ndarray
    sigma: jnp.ndarray
    table: object

    def __len__(self) -> int:
        return int(self.target.shape[0])


def fwhm_au_from_row(row) -> float:
    """Pulse FWHM in a.u. from whichever duration column the table carries."""
    if "fwhmau" in row and np.isfinite(row["fwhmau"]):
        return float(row["fwhmau"])
    if "FWHM_OC" in row:
        return float(optical_cycles_to_au(row["FWHM_OC"], row["wavel"]))
    raise KeyError("table needs either 'fwhmau' or 'FWHM_OC'")


def pulses_from_table(table, n_pol: int = 1, envelope_N: int = 8, ellipticity=0.0):
    """Build one :class:`~gasfir.pulses.CosNPulse` per row.

    Args:
        table: DataFrame with ``wavel``, ``intens``, ``cep`` and a duration column.
        n_pol: Polarization components.
        envelope_N: Envelope power (static).
        ellipticity: Minor/major amplitude ratio; needs ``n_pol >= 2``.

    Returns:
        List of pulses, in table order.
    """
    out = []
    for _, row in table.iterrows():
        fwhm_au = fwhm_au_from_row(row)
        w0 = AtomicUnits.wavelength_nm_to_omega_au(float(row["wavel"]))
        fwhm_cycles = float(fwhm_au) * w0 / (2.0 * np.pi)
        out.append(
            create_pulse(
                float(row["wavel"]),
                float(row["intens"]),
                float(row["cep"]),
                fwhm_cycles,
                N=envelope_N,
                n_pol=n_pol,
                ellipticity=ellipticity,
            )
        )
    return out


def build_dataset(
    table_or_pulses,
    target=None,
    *,
    grid: Grid | None = None,
    dt: float = 2.0,
    dT: float | str = "auto",
    n_pol: int | None = None,
    relative_sigma: float = 1e-2,
    refine: int = 4,
    envelope_N: int = 8,
    progress: bool = False,
    exact_window: bool = False,
    dT_target: float = 1e-3,
) -> Dataset:
    """Precompute the Layer-1 field integrals for a pulse table or sequence of pulses.

    After this returns, an optimiser step runs only the medium contraction and
    the kernel.

    Args:
        table_or_pulses: Either a DataFrame of pulse parameters and targets
            (column ``Y``), or an arbitrary sequence of pulse objects.
        target: Optional 1-D array of target ionization probabilities when
            ``table_or_pulses`` is a sequence of pulse objects.
        grid: Optional explicit :class:`~gasfir.grids.Grid`.  When ``None``, a
            shared grid is built automatically to cover all pulses.
        dt: Ionization-moment spacing (a.u.).
        dT: Excursion-time spacing (a.u.), or ``"auto"`` (default) to pick it
            from the pulses' own spectrum via
            :func:`~gasfir.grids.dT_for_pulses`, which also switches
            ``exact_window`` on because the resulting ``dT`` need not sit on the
            integer lattice.  A uniform ``dT`` has to satisfy the shortest
            wavelength present, so ``"auto"`` usually does less work; on a
            51-pulse 200-1200 nm argon scan it needed 40 % fewer kernel
            elements at slightly better accuracy
            (``benchmarks/RESULTS_argon_step1.md``).
            Pass a float to pin it -- required for golden-file comparisons,
            which need v1's integer-snapped grid.
        n_pol: Polarization components.
        relative_sigma: Uncertainty as a fraction of each target value.
        refine: Quadrature refinement for the field integrals.
        envelope_N: Envelope power (used when ``table_or_pulses`` is a DataFrame).
        dT_target: Relative accuracy the ``"auto"`` dT aims for.  Ignored when
            ``dT`` is a float.
        progress: Print a progress line every 20 pulses.
        exact_window: Passed to :meth:`~gasfir.grids.Grid.covering` when the
            grid is built here; set to ``True`` automatically when ``dT`` is
            ``"auto"``.

    Returns:
        A :class:`Dataset`.
    """
    from .observables import _PaddedPulse

    if hasattr(table_or_pulses, "iterrows"):
        table = table_or_pulses
        resolved_n_pol = 1 if n_pol is None else int(n_pol)
        pulses = pulses_from_table(table, n_pol=resolved_n_pol, envelope_N=envelope_N)
        if target is None and "Y" in table:
            target_arr = jnp.asarray(table["Y"].to_numpy(), dtype=jnp.float64)
        elif target is not None:
            target_arr = jnp.asarray(target, dtype=jnp.float64)
        else:
            target_arr = jnp.zeros(len(pulses), dtype=jnp.float64)
    else:
        table = None
        pulses = list(table_or_pulses)
        if not pulses:
            raise ValueError("build_dataset requires at least one pulse")
        resolved_n_pol = (
            int(n_pol)
            if n_pol is not None
            else max(int(getattr(p, "n_pol", 1)) for p in pulses)
        )
        target_arr = (
            jnp.zeros(len(pulses), dtype=jnp.float64)
            if target is None
            else jnp.asarray(target, dtype=jnp.float64)
        )

    if grid is None:
        if dT == "auto":
            from .grids import dT_for_pulses

            # A spectral dT need not land on the integer lattice, so exact_window has
            # to come with it -- see Grid.
            dT_value = float(dT_for_pulses(pulses, dt, target=dT_target))
            exact_window = True
        else:
            dT_value = float(dT)
        grid = Grid.covering(
            [p.time_interval() for p in pulses],
            dt=dt,
            dT=dT_value,
            n_pol=resolved_n_pol,
            exact_window=exact_window,
        )

    per_pulse = []
    for i, p in enumerate(pulses):
        p_eff = _PaddedPulse(p, grid.n_pol) if p.n_pol < grid.n_pol else p
        per_pulse.append(prepare(p_eff, grid, refine=refine))
        if progress and (i + 1) % 20 == 0:
            print(f"    precomputed {i+1}/{len(pulses)} pulses", flush=True)

    sigma = jnp.maximum(jnp.abs(target_arr) * relative_sigma, 1e-12)
    return Dataset(
        fields=stack_fields(per_pulse),
        grid=grid,
        target=target_arr,
        sigma=sigma,
        table=table if table is not None else pulses,
    )


def load_table(path: str | Path, drop_duplicates: bool = True):
    """Read a stored dataset CSV, dropping repeated pulse configurations."""
    import pandas as pd

    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates(
            subset=[c for c in ("intens", "wavel", "cep", "FWHM_OC") if c in df],
            keep="first",
        )
    return df.dropna(subset=["Y"]).reset_index(drop=True)


def sample_rows(table, n: int, seed: int = 42, query: str | None = None):
    """Take ``n`` rows at random, reproducibly.

    Args:
        table: Source DataFrame.
        n: Number of rows; the whole (filtered) table if it is smaller.
        seed: RNG seed, so v1 and JAX benchmarks see identical pulses.
        query: Optional pandas query applied before sampling.
    """
    sub = table.query(query) if query else table
    if len(sub) <= n:
        return sub.reset_index(drop=True)
    return sub.sample(n=n, random_state=seed).reset_index(drop=True)
