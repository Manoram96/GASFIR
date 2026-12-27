"""Building pulses from stored measurement/simulation tables.

This is the JAX counterpart of v1 ``gasfir.pulse.ret_pulse_from_pandas_table``
and doubles as the template for wiring your own data in.

A table needs the columns ``wavel`` (nm), ``intens`` (W/cm^2), ``cep`` (rad),
``Y`` (target), and a duration -- either ``FWHM_OC`` (optical cycles) or
``fwhmau`` (atomic units).  An optional ``shape`` column names the envelope of
the vector potential per row: ``"cos8"`` (the default), ``"cos4"`` and so on
(``cosN`` is read as ``N``; a leading ``A``, as in SALMON's ``"Acos8"``, is
accepted).

:func:`load_yields` turns such a table into ``(pulses, Y)``, the input of
:func:`gasfir.retrieval.fit`.

``vmap`` needs every pulse in a batch to live on the **same grid**, so
:func:`build_dataset` builds one :class:`~gasfir.grids.Grid` whose window
contains every pulse's time interval and evaluates all of them on it, with one
``dt`` and one ``dT`` for the whole batch.  (v1 chose ``dt``/``dT`` per pulse from its wavelength.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .grids import Grid
from .observables import prepare, stack_fields
from .pulses import create_pulse
from .units import AtomicUnits, optical_cycles_to_au


@dataclass
class Dataset:
    """A batch of pulses with targets, ready for fitting.

    Attributes:
        fields: Stacked :class:`~gasfir.pulses.PulseFields` with a leading
            batch axis: the field integrals that depend only on the pulse.
            The contraction with the medium tensors runs inside the kernel on
            each evaluation.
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


_SHAPE = re.compile(r"^\s*a?cos(\d+)\s*$", re.IGNORECASE)


def envelope_power(shape, default: int = 8) -> int:
    """Envelope power ``N`` from a shape name: ``"cos4"`` -> 4, ``"Acos8"`` -> 8.

    A missing value (``None`` or NaN) gives ``default``.

    Raises:
        ValueError: For a shape that is not ``cosN``.
    """
    if shape is None or (isinstance(shape, float) and np.isnan(shape)):
        return int(default)
    m = _SHAPE.match(str(shape))
    if not m:
        raise ValueError(
            f"unknown pulse shape {shape!r}; expected 'cosN', for example 'cos8'"
        )
    return int(m.group(1))


def pulses_from_table(table, n_pol: int = 1, envelope_N: int = 8, ellipticity=0.0):
    """Build one :class:`~gasfir.pulses.CosNPulse` per row.

    Args:
        table: DataFrame with ``wavel``, ``intens``, ``cep`` and a duration
            column, and optionally ``shape`` (see :func:`envelope_power`).
        n_pol: Polarization components.
        envelope_N: Envelope power for rows without a ``shape``.
        ellipticity: Minor/major amplitude ratio; needs ``n_pol >= 2``.

    Returns:
        List of pulses, in table order.
    """
    out = []
    for _, row in table.iterrows():
        N = envelope_power(row["shape"], envelope_N) if "shape" in row else envelope_N
        fwhm_au = fwhm_au_from_row(row)
        w0 = AtomicUnits.wavelength_nm_to_omega_au(float(row["wavel"]))
        fwhm_cycles = float(fwhm_au) * w0 / (2.0 * np.pi)
        out.append(
            create_pulse(
                float(row["wavel"]),
                float(row["intens"]),
                float(row["cep"]),
                fwhm_cycles,
                N=N,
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
    sigma=None,
    relative_sigma: float = 1e-2,
    refine: int = 4,
    envelope_N: int = 8,
    progress: bool = False,
    exact_window: bool = False,
    dT_target: float = 1e-3,
) -> Dataset:
    """Precompute the pulse-only field integrals for a pulse table or list of pulses.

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
            integer lattice.  The result is capped at
            :data:`~gasfir.grids.DT_MAX` (0.0625) so a small ``a1`` stays
            resolved, and at the default accuracy target the cap applies above
            about 150 nm.  Pass a float to pin it, for example to compare
            with v1's integer-snapped grid.
        n_pol: Polarization components.
        sigma: Absolute uncertainty of each target, shape ``(n,)``.  Without
            it, the uncertainty is ``relative_sigma`` times each target.
        relative_sigma: Uncertainty as a fraction of each target value, used
            when ``sigma`` is not given.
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

    if sigma is None:
        sigma = jnp.maximum(jnp.abs(target_arr) * relative_sigma, 1e-12)
    else:
        sigma = jnp.broadcast_to(
            jnp.asarray(sigma, dtype=jnp.float64), target_arr.shape
        )
        if not bool(jnp.all(sigma > 0)):
            raise ValueError("sigma must be positive for every target")
    return Dataset(
        fields=stack_fields(per_pulse),
        grid=grid,
        target=target_arr,
        sigma=sigma,
        table=table if table is not None else pulses,
    )


def load_yields(table, n_pol: int = 1, envelope_N: int = 8):
    """``(pulses, Y)`` from a table of pulse parameters and yields.

    The input of :func:`gasfir.retrieval.fit`.  Rows without a yield are
    dropped.

    Args:
        table: A DataFrame, or the path of a CSV file, with the columns
            ``wavel`` (nm), ``intens`` (W/cm^2), ``cep`` (rad), ``FWHM_OC``
            (intensity FWHM in optical cycles) or ``fwhmau`` (a.u.), ``Y``, and
            optionally ``shape`` (``"cos8"`` by default, see
            :func:`envelope_power`).
        n_pol: Polarization components of the pulses.
        envelope_N: Envelope power for rows without a ``shape``.

    Returns:
        ``(pulses, Y)``: a list of :class:`~gasfir.pulses.CosNPulse` and a
        NumPy array of the yields, in table order.
    """
    import pandas as pd

    if not hasattr(table, "iterrows"):
        table = pd.read_csv(table)
    if "Y" not in table:
        raise ValueError("the table needs a 'Y' column with the yields")
    table = table.dropna(subset=["Y"]).reset_index(drop=True)
    pulses = pulses_from_table(table, n_pol=n_pol, envelope_N=envelope_N)
    return pulses, table["Y"].to_numpy(dtype=float)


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
