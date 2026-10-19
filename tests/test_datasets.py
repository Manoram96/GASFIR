"""Table -> Dataset: the once-only precomputation an optimiser sits on top of.

``build_dataset`` is where a pulse table becomes stacked fields on one shared
grid.  Everything downstream -- every CMA evaluation, every Jacobian column,
every MCMC step -- reuses that product, so an error here is multiplied by the
whole fit rather than showing up once.

Tables are built inline rather than read from disk: these must run without the
``Data/`` tree, which is not part of the package.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from gasfir_jax.datasets import (  # noqa: E402
    Dataset,
    build_dataset,
    fwhm_au_from_row,
    load_table,
    pulses_from_table,
    sample_rows,
)
from gasfir_jax.units import optical_cycles_to_au  # noqa: E402


def _table(n=3, wavel=None, **cols):
    """A minimal well-formed pulse table."""
    wavel = wavel if wavel is not None else np.linspace(400.0, 800.0, n)
    df = pd.DataFrame(
        {
            "wavel": wavel,
            "intens": np.full(n, 1e14),
            "cep": np.zeros(n),
            "FWHM_OC": np.full(n, 2.0),
            "Y": np.linspace(1e-3, 5e-3, n),
        }
    )
    for k, v in cols.items():
        df[k] = v
    return df


# --- duration column ------------------------------------------------------


def test_fwhm_from_optical_cycles():
    row = _table(1).iloc[0]
    assert fwhm_au_from_row(row) == pytest.approx(
        float(optical_cycles_to_au(2.0, row["wavel"]))
    )


def test_fwhmau_column_takes_precedence():
    """A table carrying an explicit a.u. duration must not be re-derived."""
    df = _table(1)
    df["fwhmau"] = 123.456
    assert fwhm_au_from_row(df.iloc[0]) == pytest.approx(123.456)


def test_nan_fwhmau_falls_back_to_cycles():
    df = _table(1)
    df["fwhmau"] = np.nan
    assert fwhm_au_from_row(df.iloc[0]) == pytest.approx(
        float(optical_cycles_to_au(2.0, df.iloc[0]["wavel"]))
    )


def test_missing_duration_is_an_error():
    df = _table(1).drop(columns=["FWHM_OC"])
    with pytest.raises(KeyError, match="fwhmau|FWHM_OC"):
        fwhm_au_from_row(df.iloc[0])


# --- pulses_from_table ----------------------------------------------------


def test_one_pulse_per_row():
    df = _table(4)
    pulses = pulses_from_table(df)
    assert len(pulses) == 4


def test_pulse_windows_widen_with_wavelength():
    """A 2-cycle pulse is longer in a.u. at longer wavelength."""
    df = _table(2, wavel=[400.0, 1200.0])
    a, b = pulses_from_table(df)
    span = lambda p: p.time_interval()[1] - p.time_interval()[0]  # noqa: E731
    assert span(b) > span(a)


@pytest.mark.parametrize("n_pol", [1, 2, 3])
def test_polarization_components_are_honoured(n_pol):
    p = pulses_from_table(_table(1), n_pol=n_pol)[0]
    lo, hi = p.time_interval()
    assert hi > lo


# --- build_dataset --------------------------------------------------------


def test_dataset_shapes_and_length():
    df = _table(3)
    ds = build_dataset(df, dt=2.0, dT=0.25)
    assert isinstance(ds, Dataset)
    assert len(ds) == 3
    assert ds.target.shape == (3,)
    assert ds.sigma.shape == (3,)
    assert ds.table is df


def test_target_comes_from_the_Y_column():
    df = _table(3)
    ds = build_dataset(df, dt=2.0, dT=0.25)
    assert np.allclose(np.asarray(ds.target), df["Y"].to_numpy())


def test_sigma_is_a_fraction_of_the_target():
    df = _table(3)
    ds = build_dataset(df, dt=2.0, dT=0.25, relative_sigma=0.05)
    assert np.allclose(np.asarray(ds.sigma), 0.05 * df["Y"].to_numpy(), rtol=1e-12)


def test_sigma_never_reaches_zero():
    """A zero target would give zero sigma and an infinite residual."""
    df = _table(2)
    df.loc[0, "Y"] = 0.0
    ds = build_dataset(df, dt=2.0, dT=0.25)
    assert np.all(np.asarray(ds.sigma) > 0)


def test_one_shared_grid_covers_every_pulse():
    """vmap needs identical shapes, so the grid must span the whole batch."""
    df = _table(3, wavel=[400.0, 800.0, 1200.0])
    ds = build_dataset(df, dt=2.0, dT=0.25)
    for p in pulses_from_table(df):
        lo, hi = p.time_interval()
        assert ds.grid.t_min <= lo + 1e-9
        assert ds.grid.t_max >= hi - 1e-9


def test_pinned_dT_is_used_verbatim():
    ds = build_dataset(_table(2), dt=2.0, dT=0.125)
    assert ds.grid.dT == pytest.approx(0.125)
    assert ds.grid.exact_window is False


def test_auto_dT_picks_a_value_and_switches_on_exact_window():
    """An auto dT need not land on the integer lattice, which is precisely why
    exact_window has to come with it."""
    ds = build_dataset(_table(2), dt=2.0, dT="auto")
    assert ds.grid.exact_window is True
    ratio = 2.0 / ds.grid.dT
    assert abs(ratio - round(ratio)) < 1e-8


def test_auto_dT_is_coarser_for_red_pulses():
    # a tight target keeps both below the DT_MAX ceiling, where the law decides
    red = build_dataset(_table(1, wavel=[1200.0]), dt=2.0, dT="auto", dT_target=1e-5)
    blue = build_dataset(_table(1, wavel=[200.0]), dt=2.0, dT="auto", dT_target=1e-5)
    assert red.grid.dT > blue.grid.dT


def test_tighter_dT_target_gives_a_finer_grid():
    loose = build_dataset(_table(1), dt=2.0, dT="auto", dT_target=1e-2)
    tight = build_dataset(_table(1), dt=2.0, dT="auto", dT_target=1e-5)
    assert tight.grid.dT <= loose.grid.dT


def test_fields_are_stacked_with_a_leading_batch_axis():
    import jax

    df = _table(3)
    ds = build_dataset(df, dt=2.0, dT=0.25)
    leaves = jax.tree.leaves(ds.fields)
    assert leaves, "no field arrays produced"
    assert all(leaf.shape[0] == 3 for leaf in leaves), [leaf.shape for leaf in leaves]


def test_progress_output_is_opt_in(capsys):
    build_dataset(_table(2), dt=2.0, dT=0.25, progress=False)
    assert "precomputed" not in capsys.readouterr().out


# --- load_table -----------------------------------------------------------


def test_load_table_drops_duplicate_configurations(tmp_path):
    df = _table(3)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    path = tmp_path / "t.csv"
    dup.to_csv(path, index=False)
    assert len(load_table(path)) == 3


def test_load_table_can_keep_duplicates(tmp_path):
    df = _table(2)
    dup = pd.concat([df, df], ignore_index=True)
    path = tmp_path / "t.csv"
    dup.to_csv(path, index=False)
    assert len(load_table(path, drop_duplicates=False)) == 4


def test_load_table_drops_rows_without_a_target(tmp_path):
    """A missing Y cannot be fitted to and must not become a NaN residual."""
    df = _table(3)
    df.loc[1, "Y"] = np.nan
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    out = load_table(path)
    assert len(out) == 2 and out["Y"].notna().all()


# --- sample_rows ----------------------------------------------------------


def test_sample_is_reproducible_for_a_given_seed():
    df = _table(20, wavel=np.linspace(200.0, 1200.0, 20))
    a = sample_rows(df, 5, seed=7)
    b = sample_rows(df, 5, seed=7)
    assert a.equals(b)


def test_different_seeds_give_different_samples():
    df = _table(20, wavel=np.linspace(200.0, 1200.0, 20))
    a = sample_rows(df, 5, seed=1)
    b = sample_rows(df, 5, seed=2)
    assert not a.equals(b)


def test_sampling_more_than_available_returns_everything():
    df = _table(3)
    assert len(sample_rows(df, 99)) == 3


def test_query_is_applied_before_sampling():
    df = _table(10, wavel=np.linspace(200.0, 1200.0, 10))
    out = sample_rows(df, 5, query="wavel > 700")
    assert (out["wavel"] > 700).all()


def test_sample_reindexes():
    """Downstream code uses positional access, so the index must be reset."""
    df = _table(10, wavel=np.linspace(200.0, 1200.0, 10))
    out = sample_rows(df, 4, seed=3)
    assert list(out.index) == [0, 1, 2, 3]
