"""Stratified validation reporting: metrics, cross-tabulation and rendering.

The rendering tests are not cosmetic.  A cross table is read by scanning rows and
columns, so a divider that drifts by one character or a column whose cells use
two different number formats actively causes misreadings -- both were real bugs
here.  The alignment invariant below is a regression test for the first.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from gasfir.retrieval import (
    METRIC_SPECS,
    CrossTable,
    cross_tabulate,
    format_cross_table,
    format_validation_report,
    generate_validation_heatmap,
    generate_validation_latex,
    residual_metrics,
)


@pytest.fixture
def table():
    """A 3x4 table with two deliberately empty cells."""
    r = np.array([1.0, -1.0, 2.0, -2.0, 3.0, 0.5, -0.5, 4.0])
    sigma = np.full(8, 0.1)
    target = np.full(8, 2.0)
    rows = [
        ("a", np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)),
        ("b", np.array([0, 0, 0, 1, 1, 1, 0, 0], bool)),
        ("c", np.array([0, 0, 0, 0, 0, 0, 1, 1], bool)),
    ]
    cols = [
        ("p", np.array([1, 0, 1, 1, 0, 0, 1, 0], bool)),
        ("q", np.array([0, 1, 0, 0, 1, 1, 0, 1], bool)),
        ("r", np.zeros(8, bool)),
    ]
    return cross_tabulate(
        r, sigma, target, rows, cols, row_label="grp", col_label="band"
    )


# --- residual_metrics ------------------------------------------------------


def test_residual_metrics_values():
    r = np.array([3.0, -4.0])
    sigma = np.array([0.5, 0.5])
    target = np.array([1.0, 2.0])
    m = residual_metrics(r, sigma, target)
    assert m["N"] == 2
    assert m["chisqr"] == pytest.approx(25.0)
    # dof is N, not N - nvarys: nothing was fitted to held-out points.
    assert m["redchi"] == pytest.approx(12.5)
    abs_err = np.array([1.5, -2.0])
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(abs_err**2)))
    rel_pct = 100.0 * abs_err / target  # [150, -100] -- every rel metric is %
    assert m["median_abs_rel"] == pytest.approx(np.median(np.abs(rel_pct)))
    assert m["max_abs_rel"] == pytest.approx(np.max(np.abs(rel_pct)))
    assert m["bias_rel"] == pytest.approx(np.mean(rel_pct))
    # and the values those work out to, so a change in either is visible
    assert m["median_abs_rel"] == pytest.approx(125.0)
    assert m["max_abs_rel"] == pytest.approx(150.0)
    assert m["bias_rel"] == pytest.approx(25.0)
    assert m["rms_rel_pct"] == pytest.approx(np.sqrt(np.mean(rel_pct**2)))
    # worst-k% tails: with N=2, ceil(0.2*N) = ceil(0.1*N) = 1 -> the single
    # worst pulse, |rel| = 150%.
    assert m["rms_rel_pct_worst20"] == pytest.approx(150.0)
    assert m["rms_rel_pct_worst10"] == pytest.approx(150.0)


def test_worst_tail_rms_takes_the_right_fraction():
    n = 100
    rel = np.linspace(1.0, 100.0, n)  # |rel error| of 1%..100%, sigma = target
    target = np.ones(n)
    sigma = np.ones(n)
    r = rel / 100.0 * target / sigma  # so 100*abs_err/target == rel
    m = residual_metrics(r, sigma, target)
    assert m["rms_rel_pct_worst10"] == pytest.approx(np.sqrt(np.mean(rel[-10:] ** 2)))
    assert m["rms_rel_pct_worst20"] == pytest.approx(np.sqrt(np.mean(rel[-20:] ** 2)))
    assert m["rms_rel_pct_worst10"] > m["rms_rel_pct_worst20"] > m["rms_rel_pct"]


def test_anova_detects_a_bias_difference():
    from gasfir.retrieval import anova_oneway, format_anova

    rng = np.random.default_rng(0)
    n = 200
    target = np.ones(2 * n)
    sigma = np.ones(2 * n)
    # group A unbiased, group B biased by +0.5 (50%): ANOVA must flag it.
    r = np.concatenate([rng.normal(0.0, 0.1, n), rng.normal(0.5, 0.1, n)])
    groups = [
        ("A", np.arange(2 * n) < n),
        ("B", np.arange(2 * n) >= n),
    ]
    res = anova_oneway(groups, r, sigma, target)
    assert res is not None and res["p"] < 1e-6
    assert res["df_between"] == 1 and res["df_within"] == 2 * n - 2
    text = format_anova(res, "group")
    assert "F(1," in text and "p =" in text

    # identical groups: no detectable difference
    r0 = rng.normal(0.0, 0.1, 2 * n)
    res0 = anova_oneway(groups, r0, sigma, target)
    assert res0["p"] > 1e-3

    # degenerate input: one usable group -> None
    assert anova_oneway(groups[:1], r, sigma, target) is None


def test_residual_metrics_empty_is_none():
    assert residual_metrics(np.array([]), np.array([])) is None


def test_residual_metrics_without_target_omits_relative():
    m = residual_metrics(np.array([1.0]), np.array([1.0]))
    assert "median_abs_rel" not in m and m["N"] == 1


# --- cross_tabulate --------------------------------------------------------


def test_cells_and_margins_are_consistent(table):
    # Row margin must equal the union of that row's cells, since the column
    # masks here happen to partition the data.
    for rn in table.rows:
        n = sum(table.value(rn, cn, "N") or 0 for cn in table.cols)
        assert table.row_margin[rn]["N"] == n
    assert table.total["N"] == 8
    assert sum((table.col_margin[c] or {}).get("N", 0) for c in table.cols) == 8


def test_empty_cell_is_none_not_zero(table):
    # Column "r" selects nothing; a metric of 0 there would invite a conclusion
    # the data cannot support.
    for rn in table.rows:
        assert table.cells[(rn, "r")] is None
    assert table.col_margin["r"] is None


def test_overlapping_masks_are_allowed():
    r = np.arange(4.0)
    s = np.ones(4)
    both = np.ones(4, bool)
    t = cross_tabulate(r, s, None, [("all", both)], [("also-all", both)])
    assert t.total["N"] == 4 and t.value("all", "also-all", "N") == 4


def test_to_dict_is_json_safe(table):
    json.dumps(table.to_dict())


# --- rendering -------------------------------------------------------------


def _divider_columns(text):
    """Column indices of every divider character, per table line.

    Only the box-drawing characters are counted.  ASCII mode reuses ``+`` as a
    junction, which also appears inside every ``+0.075`` cell, so scanning for it
    would report the number signs as dividers -- which is what made the first
    version of this test fail against correct output.
    """
    out = []
    for line in text.splitlines():
        cols = {i for i, ch in enumerate(line) if ch in "│┼"}
        if cols:
            out.append(cols)
    return out


@pytest.mark.parametrize("metric", sorted(METRIC_SPECS))
def test_dividers_line_up(table, metric):
    """Every rule and every row must put its dividers in the same columns.

    Regression: the rule's junction character sat one column left of the data
    rows' divider, because the margin separator added a space the rule did not.
    """
    text = format_cross_table(table, metric)
    cols = _divider_columns(text)
    assert len(cols) >= 5  # header, rule, 3 body rows, rule, total
    assert all(c == cols[0] for c in cols), text


@pytest.mark.parametrize("metric", sorted(METRIC_SPECS))
def test_ascii_mode_is_the_same_layout(table, metric):
    """ASCII output must differ from unicode only in the rule characters."""
    uni = format_cross_table(table, metric)
    asc = format_cross_table(table, metric, ascii_only=True)
    assert asc == uni.translate(str.maketrans({"─": "-", "│": "|", "┼": "+"}))


def test_one_number_format_per_table():
    """A column mixing '624.6' with '1,091' cannot be compared by eye."""
    r = np.array([10.0, 1000.0])  # redchi 100 and 1e6 -> wide range
    s = np.ones(2)
    t = cross_tabulate(
        r,
        s,
        None,
        [("x", np.array([1, 0], bool)), ("y", np.array([0, 1], bool))],
        [("c", np.ones(2, bool))],
    )
    body = [
        ln
        for ln in format_cross_table(t, "redchi").splitlines()
        if ln.strip().startswith(("x", "y"))
    ]
    styles = {("e" in ln.split("│")[1]) for ln in body}
    assert len(styles) == 1, body


def test_empty_cells_render_as_dashes(table):
    assert "--" in format_cross_table(table, "redchi")


def test_margins_can_be_suppressed(table):
    assert "all" not in format_cross_table(table, "N", margins=False).splitlines()[-2]


def test_unknown_metric_raises(table):
    with pytest.raises(KeyError, match="unknown metric"):
        format_cross_table(table, "not_a_metric")


def test_report_includes_every_requested_metric(table):
    text = format_validation_report(
        table, metrics=("N", "redchi", "rmse"), in_sample_redchi=12.5
    )
    for m in ("N", "redchi", "rmse"):
        assert METRIC_SPECS[m][0] in text
    assert "12.5" in text  # the in-sample number is carried through


def test_row_and_column_labels_appear(table):
    text = format_cross_table(table, "N")
    assert "grp" in text and "band" in text


# --- file outputs ----------------------------------------------------------


def test_latex_table_shape(tmp_path, table):
    p = tmp_path / "v.tex"
    generate_validation_latex(table, p, metric="redchi", caption="Cap", label="tab:x")
    text = p.read_text()
    assert r"\begin{tabular}{lrrr|r}" in text  # 3 cols + margin
    assert r"\caption{Cap}" in text and r"\label{tab:x}" in text
    body = [ln for ln in text.splitlines() if ln.strip().endswith(r"\\")]
    assert len(body) == 1 + len(table.rows) + 1  # header + rows + total
    for ln in body:
        assert ln.count("&") == len(table.cols) + 1


def test_latex_rejects_unknown_metric(tmp_path, table):
    with pytest.raises(KeyError):
        generate_validation_latex(table, tmp_path / "v.tex", metric="nope")


matplotlib_missing = False
try:  # pragma: no cover - environment dependent
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover
    matplotlib_missing = True


def test_heatmap_reports_missing_matplotlib(tmp_path, table):
    """Without matplotlib it must say exactly what to install."""
    if not matplotlib_missing:
        pytest.skip("matplotlib is installed")
    with pytest.raises(ImportError, match="pip install matplotlib"):
        generate_validation_heatmap(table, tmp_path / "h.png")


@pytest.mark.skipif(matplotlib_missing, reason="needs matplotlib")
@pytest.mark.parametrize("metric", sorted(METRIC_SPECS))
def test_heatmap_renders_every_metric(tmp_path, table, metric):
    """Regression: metric='N' raised, because the heatmap builds a *float*
    matrix so empty cells can be NaN, and the 'd' format code rejects floats.
    """
    p = tmp_path / f"h_{metric}.png"
    generate_validation_heatmap(table, p, metric=metric)
    assert p.stat().st_size > 0


@pytest.mark.skipif(matplotlib_missing, reason="needs matplotlib")
def test_heatmap_log_scale_is_opt_outable(tmp_path, table):
    for log_scale in (True, False, None):
        p = tmp_path / f"h_{log_scale}.png"
        generate_validation_heatmap(table, p, metric="redchi", log_scale=log_scale)
        assert p.stat().st_size > 0


def test_integer_format_accepts_a_float():
    """The bug above, at the unit level."""
    from gasfir.retrieval import _fmt_metric

    assert _fmt_metric(2.0, "d") == "2"
    assert _fmt_metric(np.float64(7.0), "d") == "7"
    assert _fmt_metric(None, "d") == "--"


def test_crosstable_is_constructible_directly():
    """The dataclass is part of the API, not only a return value."""
    t = CrossTable(
        row_label="r",
        col_label="c",
        rows=["a"],
        cols=["b"],
        cells={("a", "b"): {"N": 1, "redchi": 2.0}},
        row_margin={"a": {"N": 1, "redchi": 2.0}},
        col_margin={"b": {"N": 1, "redchi": 2.0}},
        total={"N": 1, "redchi": 2.0},
    )
    assert t.value("a", "b", "redchi") == 2.0
    assert t.value("a", "missing", "redchi") is None
    # The heading is the human-readable name, not the metric key.
    assert METRIC_SPECS["redchi"][0] in format_cross_table(t, "redchi")
