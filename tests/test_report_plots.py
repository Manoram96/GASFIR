"""Posterior report outputs: LaTeX summary, corner plot, trace plot.

These had no coverage because ``matplotlib`` and ``corner`` were not installed,
so the two plot helpers had never been executed at all.  With the optional extras
present they are exercised here; the LaTeX summary is pure text and runs either
way.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir_jax.retrieval import (
    Parameters,
    RetrievalResult,
    autocorr_time,
    clean_report,
    generate_corner_plot,
    generate_latex_summary,
    generate_trace_plot,
)

plotting_missing = False
try:  # pragma: no cover - environment dependent
    import corner  # noqa: F401
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover
    plotting_missing = True

NAMES = ["log10_a0", "a1", "a2", "a3", "a4"]


@pytest.fixture
def chain():
    """A correlated ``(n_steps, n_walkers, n_dim)`` chain."""
    rng = np.random.default_rng(0)
    truth = np.array([2.0, 9.0, 0.5, 0.3, 1.2])
    steps = rng.normal(0.0, [0.02, 0.06, 0.005, 0.03, 0.02], (400, 24, 5))
    return truth + np.cumsum(steps, axis=0)


@pytest.fixture
def result(chain):
    flat = chain[120:].reshape(-1, len(NAMES))
    p = Parameters()
    for k, v in zip(NAMES, flat.mean(0)):
        p.add(k, float(v), vary=True, min=-10.0, max=30.0)
    p.set_stderr(flat.std(0))
    r = RetrievalResult(
        params=p,
        var_names=list(NAMES),
        chisqr=6.7e4,
        redchi=1462.1,
        ndata=51,
        nvarys=5,
        flat_samples=flat,
        covar=np.cov(flat.T),
        method="global,local,mcmc",
    )
    r.snap = clean_report(r.params)
    return r


# --- LaTeX summary ---------------------------------------------------------


def test_latex_summary_contains_every_parameter(tmp_path, result):
    p = tmp_path / "s.tex"
    generate_latex_summary(result, p, medium_name="H")
    text = p.read_text()
    assert r"\section{Retrieved parameters: H}" in text
    for k in NAMES:
        # a0 -> $a_{0}$, log10_a0 -> $log10_{\mathrm{a0}}$
        assert k.split("_")[0][0] in text
    assert text.count(r"\\") >= len(NAMES) + 1
    assert "1462" in text


def test_latex_summary_reports_validation(tmp_path, result):
    result.val_stats = {"held_out": {"N": 2303, "redchi": 3.2e3, "rmse": 1.4e-3}}
    p = tmp_path / "s.tex"
    generate_latex_summary(result, p)
    assert "2303" in p.read_text()


def test_latex_summary_with_stored_adds_a_column(tmp_path, result):
    p = tmp_path / "s.tex"
    generate_latex_summary(result, p, stored={k: 1.0 for k in NAMES})
    text = p.read_text()
    assert r"\begin{tabular}{lrrrr}" in text and "Stored" in text


# --- corner plot -----------------------------------------------------------


@pytest.mark.skipif(plotting_missing, reason="needs matplotlib and corner")
def test_corner_plot_renders(tmp_path, result):
    p = tmp_path / "c.png"
    generate_corner_plot(result, p)
    assert p.stat().st_size > 0


@pytest.mark.skipif(plotting_missing, reason="needs matplotlib and corner")
def test_corner_plot_accepts_truths(tmp_path, result):
    p = tmp_path / "c.png"
    generate_corner_plot(result, p, truths={k: 1.0 for k in NAMES})
    assert p.stat().st_size > 0


def test_corner_plot_without_samples_is_an_error(tmp_path, result):
    result.flat_samples = None
    with pytest.raises(ValueError, match="no samples"):
        generate_corner_plot(result, tmp_path / "c.png")


# --- trace plot ------------------------------------------------------------


@pytest.mark.skipif(plotting_missing, reason="needs matplotlib")
def test_trace_plot_renders(tmp_path, chain):
    p = tmp_path / "t.png"
    generate_trace_plot(chain, NAMES, p)
    assert p.stat().st_size > 0


def test_trace_plot_rejects_flattened_samples(tmp_path, chain):
    """A 2-D array is flattened samples, which have no trajectory to draw."""
    flat = chain.reshape(-1, len(NAMES))
    with pytest.raises(ValueError, match="unflattened"):
        generate_trace_plot(flat, NAMES, tmp_path / "t.png")


# --- autocorrelation -------------------------------------------------------


def test_autocorr_time_is_longer_for_a_correlated_chain(chain):
    rng = np.random.default_rng(1)
    tau_corr = autocorr_time(chain)
    tau_iid = autocorr_time(rng.normal(size=chain.shape))
    assert np.all(tau_corr > tau_iid), (tau_corr, tau_iid)
    assert tau_corr.shape == (chain.shape[2],)
    assert np.all(np.isfinite(tau_corr)) and np.all(tau_corr > 0)


# --- the combined report ---------------------------------------------------


import shutil  # noqa: E402

from gasfir_jax.retrieval import (  # noqa: E402
    METRIC_SPECS,
    _latex_escape,
    _latex_num,
    cross_tabulate,
    generate_latex_report,
)


def _cross():
    rng = np.random.default_rng(0)
    n = 300
    g = rng.uniform(0.5, 12, n)
    oc = rng.choice([1.0, 2.0, 3.0], n)
    return cross_tabulate(
        rng.normal(0, 30, n),
        np.full(n, 1e-2),
        np.full(n, 2e-2),
        [(f"{c:.0f}-cycle", oc == c) for c in (1.0, 2.0, 3.0)],
        [("<1", g < 1), ("1-5", (g >= 1) & (g < 5)), (">5", g >= 5)],
        row_label="duration",
        col_label="Keldysh gamma",
    )


@pytest.mark.parametrize(
    "raw,want",
    [
        ("RMS relative error (%)", r"RMS relative error (\%)"),
        ("a_b", r"a\_b"),
        ("x & y", r"x \& y"),
        ("50$", r"50\$"),
        ("#1", r"\#1"),
        ("I >= 1e14", "I >= 1e14"),  # < and > need fontenc, not escaping
    ],
)
def test_latex_escape(raw, want):
    assert _latex_escape(raw) == want


def test_latex_escape_is_single_pass():
    r"""Replacements must not re-escape each other.

    Sequential replacement turns a lone backslash into ``\textbackslash\{\}``,
    because the braces the backslash rule emits are then caught by the brace
    rules.  That renders as "\{}" instead of "\".
    """
    assert _latex_escape("\\") == r"\textbackslash{}"
    assert _latex_escape(r"a\b_c") == r"a\textbackslash{}b\_c"
    assert _latex_escape("100%") == r"100\%"


def test_latex_num_uses_scientific_notation():
    assert _latex_num(1.0136e5) == r"1.0136\times 10^{5}"
    assert _latex_num(203.4) == "203.4"


def test_report_escapes_the_percent_in_a_metric_caption(tmp_path, result):
    r"""Regression: '%' comments out the rest of the line, so an unescaped
    caption swallowed the \label that followed it."""
    p = tmp_path / "r.tex"
    generate_latex_report(
        result,
        p,
        medium_name="H",
        cross_tables=[
            (f"Held-out {METRIC_SPECS['rms_rel_pct'][0]}.", _cross(), "rms_rel_pct")
        ],
    )
    text = p.read_text()
    assert r"error (\%)" in text
    # Regression the other way: escaped once, not twice.
    assert r"\textbackslash" not in text
    assert r"\label{tab:val-rms_rel_pct}" in text


def test_report_has_fontenc_for_angle_brackets(tmp_path, result):
    """Column labels are '<1' and '>5'; OT1 renders those as inverted marks."""
    p = tmp_path / "r.tex"
    generate_latex_report(result, p, cross_tables=[("c", _cross(), "redchi")])
    assert "T1]{fontenc}" in p.read_text()


def test_report_fragment_omits_the_preamble(tmp_path, result):
    p = tmp_path / "r.tex"
    generate_latex_report(result, p, standalone=False)
    text = p.read_text()
    assert r"\documentclass" not in text and r"\end{document}" not in text
    assert r"\section{Fit}" in text


def test_report_flags_a_degenerate_pair(tmp_path):
    """The reader needs telling that a narrow error bar can be a valley."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=400)
    flat = np.stack([a, a + 0.02 * rng.normal(size=400)], axis=1)
    p_ = Parameters()
    for i in range(2):
        p_.add(f"p{i}", float(flat[:, i].mean()), vary=True, min=-9, max=9)
    p_.set_stderr(flat.std(0))
    res = RetrievalResult(
        params=p_,
        var_names=["p0", "p1"],
        chisqr=1.0,
        redchi=1.0,
        ndata=9,
        nvarys=2,
        flat_samples=flat,
        covar=np.cov(flat.T),
    )
    res.snap = clean_report(res.params)
    out = tmp_path / "r.tex"
    generate_latex_report(res, out)
    assert "not separately identifiable" in out.read_text()


def test_report_leaves_no_temporary_files(tmp_path, result):
    generate_latex_report(
        result, tmp_path / "r.tex", cross_tables=[("c", _cross(), "redchi")]
    )
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
@pytest.mark.skipif(plotting_missing, reason="needs matplotlib")
def test_report_actually_compiles(tmp_path, result, chain):
    """The only test that proves the LaTeX is valid rather than plausible."""
    import subprocess

    generate_corner_plot(result, tmp_path / "corner.png")
    generate_trace_plot(chain, NAMES, tmp_path / "trace.png")
    tex = tmp_path / "report.tex"
    generate_latex_report(
        result,
        tex,
        medium_name="H",
        figures=[("Corner.", "corner.png"), ("Traces.", "trace.png")],
        cross_tables=[
            (f"Held-out {METRIC_SPECS[m][0]}.", _cross(), m)
            for m in ("rms_rel_pct", "bias_rel")
        ],
        notes=[r"Chain is short; widths are provisional."],
    )
    r = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout[-2500:]
    assert (tmp_path / "report.pdf").stat().st_size > 0
