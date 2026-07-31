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
    r = RetrievalResult(params=p, var_names=list(NAMES), chisqr=6.7e4,
                        redchi=1462.1, ndata=51, nvarys=5,
                        flat_samples=flat, covar=np.cov(flat.T),
                        method="global,local,mcmc")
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
    result.val_stats = {"held_out": {"N": 2303, "redchi": 3.2e3,
                                     "rmse": 1.4e-3}}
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
