"""Where joint rounding starts after sampling.

After MCMC the fitted values are the posterior medians.  On a correlated
ridge the point made of the marginal medians can lie well off the best fit,
so rounding from it can leave the fit even when every value stays inside its
error bar (v1, SiO2_TBmBJ: chi2 12.2 at the optimum, 278 after rounding).
v1 fixed this in 1.1.0 by rounding from the best point instead; these tests
check that v2 does the same, in :func:`retrieve` and in
:func:`post_process_mcmc`.

An analytic Gaussian posterior throughout, so the file runs in seconds.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.retrieval import (
    Parameters,
    RetrievalConfig,
    RetrievalResult,
    _best_sample,
    _snap_start,
    format_snap_report,
    post_process_mcmc,
    retrieve,
)

MU = np.array([0.5, -0.25])
SIG = np.array([0.2, 0.4])
NAMES = ["p0", "p1"]


def _residual(values):
    """chi2 = 2 + Mahalanobis distance: reduced chi2 1 at the optimum.

    The two constant rows matter.  Without them chi2 is 0 at the optimum, and
    ``scale_covar`` shrinks the sampled posterior to a point.
    """
    x = jnp.array([values[k] for k in NAMES])
    return jnp.concatenate([(x - jnp.asarray(MU)) / jnp.asarray(SIG), jnp.ones(2)])


def _params(values=MU):
    p = Parameters()
    for k, v in zip(NAMES, values):
        p.add(k, float(v), vary=True, min=-5.0, max=5.0)
    return p


def _chi2(x):
    return float(np.sum(((np.asarray(x) - MU) / SIG) ** 2))


def _row_best(report):
    return np.array([{r["name"]: r["best"] for r in report["rows"]}[k] for k in NAMES])


# --- the helpers -------------------------------------------------------------


def test_best_sample_picks_the_highest_log_probability():
    s = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
    x, lp = _best_sample(s, np.array([-5.0, -1.0, -3.0]))
    assert np.array_equal(x, [1.0, 2.0]) and lp == -1.0


def test_best_sample_reads_an_unflattened_chain():
    chain = np.zeros((3, 2, 2))
    chain[2, 1] = [7.0, 8.0]
    lnp = np.full((3, 2), -10.0)
    lnp[2, 1] = 0.0
    x, _ = _best_sample(chain, lnp)
    assert np.array_equal(x, [7.0, 8.0])


def test_best_sample_ignores_non_finite_values():
    s = np.array([[0.0, 0.0], [1.0, 1.0]])
    x, _ = _best_sample(s, np.array([np.nan, -2.0]))
    assert np.array_equal(x, [1.0, 1.0])


@pytest.mark.parametrize(
    "lnp", [None, np.array([np.nan, -np.inf]), np.array([0.0, 1.0, 2.0])]
)
def test_best_sample_gives_up_when_there_is_nothing_to_pick(lnp):
    assert _best_sample(np.zeros((2, 2)), lnp) is None


def test_snap_start_takes_the_lowest_chi2_and_keeps_error_bars():
    med = _params(MU + 0.3)
    med.set_stderr(SIG)
    start, label = _snap_start(
        _residual,
        med,
        [("far", MU + 1.0), ("missing", None), ("near", MU + 0.01)],
    )
    assert label == "near"
    assert np.allclose(start.to_vector(), MU + 0.01)
    assert np.allclose([start[k].stderr for k in NAMES], SIG)


def test_snap_start_falls_back_to_the_medians():
    med = _params(MU + 0.3)
    start, label = _snap_start(_residual, med, [("a", None)])
    assert label == "posterior median" and start is med


# --- retrieve -----------------------------------------------------------------


def test_retrieve_rounds_from_the_optimum_not_the_medians():
    """The local optimum here is exact, so no sample can beat it.

    The rounding report's ``best`` column must therefore be the optimum, while
    the posterior medians differ from it by sampling noise.
    """
    cfg = RetrievalConfig(
        mcmc_nsteps=60,
        mcmc_nwalkers=32,
        mcmc_seed=0,
        mcmc_extend_chain=False,
        snap_values=True,
        snap_mode="joint",
        verbose=False,
    )
    res = retrieve(_residual, _params(MU + 0.1), cfg, phases="local,mcmc")
    rep = res.snap_joint
    assert rep is not None
    assert rep["start"] == "optimum before sampling"
    assert np.allclose(_row_best(rep), MU, atol=1e-6)
    medians = np.median(res.flat_samples, axis=0)
    assert np.max(np.abs(medians - MU)) > 1e-4  # the medians are elsewhere
    assert "rounded from: optimum before sampling" in format_snap_report(rep)


# --- post_process_mcmc --------------------------------------------------------


def _sampled_result(with_lnprob=True, chain=False):
    rng = np.random.default_rng(1)
    flat = MU + 0.5 * SIG * rng.standard_normal((400, 2))
    flat[123] = MU  # the best sample, planted
    lnp = np.array([-0.5 * _chi2(x) for x in flat])
    p = _params()
    kw = {}
    if chain:
        kw = dict(chain=flat.reshape(40, 10, 2), chain_lnprob=lnp.reshape(40, 10))
    return RetrievalResult(
        params=p,
        var_names=list(NAMES),
        chisqr=1.0,
        redchi=1.0,
        ndata=2,
        nvarys=2,
        method="mcmc",
        flat_samples=flat,
        lnprob=lnp if with_lnprob else None,
        **kw,
    )


def test_post_process_rounds_from_the_best_sample():
    res = _sampled_result()
    post = post_process_mcmc(res, snap=True, verbose=False)
    assert post.snap_joint["start"] == "best MCMC sample"
    assert np.allclose(_row_best(post.snap_joint), MU)


def test_post_process_uses_the_chain_lnprob_after_reslicing_burn_in():
    res = _sampled_result(chain=True)
    post = post_process_mcmc(res, burn_fraction=0.25, snap=True, verbose=False)
    assert post.snap_joint["start"] == "best MCMC sample"
    assert np.allclose(_row_best(post.snap_joint), MU)


def test_post_process_without_lnprob_starts_from_the_medians():
    res = _sampled_result(with_lnprob=False)
    post = post_process_mcmc(res, snap=True, verbose=False)
    assert post.snap_joint["start"] == "posterior median"
    assert np.allclose(_row_best(post.snap_joint), np.median(res.flat_samples, 0))


def test_post_process_keeps_the_medians_when_rounding_is_rejected(monkeypatch):
    """A rejected rounding returns the start point; the medians must be kept."""
    import gasfir.retrieval as R

    def reject(params, cov, **kw):
        return params, {"accepted": False, "rows": [], "reason": "forced"}

    monkeypatch.setattr(R, "snap_jointly", reject)
    res = _sampled_result()
    post = post_process_mcmc(res, snap=True, verbose=False)
    med = np.median(res.flat_samples, axis=0)
    assert np.allclose([post.params[k].value for k in NAMES], med)
