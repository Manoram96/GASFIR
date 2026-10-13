"""Tests for rounding MCMC results to clean values (gasfir.retrieval).

A linear model with two nearly collinear columns gives a narrow posterior ridge
(correlation ~ -0.99): rounding each marginal median on its own leaves the
ridge, rounding jointly must keep the χ² increase within the budget.
"""

import numpy as np
import pytest

lmfit = pytest.importorskip(
    "lmfit", reason="lmfit not installed — run `pip install gasfir[retrieval]`"
)
from gasfir.retrieval import get_cleanest_value, snap_parameters_jointly  # noqa: E402

NAMES = ["p0", "p1", "p2"]


@pytest.fixture(scope="module")
def ridge():
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 40)
    X = np.column_stack(
        [np.ones_like(x), x, x + 0.05 * x**2]
    )  # p1, p2 nearly degenerate
    sigma = 0.01
    y = X @ np.array([0.3137, 1.7341, -0.8129]) + sigma * rng.standard_normal(x.size)

    def residual(p):
        th = np.array([p[n].value for n in NAMES])
        return (X @ th - y) / sigma

    A = X / sigma
    cov = np.linalg.inv(A.T @ A)
    best = np.linalg.solve(A.T @ A, A.T @ (y / sigma))
    samples = rng.multivariate_normal(best, cov, size=20000)
    params = lmfit.Parameters()
    for n, v in zip(NAMES, best):
        params.add(n, value=v, min=-100, max=100)

    def chi2(vals):
        p = params.copy()
        for n in NAMES:
            p[n].value = vals[n]
        return float(np.sum(residual(p) ** 2))

    return dict(
        residual=residual,
        samples=samples,
        best=dict(zip(NAMES, best)),
        params=params,
        chi2=chi2,
    )


def test_ridge_is_correlated(ridge):
    c = np.corrcoef(ridge["samples"], rowvar=False)
    assert abs(c[1, 2]) > 0.98


def test_independent_rounding_leaves_the_ridge(ridge):
    s = ridge["samples"]
    indep = {
        n: get_cleanest_value(float(np.median(s[:, i])), float(np.std(s[:, i])))
        for i, n in enumerate(NAMES)
    }
    assert ridge["chi2"](indep) - ridge["chi2"](ridge["best"]) > 5.0


@pytest.mark.parametrize("mode", ["profile", "gaussian"])
def test_joint_rounding_stays_within_budget(ridge, mode):
    kw = (
        dict(residual_fn=ridge["residual"], params=ridge["params"])
        if mode == "profile"
        else {}
    )
    vals, rep = snap_parameters_jointly(
        NAMES, ridge["samples"], ridge["best"], dchi2_budget=1.0, **kw
    )
    assert rep["mode"] == mode and rep["accepted"]
    dchi2 = ridge["chi2"](vals) - ridge["chi2"](ridge["best"])
    assert dchi2 <= 2.0
    # values were actually rounded (fewer significant figures than the optimum)
    assert any(
        len(f"{v:.12g}") < len(f"{ridge['best'][n]:.12g}") for n, v in vals.items()
    )


def test_joint_rounding_keeps_reference_value_inside_interval(ridge):
    ref = {"p0": round(ridge["best"]["p0"], 6)}
    vals, _ = snap_parameters_jointly(
        NAMES,
        ridge["samples"],
        ridge["best"],
        stored=ref,
        residual_fn=ridge["residual"],
        params=ridge["params"],
    )
    assert vals["p0"] == ref["p0"]


def test_zero_budget_returns_best(ridge):
    vals, rep = snap_parameters_jointly(
        NAMES,
        ridge["samples"],
        ridge["best"],
        dchi2_budget=0.0,
        residual_fn=ridge["residual"],
        params=ridge["params"],
    )
    assert ridge["chi2"](vals) == pytest.approx(ridge["chi2"](ridge["best"]), abs=1e-6)


# ---------------------------------------------------------------------------
# Chain length: one chain extended to convergence, resumed from HDF5
# ---------------------------------------------------------------------------


def test_chain_extended_to_convergence_and_resumed(ridge, tmp_path):
    pytest.importorskip("emcee")
    pytest.importorskip("h5py")
    import emcee

    from gasfir.retrieval import run_mcmc

    h5 = tmp_path / "chain.h5"
    kw = dict(n_steps=400, max_autocorr_loops=25, backend_path=h5, snap="none")
    fp, flat, lnp, sampler = run_mcmc(ridge["residual"], ridge["params"], **kw)
    n1 = sampler.iteration
    tau = np.max(sampler.get_autocorr_time(tol=0))
    assert n1 >= 50 * tau  # long enough, in one chain (no resets)
    assert emcee.backends.HDFBackend(str(h5), read_only=True).iteration == n1
    # posterior matches the exact Gaussian one
    exact = np.std(ridge["samples"], axis=0)
    assert np.allclose(np.std(flat, axis=0), exact, rtol=0.25)
    # best point reported (snap="none") is within the 1-σ joint region
    best = {n: fp[n].value for n in NAMES}
    assert ridge["chi2"](best) - ridge["chi2"](ridge["best"]) < 1.0
    # a second call continues the stored chain; it is converged, so no new steps
    _, _, _, s2 = run_mcmc(ridge["residual"], ridge["params"], **kw)
    assert s2.iteration == n1
