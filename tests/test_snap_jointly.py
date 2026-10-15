"""Joint rounding on a correlated ridge.

The point of these tests is the *contrast*: on a correlated posterior,
independent per-parameter rounding stays inside every marginal interval and
still leaves the fit, because the marginals describe the bounding box rather
than the region.  ``test_independent_rounding_falls_off_the_ridge`` is the
failing case; everything else checks that the joint version does not.

The ridge here is deliberately the one this package actually has: a0 and a4 are
correlated at 0.98, determined far better in the combination
``0.483*log10(a0) - 0.876*a4`` than individually.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.retrieval import (
    Parameters,
    RetrievalConfig,
    cleanest_value,
    format_snap_report,
    snap_jointly,
)

# A sharp ridge: tight along u = x - 2y, loose across it.
# rho 0.999 rather than the 0.98 this package measures between a0 and a4:
# the effect is the same but large enough to assert on without the
# assertion being a statement about floating-point noise.
RHO = 0.999
S0, S1 = 0.40, 0.20
COV = np.array(
    [[S0**2, RHO * S0 * S1], [RHO * S0 * S1, S1**2]],
    dtype=float,
)
X_BEST = np.array([3.1416, 1.4142])


def _params(values=X_BEST, lo=-50.0, hi=50.0):
    p = Parameters()
    for nm, v in zip(("x", "y"), values):
        p.add(nm, float(v), min=lo, max=hi)
    return p


def _quadratic_residual(cov=COV, x_best=X_BEST):
    """A residual whose chi2 is exactly the Mahalanobis distance on `cov`.

    Factorising the inverse covariance as L L^T and returning L^T (x - x_best)
    gives sum(r^2) = (x-x_best)^T cov^-1 (x-x_best), so chi2 increases are
    known in closed form and the test asserts against arithmetic rather than
    against whatever the optimiser happened to produce.

    Written in ``jnp`` because the polish step traces it under ``jit``.
    """
    L = jnp.asarray(np.linalg.cholesky(np.linalg.inv(cov)))
    xb = jnp.asarray(x_best)

    def residual(values: dict):
        d = jnp.stack([values["x"], values["y"]]).astype(jnp.float64) - xb
        return L.T @ d

    return residual


def _chi2(values_vec) -> float:
    d = np.asarray(values_vec, dtype=float) - X_BEST
    return float(d @ np.linalg.inv(COV) @ d)


# --- the bug being fixed ---------------------------------------------------


def test_independent_rounding_falls_off_the_ridge():
    """Each value inside its own 1-sigma interval, the pair far outside.

    This is legacy's SiO2_TBmBJ failure (chi2 12.2 -> 278) in miniature, and
    the reason snap_mode defaults to "joint".
    """
    marg = np.sqrt(np.diag(COV))
    indep = np.array(
        [cleanest_value(X_BEST[i], marg[i]) for i in range(2)], dtype=float
    )
    # Each one is individually defensible...
    assert np.all(np.abs(indep - X_BEST) <= marg + 1e-12)
    # ...and together they are nowhere near the joint 1-sigma region.
    assert _chi2(indep) > 30.0


# --- joint snapping --------------------------------------------------------


@pytest.mark.parametrize("budget", [0.25, 1.0])
def test_joint_rounding_stays_within_budget(budget):
    out, rep = snap_jointly(
        _params(),
        COV,
        residual_fn=_quadratic_residual(),
        config=RetrievalConfig(lm_max_iter=40),
        dchi2_budget=budget,
    )
    assert rep["accepted"], rep
    assert rep["mode"] == "profile"
    assert rep["dchi2"] <= 2.0 * budget + 1e-8
    # And the exact chi2 agrees with the report, so "accepted" means something.
    assert _chi2(out.to_vector()) == pytest.approx(rep["dchi2"], abs=1e-6)


def test_joint_beats_independent_on_the_same_ridge():
    out, rep = snap_jointly(
        _params(),
        COV,
        residual_fn=_quadratic_residual(),
        config=RetrievalConfig(lm_max_iter=40),
    )
    marg = np.sqrt(np.diag(COV))
    indep = np.array(
        [cleanest_value(X_BEST[i], marg[i]) for i in range(2)], dtype=float
    )
    assert _chi2(out.to_vector()) < _chi2(indep) / 10.0


def test_smaller_budget_keeps_more_significant_figures():
    """The aggressiveness dial has to actually be less aggressive."""

    def n_digits(v: float) -> int:
        s = f"{v:.12g}".lstrip("-").replace(".", "").lstrip("0")
        return len(s.rstrip("0")) or 1

    tight, _ = snap_jointly(
        _params(), COV, residual_fn=_quadratic_residual(), dchi2_budget=0.01
    )
    loose, _ = snap_jointly(
        _params(), COV, residual_fn=_quadratic_residual(), dchi2_budget=1.0
    )
    assert sum(map(n_digits, tight.to_vector())) >= sum(
        map(n_digits, loose.to_vector())
    )
    assert _chi2(tight.to_vector()) <= _chi2(loose.to_vector()) + 1e-9


def test_gaussian_mode_needs_no_model():
    """Without a residual function it must still work, from the chain alone."""
    out, rep = snap_jointly(_params(), COV)
    assert rep["mode"] == "gaussian"
    assert rep["accepted"]
    assert np.isnan(rep["chi2_best"])  # no model was evaluated
    assert len(out.free_names) == 2


def test_rounding_is_reported_per_parameter():
    _, rep = snap_jointly(_params(), COV, residual_fn=_quadratic_residual())
    assert [r["name"] for r in rep["rows"]] == ["x", "y"] or [
        r["name"] for r in rep["rows"]
    ] == ["y", "x"]
    for r in rep["rows"]:
        assert r["sigma_cond"] > 0
        assert set(r) == {"name", "best", "centre", "sigma_cond", "value"}


def test_least_constrained_is_rounded_first():
    """Default order is by sigma/|value|, which here puts y first."""
    rel = np.sqrt(np.diag(COV)) / np.abs(X_BEST)
    expected = ("x", "y")[int(np.argmax(rel))]
    _, rep = snap_jointly(_params(), COV, residual_fn=_quadratic_residual())
    assert rep["rows"][0]["name"] == expected == "y"


def test_explicit_order_is_honoured():
    _, rep = snap_jointly(
        _params(), COV, residual_fn=_quadratic_residual(), order=["y", "x"]
    )
    assert [r["name"] for r in rep["rows"]] == ["y", "x"]


# --- refusing to round -----------------------------------------------------


def test_zero_budget_rounds_nothing_and_says_so_by_accepting():
    """A budget of 0 is "do not round", not a failure: nothing moves, at no cost."""
    p = _params()
    out, rep = snap_jointly(
        p, COV, residual_fn=_quadratic_residual(), dchi2_budget=0.0, max_retries=1
    )
    assert rep["accepted"] and rep["dchi2"] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(out.to_vector(), p.to_vector())


def test_an_overstated_covariance_is_refused_rather_than_rounded():
    """When the conditional interval is too wide, give up instead of rounding.

    The covariance is only a guide to how far a value may move.  Hand in one
    that overstates the uncertainty 100-fold in sigma -- an unconverged chain
    does exactly this -- and the intervals are wide enough to swallow tidy
    values that are nowhere near the optimum.  The chi2 check is what catches
    it, and after the halvings fail the unrounded values must come back.
    """
    p = _params()
    out, rep = snap_jointly(
        p,
        1e4 * COV,
        residual_fn=_quadratic_residual(),
        config=RetrievalConfig(lm_max_iter=40),
    )
    assert not rep["accepted"]
    assert "unrounded" in rep["reason"]
    assert np.allclose(out.to_vector(), p.to_vector())
    assert rep["dchi2"] == 0.0  # the cost of what was *returned*, not of the try


def test_no_covariance_rounds_nothing():
    """Falling back to the marginal interval here would reintroduce the bug."""
    p = _params()
    out, rep = snap_jointly(p, None, residual_fn=_quadratic_residual())
    assert not rep["accepted"] and "covariance" in rep["reason"]
    assert np.allclose(out.to_vector(), p.to_vector())


def test_wrong_shaped_covariance_rounds_nothing():
    out, rep = snap_jointly(_params(), np.eye(3), residual_fn=_quadratic_residual())
    assert not rep["accepted"] and "covariance" in rep["reason"]


def test_nonfinite_covariance_rounds_nothing():
    bad = COV.copy()
    bad[0, 1] = np.nan
    _, rep = snap_jointly(_params(), bad)
    assert not rep["accepted"] and "covariance" in rep["reason"]


def test_no_free_parameters():
    p = _params()
    for k in ("x", "y"):
        p[k].vary = False
    out, rep = snap_jointly(p, COV)
    assert not rep["accepted"] and rep["reason"] == "no free parameters"
    assert out is p


def test_singular_covariance_is_survivable():
    """A perfectly degenerate pair is the limit of the case this exists for."""
    sing = np.array([[1.0, 1.0], [1.0, 1.0]])
    _, rep = snap_jointly(_params(), sing)
    assert np.isfinite(rep["dchi2"])


# --- invariants ------------------------------------------------------------


def test_bounds_are_respected():
    p = _params(lo=3.0, hi=3.2)  # a box far tighter than the rounding interval
    out, _ = snap_jointly(p, COV, residual_fn=_quadratic_residual())
    assert 3.0 <= out["x"].value <= 3.2


def test_error_bars_survive_rounding():
    p = _params()
    p["x"].stderr, p["y"].stderr = 0.4, 0.2
    out, _ = snap_jointly(p, COV, residual_fn=_quadratic_residual())
    assert (out["x"].stderr, out["y"].stderr) == (0.4, 0.2)


def test_input_is_not_mutated():
    p = _params()
    before = p.to_vector().copy()
    snap_jointly(p, COV, residual_fn=_quadratic_residual())
    assert np.allclose(p.to_vector(), before)


def test_reference_value_is_kept_when_it_survives():
    """A published constant inside the interval is preferred to a rounding.

    Checked on an uncorrelated covariance, where the conditional interval is
    the marginal one and no re-optimisation moves the centre -- so this tests
    that `reference` reaches `cleanest_value`, and nothing else.
    """
    diag = np.diag(np.diag(COV))
    out, _ = snap_jointly(
        _params(),
        diag,
        residual_fn=_quadratic_residual(cov=diag),
        reference={"x": 3.0},
        dchi2_budget=1.0,
    )
    assert out["x"].value == pytest.approx(3.0, abs=1e-9)


def test_reference_outside_the_conditional_interval_is_not_kept():
    """On the ridge, 3.0 is 40 in chi2 away -- being published does not save it."""
    out, _ = snap_jointly(
        _params(), COV, residual_fn=_quadratic_residual(), reference={"x": 3.0}
    )
    assert out["x"].value != pytest.approx(3.0, abs=1e-3)


# --- reporting -------------------------------------------------------------


def test_format_snap_report_renders():
    _, rep = snap_jointly(_params(), COV, residual_fn=_quadratic_residual())
    text = format_snap_report(rep)
    assert "Joint snapping" in text and "sigma_cond" in text
    assert "accepted" in text
    for r in rep["rows"]:
        assert r["name"] in text


def test_format_snap_report_handles_nothing_rounded():
    _, rep = snap_jointly(_params(), None)
    assert "nothing rounded" in format_snap_report(rep)
