"""How strictly bounds are obeyed: hard walls, soft tapers, or ignored.

A hard bound asserts a value is *impossible*, which is rarely what is meant.
Where a limit is physical -- ``a1 > 0`` is ``0/0`` at ``T = 0`` -- it must stay
hard.  Where it is a guess about a plausible range, a taper lets the data argue
with it, and lets the result show that it did.

The taper is added as extra *residual rows*, so every phase optimises and samples
the same function and the three cannot disagree.  Analytic residuals throughout,
so these run in milliseconds.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.retrieval import (
    Parameters,
    RetrievalConfig,
    apply_bound_taper,
    bound_penalty_rows,
    run_global_search,
    run_local_polish,
    run_mcmc,
)


def _pulled_problem(target=3.0, lo=-5.0, hi=1.0):
    """A least-squares problem whose optimum lies *outside* the upper bound."""
    def residual(v):
        return jnp.array([(v["p0"] - target) / 0.1])

    p = Parameters()
    p.add("p0", 0.0, vary=True, min=lo, max=hi)
    return residual, p, target


# --- the penalty ------------------------------------------------------------


def test_penalty_is_zero_inside_the_bounds():
    lo, hi, t = np.array([0.0]), np.array([10.0]), np.array([1.0])
    assert bound_penalty_rows(np.array([5.0]), lo, hi, t) == pytest.approx(0.0)


def test_penalty_grows_linearly_in_units_of_the_taper():
    """One taper past the edge costs 1 in chi2, two cost 4, three cost 9."""
    lo, hi, t = np.array([0.0]), np.array([10.0]), np.array([2.0])
    for k in (1.0, 2.0, 3.0):
        row = bound_penalty_rows(np.array([10.0 + k * 2.0]), lo, hi, t)
        assert row[0] == pytest.approx(k)
        assert float(row[0] ** 2) == pytest.approx(k ** 2)


def test_penalty_applies_below_the_lower_bound_too():
    lo, hi, t = np.array([0.0]), np.array([10.0]), np.array([0.5])
    assert bound_penalty_rows(np.array([-1.0]), lo, hi, t)[0] == pytest.approx(2.0)


@pytest.mark.parametrize("taper", [0.0, np.inf, -1.0])
def test_no_rows_for_hard_or_ignored_bounds(taper):
    """taper 0 is a wall and inf is no bound; neither contributes a penalty."""
    rows = bound_penalty_rows(np.array([99.0]), np.array([0.0]),
                              np.array([1.0]), np.array([taper]))
    assert rows.size == 0


def test_only_tapered_parameters_contribute_rows():
    x = np.array([99.0, 99.0, 99.0])
    lo = np.zeros(3)
    hi = np.ones(3)
    rows = bound_penalty_rows(x, lo, hi, np.array([0.0, 1.0, np.inf]))
    assert rows.shape == (1,)


# --- the soft box -----------------------------------------------------------


def test_search_bounds_widen_by_three_tapers():
    p = Parameters()
    p.add("a", 0.0, vary=True, min=0.0, max=10.0, taper=2.0)
    lo, hi = p.search_bounds()
    assert (lo[0], hi[0]) == (-6.0, 16.0)


def test_search_bounds_unchanged_for_a_hard_bound():
    p = Parameters()
    p.add("a", 0.0, vary=True, min=0.0, max=10.0)
    assert p.search_bounds() == pytest.approx(p.bounds())


def test_infinite_taper_removes_the_bound():
    p = Parameters()
    p.add("a", 0.0, vary=True, min=0.0, max=10.0, taper=np.inf)
    lo, hi = p.search_bounds()
    assert lo[0] == -np.inf and hi[0] == np.inf


# --- apply_bound_taper ------------------------------------------------------


def test_apply_taper_as_a_fraction_of_the_box():
    p = Parameters()
    p.add("a", 0.0, vary=True, min=-5.0, max=5.0)
    p.add("b", 0.0, vary=True, min=0.0, max=1.0)
    out = apply_bound_taper(p, 0.1)
    assert out["a"].taper == pytest.approx(1.0)     # 10% of 10
    assert out["b"].taper == pytest.approx(0.1)     # 10% of 1
    assert p["a"].taper == 0.0                      # original untouched


def test_apply_taper_can_spare_a_physical_limit():
    """a1 > 0 must stay hard however loose the rest is."""
    p = Parameters()
    p.add("a1", 1.0, vary=True, min=1e-6, max=20.0)
    p.add("a2", 1.0, vary=True, min=-5.0, max=20.0)
    out = apply_bound_taper(p, 0.1, only=["a2"])
    assert out["a1"].taper == 0.0
    assert out["a2"].taper > 0.0


# --- end to end -------------------------------------------------------------


def test_hard_bound_pins_the_optimum_at_the_wall():
    residual, params, target = _pulled_problem()
    out, _ = run_local_polish(residual, params,
                             RetrievalConfig(verbose=False))
    assert out["p0"].value == pytest.approx(1.0, abs=1e-6)      # the bound


def test_tapered_bound_lets_the_data_pull_past_it():
    residual, params, target = _pulled_problem()
    soft = apply_bound_taper(params, 0.5)        # taper = 0.5 * 6 = 3.0
    out, _ = run_local_polish(residual, soft, RetrievalConfig(verbose=False))
    # Balance: data pulls to 3.0 with weight 1/0.1, prior to 1.0 with 1/3.0.
    assert out["p0"].value > 1.0 + 1e-3, "taper did not let it past the bound"
    assert out["p0"].value < target + 1e-6, "overshot the data optimum"


def test_a_stricter_taper_stays_closer_to_the_bound():
    """The dial must actually be a dial."""
    residual, params, _ = _pulled_problem()
    vals = []
    for frac in (0.05, 0.2, 1.0):
        out, _ = run_local_polish(residual,
                                  apply_bound_taper(params, frac),
                                  RetrievalConfig(verbose=False))
        vals.append(out["p0"].value)
    assert vals[0] < vals[1] < vals[2], vals


def test_global_search_can_cross_a_tapered_bound():
    residual, params, target = _pulled_problem()
    soft = apply_bound_taper(params, 0.5)
    out, _ = run_global_search(residual, soft,
                               RetrievalConfig(cma_maxfevals=300, cma_seed=0,
                                               verbose=False))
    assert out["p0"].value > 1.0


def test_sampler_posterior_extends_past_a_tapered_bound():
    residual, params, target = _pulled_problem()
    soft = apply_bound_taper(params, 0.5)
    _, info = run_mcmc(residual, soft,
                       RetrievalConfig(mcmc_nsteps=300, mcmc_nwalkers=12,
                                       mcmc_seed=0, mcmc_thin=1,
                                       verbose=False))
    flat = np.asarray(info["flat_samples"])[:, 0]
    assert np.mean(flat > 1.0) > 0.5, "posterior did not cross the bound"


def test_zero_taper_reproduces_hard_bound_behaviour():
    """The default must be exactly what it was before this feature existed."""
    residual, params, _ = _pulled_problem()
    a, _ = run_local_polish(residual, params, RetrievalConfig(verbose=False))
    b, _ = run_local_polish(residual, apply_bound_taper(params, 0.0),
                            RetrievalConfig(verbose=False))
    assert a["p0"].value == pytest.approx(b["p0"].value)
