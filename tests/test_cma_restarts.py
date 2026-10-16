"""CMA-ES restarts: the mechanism that makes a wide bound usable.

The finding these guard is counter-intuitive enough to be worth stating: a wide
box does not blunt CMA-ES's *resolution* -- step-size adaptation is
scale-invariant, so width costs only a logarithmic number of generations.  What
a wide box does is make a single run unreliable, and running it ten times
longer does not fix that.  Restarts do.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.retrieval import Parameters, RetrievalConfig, run_global_search


def _multimodal():
    """A narrow valley with a ripple on it: two basins, far apart in chi2.

    Small enough to run in a second, but unlike a quadratic it can actually
    distinguish a reliable search from a lucky one.
    """

    def residual(v):
        a0, a1, a2, a3 = v["a0"], v["a1"], v["a2"], v["a3"]
        return (
            jnp.stack(
                [
                    10.0 * (a1 - (a0 / 3.0) ** 2),
                    1.0 - a0 / 3.0,
                    0.3 * jnp.sin(3.0 * a0) + 0.3 * jnp.sin(3.0 * a1),
                    a2 - 2.0,
                    a3 + 0.5,
                ]
            )
            * 10.0
        )

    return residual


def _params(lo=1e-3, hi=1e3):
    p = Parameters()
    p.add("a0", 1.0, min=lo, max=hi)
    for n, v in (("a1", 1.0), ("a2", 1.0), ("a3", 0.0)):
        p.add(n, v, min=-50.0, max=50.0)
    return p


def _median_chi2(n_trials=5, **kw):
    out = []
    for seed in range(1, n_trials + 1):
        _, info = run_global_search(
            _multimodal(),
            _params(),
            RetrievalConfig(cma_seed=seed, verbose=False, **kw),
        )
        out.append(info["chi2"])
    return float(np.median(out)), out


# --- the headline ----------------------------------------------------------


@pytest.mark.slow
def test_restarts_improve_the_median_not_just_the_best():
    """A single run finds the good basin occasionally; restarts find it
    typically.  Asserted on the median, because the best of a few runs is
    luck and the median is the thing that changed."""
    single, _ = _median_chi2(cma_restarts=0)
    restarted, _ = _median_chi2(cma_restarts=9)
    assert restarted < single / 10.0, (single, restarted)


# --- plumbing, fast --------------------------------------------------------


def test_zero_restarts_is_exactly_the_single_run():
    """No wrapper overhead and no extra keys when the feature is off."""
    cfg = RetrievalConfig(cma_seed=3, verbose=False, cma_restarts=0)
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert "restarts" not in info
    assert info["method"] == "cma"


def test_restart_bookkeeping():
    cfg = RetrievalConfig(cma_seed=3, verbose=False, cma_restarts=2)
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert len(info["restarts"]) == 3
    assert info["n_restarts"] == 2
    assert 0 <= info["restart_won"] < 3
    # The winner must be the best of them, and the reported chi2 must be its.
    assert info["chi2"] == pytest.approx(min(info["restarts"]))
    assert info["chi2"] == pytest.approx(info["restarts"][info["restart_won"]])


def test_total_evaluations_are_summed_across_restarts():
    one = run_global_search(
        _multimodal(), _params(), RetrievalConfig(cma_seed=3, cma_restarts=0)
    )[1]["n_eval"]
    three = run_global_search(
        _multimodal(), _params(), RetrievalConfig(cma_seed=3, cma_restarts=2)
    )[1]["n_eval"]
    assert three > one


def test_restarts_never_return_worse_than_the_first_run():
    """Keeping the best is the whole contract."""
    first = run_global_search(
        _multimodal(), _params(), RetrievalConfig(cma_seed=5, cma_restarts=0)
    )[1]["chi2"]
    best = run_global_search(
        _multimodal(), _params(), RetrievalConfig(cma_seed=5, cma_restarts=3)
    )[1]["chi2"]
    assert best <= first + 1e-9


def test_seeds_differ_between_restarts():
    """Identical seeds would make every restart the same run."""
    cfg = RetrievalConfig(cma_seed=3, verbose=False, cma_restarts=3)
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert len(set(np.round(info["restarts"], 12))) > 1


def test_seed_zero_is_not_propagated():
    """cma reads a seed of 0 as the clock; the loop must not hand it one."""
    cfg = RetrievalConfig(cma_seed=0, verbose=False, cma_restarts=1)
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert len(info["restarts"]) == 2


@pytest.mark.parametrize("mode", ["sample", "best"])
def test_both_restart_modes_run(mode):
    cfg = RetrievalConfig(
        cma_seed=3, verbose=False, cma_restarts=2, cma_restart_from=mode
    )
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert len(info["restarts"]) == 3


def test_unknown_restart_mode_is_rejected():
    cfg = RetrievalConfig(cma_seed=3, cma_restarts=1, cma_restart_from="nope")
    with pytest.raises(ValueError, match="cma_restart_from"):
        run_global_search(_multimodal(), _params(), cfg)


def test_log_sampled_restarts_run():
    cfg = RetrievalConfig(
        cma_seed=3, verbose=False, cma_restarts=2, cma_log_params=("a0",)
    )
    _, info = run_global_search(_multimodal(), _params(), cfg)
    assert len(info["restarts"]) == 3


def test_popsize_factor_changes_the_population():
    """Guards the default being 1.0: growth was measured to hurt, because the
    eval budget is per restart and a bigger population gets fewer generations."""
    assert RetrievalConfig().cma_restart_popsize_factor == 1.0
    small = run_global_search(
        _multimodal(),
        _params(),
        RetrievalConfig(cma_seed=3, cma_restarts=1, cma_popsize_factor=1.0),
    )[1]
    big = run_global_search(
        _multimodal(),
        _params(),
        RetrievalConfig(cma_seed=3, cma_restarts=1, cma_popsize_factor=4.0),
    )[1]
    assert big["n_generations"] < small["n_generations"]


def test_restarts_are_reproducible():
    def run():
        return run_global_search(
            _multimodal(),
            _params(),
            RetrievalConfig(cma_seed=11, verbose=False, cma_restarts=2),
        )[1]["restarts"]

    assert run() == pytest.approx(run())


def test_each_restart_logs_its_parameters(capsys):
    """The log must show every restart's best point, not only the winner's."""
    cfg = RetrievalConfig(cma_seed=3, verbose=True, cma_restarts=2, cma_maxfevals=60)
    run_global_search(_multimodal(), _params(), cfg)
    lines = [
        ln
        for ln in capsys.readouterr().out.splitlines()
        if ln.startswith("    [cma]   a0=")
    ]
    assert len(lines) == 3
    assert all(f"{n}=" in ln for ln in lines for n in ("a0", "a1", "a2", "a3"))


# --- the plateau stop -------------------------------------------------------


def test_default_plateau_window_is_60_generations_for_3000_evals():
    from gasfir_jax.retrieval import PLATEAU_THR, default_plateau_window

    assert PLATEAU_THR == pytest.approx(1e-3)
    assert default_plateau_window(3000) == 60
    assert default_plateau_window(500) == 50  # never shorter than 50


def test_steady_slow_progress_is_not_a_plateau():
    """0.41 % over 30 generations stopped a real Si run; under the 0.1 %-over-60
    rule a sequence improving like that keeps going."""
    from gasfir_jax.retrieval import PLATEAU_THR, default_plateau_window

    win = default_plateau_window(3000)
    per_gen = 0.0041 / 30
    assert (1 - per_gen) ** win < 1 - PLATEAU_THR
