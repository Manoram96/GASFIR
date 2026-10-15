"""Sampling until the chain is long enough to believe, rather than to a count.

Before this, ``mcmc_nsteps`` was the whole run and nothing checked whether it
had been enough -- which is why "run it to 600 steps and see whether the
plateau rule held" had to be an experiment conducted by hand.  Now the step
count is a segment length, the chain is extended until ``N >= n_tau * tau``
with ``tau`` settled, and burn-in and thinning come from ``tau`` rather than
from a fixed fraction.

An analytic Gaussian posterior throughout, so the whole file runs in a couple
of seconds and can be run beside a live fit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir_jax.retrieval import (
    ChainWriter,
    Parameters,
    RetrievalConfig,
    autocorr_time,
    run_mcmc,
)


def _gaussian_problem(d=2):
    mu = np.array([0.5, -0.25, 1.0])[:d]
    s = np.array([0.2, 0.4, 0.1])[:d]

    def residual(values):
        x = jnp.array([values[f"p{i}"] for i in range(d)])
        return (x - jnp.asarray(mu)) / jnp.asarray(s)

    p = Parameters()
    for i in range(d):
        p.add(f"p{i}", float(mu[i]), vary=True, min=-5.0, max=5.0)
    return residual, p, mu, s


def _cfg(**kw):
    base = dict(
        mcmc_nsteps=60,
        # 32 is what the sampler picks by default for this d.  With 8 the
        # tau estimate is too noisy to settle, so the convergence test
        # would be measuring the test's own setup rather than the rule.
        mcmc_nwalkers=32,
        mcmc_seed=0,
        verbose=False,
    )
    base.update(kw)
    return RetrievalConfig(**base)


# --- the segment loop ------------------------------------------------------


def test_extension_is_off_when_asked_and_runs_exactly_nsteps():
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(residual, params, _cfg(mcmc_extend_chain=False))
    assert info["n_steps"] == 60
    assert info["n_segments"] == 1
    assert info["converged"] is False  # never tested, so never claimed


def test_extension_stops_at_max_segments():
    """An impossible target must terminate, and say it did not get there."""
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(mcmc_n_tau=1e9, mcmc_max_segments=3, mcmc_nsteps=40)
    with pytest.warns(RuntimeWarning, match="not converged"):
        _, info = run_mcmc(residual, params, cfg)
    assert info["n_segments"] == 3
    assert info["n_steps"] == 120
    assert not info["converged"]


def test_an_easy_posterior_converges_before_the_ceiling():
    """A 2-D Gaussian is about as easy as sampling gets: it should stop early."""
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(mcmc_nsteps=400, mcmc_n_tau=20.0, mcmc_max_segments=6)
    _, info = run_mcmc(residual, params, cfg)
    assert info["converged"]
    assert info["n_segments"] < 6
    assert info["n_steps"] >= 400


def test_convergence_requires_tau_to_have_settled_not_just_length():
    """N >= n_tau * tau alone is satisfiable against a tau still growing.

    With rtol = 0 the settling test can never pass, so a run that would
    otherwise converge on length must not.
    """
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(mcmc_nsteps=200, mcmc_n_tau=5.0, mcmc_tau_rtol=0.0, mcmc_max_segments=3)
    with pytest.warns(RuntimeWarning):
        _, info = run_mcmc(residual, params, cfg)
    assert not info["converged"]


def test_reported_length_matches_the_chain():
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(residual, params, _cfg(mcmc_nsteps=100, mcmc_max_segments=2))
    assert info["chain"].shape[0] == info["n_steps"]
    assert info["chain_lnprob"].shape[0] == info["n_steps"]


# --- tau-driven burn-in and thinning ---------------------------------------


def test_burn_and_thin_come_from_tau():
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(residual, params, _cfg(mcmc_nsteps=400, mcmc_max_segments=2))
    tau = np.asarray(info["autocorr_time"])
    assert np.all(np.isfinite(tau))
    assert info["burn"] == min(int(2 * np.max(tau)), info["n_steps"] // 2)
    assert info["thin"] == max(1, int(0.5 * np.min(tau)))


def test_burn_in_never_eats_the_whole_chain():
    """2*max(tau) on a short chain could exceed its length; it is capped."""
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(
        residual, params, _cfg(mcmc_nsteps=30, mcmc_max_segments=1, mcmc_n_tau=1e9)
    )
    assert info["burn"] <= info["n_steps"] // 2
    assert info["flat_samples"].shape[0] > 0


def test_fixed_burn_and_thin_when_auto_is_off():
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(
        mcmc_nsteps=100,
        mcmc_max_segments=1,
        mcmc_auto_burn_thin=False,
        mcmc_burn_fraction=0.4,
        mcmc_thin=3,
    )
    _, info = run_mcmc(residual, params, cfg)
    assert (info["burn"], info["thin"]) == (40, 3)


def test_auto_burn_thin_falls_back_when_tau_is_not_estimable():
    """A chain too short to measure must not silently get a nonsense burn-in."""
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(
        mcmc_nsteps=4,
        mcmc_max_segments=1,
        mcmc_extend_chain=False,
        mcmc_burn_fraction=0.5,
        mcmc_thin=2,
    )
    _, info = run_mcmc(residual, params, cfg)
    tau = info["autocorr_time"]
    if tau is None or not np.all(np.isfinite(tau)) or np.any(np.asarray(tau) <= 0):
        assert (info["burn"], info["thin"]) == (2, 2)


def test_autocorr_time_is_reported():
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(residual, params, _cfg(mcmc_nsteps=300, mcmc_max_segments=1))
    tau = np.asarray(info["autocorr_time"])
    assert tau.shape == (2,)
    # It must be the tau of the chain that was returned, not of a segment.
    assert np.allclose(tau, autocorr_time(info["chain"]))


# --- resuming --------------------------------------------------------------


def test_chain_writer_resumes_an_existing_file(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "c"
    with ChainWriter(path, 4, 2, flush_every=1) as w:
        for _ in range(5):
            w.append(np.zeros((4, 2)), np.zeros(4))
    assert w.resumed_from == 0
    with ChainWriter(path, 4, 2, flush_every=1, resume=True) as w2:
        assert w2.resumed_from == 5
        w2.append(np.ones((4, 2)), np.ones(4))
    with h5py.File(path.with_suffix(".h5"), "r") as f:
        assert f["chain"].shape == (6, 4, 2)
        assert np.allclose(f["chain"][-1], 1.0)


def test_chain_writer_does_not_resume_a_mismatched_shape(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "c"
    with ChainWriter(path, 4, 2, flush_every=1) as w:
        w.append(np.zeros((4, 2)), np.zeros(4))
    # A different walker count is a different chain, so it must start over
    # rather than concatenate two incompatible halves.
    with ChainWriter(path, 8, 2, flush_every=1, resume=True) as w2:
        assert w2.resumed_from == 0


def test_resume_without_an_existing_chain_starts_fresh(tmp_path):
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(
        mcmc_nsteps=20,
        mcmc_max_segments=1,
        mcmc_extend_chain=False,
        output_dir=str(tmp_path),
        medium_name="H",
        mcmc_resume=True,
    )
    _, info = run_mcmc(residual, params, cfg)
    assert info["resumed_from"] == 0
    assert info["n_steps"] == 20


def test_rerunning_with_resume_extends_the_same_chain(tmp_path):
    """The point of the whole feature: an unconverged run is recoverable."""
    pytest.importorskip("h5py")
    residual, params, _, _ = _gaussian_problem()
    common = dict(
        mcmc_nsteps=40,
        mcmc_max_segments=1,
        mcmc_extend_chain=False,
        output_dir=str(tmp_path),
        medium_name="H",
    )
    _, first = run_mcmc(residual, params, _cfg(**common))
    _, second = run_mcmc(residual, params, _cfg(mcmc_resume=True, **common))
    assert first["resumed_from"] == 0
    assert second["resumed_from"] == 40
    # 40 loaded + 40 new, and the loaded half is unchanged.
    assert second["n_steps"] == 80
    assert second["n_steps_drawn"] == 40
    assert np.allclose(second["chain"][:40], first["chain"])


def test_a_resumed_run_does_not_replay_the_same_random_stream(tmp_path):
    """Reusing PRNGKey(seed) would correlate the new half with the old one."""
    pytest.importorskip("h5py")
    residual, params, _, _ = _gaussian_problem()
    common = dict(
        mcmc_nsteps=40,
        mcmc_max_segments=1,
        mcmc_extend_chain=False,
        output_dir=str(tmp_path),
        medium_name="H",
    )
    _, first = run_mcmc(residual, params, _cfg(**common))
    _, second = run_mcmc(residual, params, _cfg(mcmc_resume=True, **common))
    assert not np.allclose(second["chain"][40:], first["chain"])
