"""Sampler progress reporting and chain checkpointing.

Sampling is the longest phase in the pipeline, and it used to emit nothing
between "started" and "finished" while writing nothing to disk.  A run observed
for 2h41m had no observable state at all -- a healthy sampler was
indistinguishable from a hung one, and a crash at the last step would have
discarded everything.

An analytic Gaussian posterior, so these run in well under a second and can be
run beside a live fit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.retrieval import (
    ChainWriter,
    Parameters,
    RetrievalConfig,
    run_mcmc,
)


def _gaussian_problem(d=3):
    """residual = (x - mu)/s, so the posterior is a known Gaussian."""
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
    # Extension and tau-driven burn-in are switched off here on purpose: these
    # tests are about progress output and checkpointing, so they want exactly
    # mcmc_nsteps steps and exactly the burn/thin they ask for.  The extension
    # behaviour itself is tested in test_mcmc_convergence.py.
    base = dict(
        mcmc_nsteps=20,
        mcmc_nwalkers=8,
        mcmc_seed=0,
        mcmc_burn_fraction=0.25,
        mcmc_thin=1,
        mcmc_extend_chain=False,
        mcmc_auto_burn_thin=False,
        verbose=True,
    )
    base.update(kw)
    return RetrievalConfig(**base)


# --- progress reporting ----------------------------------------------------


def test_progress_lines_are_emitted(capsys):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(mcmc_progress_every=5))
    out = capsys.readouterr().out
    steps = [ln for ln in out.splitlines() if "[mcmc] segment" in ln and "step" in ln]
    assert steps, out
    # every 5 of 20, plus the final step
    assert len(steps) >= 4
    assert "accept" in steps[0] and "eta" in steps[0]


def test_progress_reports_the_final_step(capsys):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(mcmc_nsteps=7, mcmc_progress_every=100))
    out = capsys.readouterr().out
    # Even with a huge interval the last step must report, so a finished run
    # never ends on silence.
    assert "step    7/7" in out, out


def test_quiet_when_not_verbose(capsys):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(verbose=False))
    assert "[mcmc]" not in capsys.readouterr().out


def test_header_says_where_the_chain_goes(capsys, tmp_path):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(output_dir=str(tmp_path), medium_name="X"))
    out = capsys.readouterr().out
    assert "checkpointing to" in out and "walkers x" in out


def test_header_says_when_it_is_not_checkpointing(capsys):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(output_dir=None))
    assert "not checkpointed" in capsys.readouterr().out


# --- checkpointing ---------------------------------------------------------


def test_chain_is_written_to_disk(tmp_path):
    residual, params, _, _ = _gaussian_problem()
    _, info = run_mcmc(
        residual,
        params,
        _cfg(
            output_dir=str(tmp_path), medium_name="H", mcmc_flush_every=3, verbose=False
        ),
    )
    written = list(tmp_path.glob("chain_H.*"))
    assert written, list(tmp_path.iterdir())
    assert written[0].stat().st_size > 0
    assert info["n_steps"] == 20


def test_checkpoint_contents_match_the_returned_chain(tmp_path):
    residual, params, _, _ = _gaussian_problem()
    cfg = _cfg(
        output_dir=str(tmp_path),
        medium_name="H",
        mcmc_flush_every=3,
        verbose=False,
        mcmc_burn_fraction=0.0,
        mcmc_thin=1,
    )
    _, info = run_mcmc(residual, params, cfg)
    path = next(iter(tmp_path.glob("chain_H.*")))
    if path.suffix == ".npz":
        with np.load(path) as z:
            chain = z["chain"]
    else:
        import h5py

        with h5py.File(path, "r") as h:
            chain = h["chain"][...]
    assert chain.shape == (cfg.mcmc_nsteps, cfg.mcmc_nwalkers, 3)
    # The flattened samples the run returned are the same rows.
    assert np.allclose(
        np.sort(chain.reshape(-1, 3), axis=0),
        np.sort(np.asarray(info["flat_samples"]), axis=0),
    )


def test_partial_chain_survives_a_crash(tmp_path):
    """The point of checkpointing: a run that dies still leaves its chain."""
    residual, params, _, _ = _gaussian_problem()
    calls = {"n": 0}
    real = run_mcmc.__globals__["_stretch_step"]

    def exploding(*a, **kw):
        calls["n"] += 1
        if calls["n"] > 8:
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    run_mcmc.__globals__["_stretch_step"] = exploding
    try:
        with pytest.raises(RuntimeError, match="simulated crash"):
            run_mcmc(
                residual,
                params,
                _cfg(
                    output_dir=str(tmp_path),
                    medium_name="H",
                    mcmc_flush_every=2,
                    verbose=False,
                ),
            )
    finally:
        run_mcmc.__globals__["_stretch_step"] = real
    written = list(tmp_path.glob("chain_H.*"))
    assert written, "crash left no chain on disk"
    assert written[0].stat().st_size > 0


# --- the writer itself -----------------------------------------------------


def test_writer_close_without_samples_does_not_raise(tmp_path):
    """Regression: the npz path called np.stack([]) and blew up."""
    with ChainWriter(tmp_path / "empty", n_walkers=4, n_dim=2) as w:
        pass
    assert w.backend in {"hdf5", "npz"}


def test_writer_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=(4, 2)) for _ in range(7)]
    ls = [rng.normal(size=4) for _ in range(7)]
    with ChainWriter(tmp_path / "c", 4, 2, flush_every=3) as w:
        for x, lp in zip(xs, ls):
            w.append(x, lp)
    path = next(iter(tmp_path.glob("c.*")))
    if path.suffix == ".npz":
        with np.load(path) as z:
            chain = z["chain"]
    else:
        import h5py

        with h5py.File(path, "r") as h:
            chain = h["chain"][...]
    assert chain.shape == (7, 4, 2)
    assert np.allclose(chain, np.stack(xs))


# --- the sampler still samples --------------------------------------------


def test_posterior_is_recovered():
    """Guards against the logging changes perturbing the sampler itself."""
    residual, params, mu, s = _gaussian_problem()
    out, info = run_mcmc(
        residual,
        params,
        _cfg(
            mcmc_nsteps=400,
            mcmc_nwalkers=16,
            mcmc_burn_fraction=0.3,
            mcmc_thin=1,
            verbose=False,
        ),
    )
    got = np.array([out[f"p{i}"].value for i in range(3)])
    err = np.array([out[f"p{i}"].stderr for i in range(3)])
    assert np.allclose(got, mu, atol=0.15 * s.max() + 0.05)
    # Width within a factor of two of the true sigma.
    assert np.all(err > 0.4 * s) and np.all(err < 2.5 * s)
    assert 0.05 < info["acceptance_fraction"] < 0.95


# --- unbounded sampling ----------------------------------------------------


def test_unbounded_sampling_leaves_the_box():
    """A bound is a prior to a sampler.  Where the likelihood already falls off,
    the box only truncates the marginal and understates sigma."""
    residual, params, mu, s = _gaussian_problem()
    # Box the first parameter well below its true value, then unbox it.
    params["p0"].min, params["p0"].max = -5.0, 0.1  # true mu[0] = 0.5
    boxed, _ = run_mcmc(
        residual,
        params,
        _cfg(mcmc_nsteps=300, mcmc_nwalkers=16, verbose=False, mcmc_unbounded=False),
    )
    free_, _ = run_mcmc(
        residual,
        params,
        _cfg(mcmc_nsteps=300, mcmc_nwalkers=16, verbose=False, mcmc_unbounded=True),
    )
    # Boxed: pinned under the wall.  Unbounded: recovers the true value.
    assert boxed["p0"].value <= 0.1
    assert abs(free_["p0"].value - mu[0]) < 0.15
    assert free_["p0"].value > 0.1


def test_sampling_is_unbounded_by_default():
    """The box steers the optimisers; the posterior is what the sampler finds."""
    from gasfir.retrieval import RetrievalConfig

    assert RetrievalConfig().mcmc_unbounded


def test_unbounded_still_rejects_non_finite():
    """Removing the box must not admit regions that cannot be evaluated."""

    def residual(values):
        x = jnp.array([values["p0"]])
        return jnp.where(x[0] > 1.0, jnp.nan, (x - 0.0) / 0.2)

    p = Parameters()
    p.add("p0", 0.0, vary=True, min=-5.0, max=5.0)
    out, info = run_mcmc(
        residual,
        p,
        _cfg(mcmc_nsteps=200, mcmc_nwalkers=8, verbose=False, mcmc_unbounded=True),
    )
    assert np.all(np.isfinite(np.asarray(info["flat_samples"])))
    assert np.max(np.asarray(info["flat_samples"])) <= 1.0 + 1e-9


def test_header_states_whether_it_is_boxed(capsys):
    residual, params, _, _ = _gaussian_problem()
    run_mcmc(residual, params, _cfg(mcmc_unbounded=True))
    assert "unbounded (likelihood only)" in capsys.readouterr().out


def test_npz_chain_writer_flushes_every_flush_every_steps(tmp_path, monkeypatch):
    """The npz fallback rewrites its checkpoint on schedule, not every step."""
    w = ChainWriter(tmp_path / "npz", 4, 2, flush_every=3)
    if w._h5 is not None:
        w._h5.close()
        w._h5 = None
    calls = []
    monkeypatch.setattr(np, "savez_compressed", lambda *a, **k: calls.append(k))
    for i in range(10):
        w.append(np.full((4, 2), float(i)), np.zeros(4))
    assert len(calls) == 3  # after steps 3, 6, 9
    w.close()
    assert len(calls) == 4 and calls[-1]["chain"].shape == (10, 4, 2)
