"""The compilation cache must be node-local, and never load-bearing.

Why it exists at all: ``jit`` caches executables in RAM, but per-process and
only for signatures it has already compiled.  This suite hits ~1005 distinct
signatures, so a first run compiles for ~17 s no matter what the RAM cache
does.  Measured, three consecutive suite runs: 29.4 s cold, then 11.8 s,
11.4 s.

Why the location matters: pointing this at ``$HOME`` would put N cluster ranks
in a write race on a shared parallel filesystem.  The tests below pin that it
prefers RAM and never falls back to home.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gasfir._compilation_cache import (
    cache_dir_in_use,
    cache_kind,
    cache_stats,
    configure_compilation_cache,
)


@pytest.fixture(autouse=True)
def _restore():
    """Put the real cache back however the test leaves things."""
    yield
    for var in (
        "GASFIR_NO_CACHE",
        "GASFIR_CACHE_DIR",
        "GASFIR_CACHE",
        "GASFIR_CACHE_MAX_BYTES",
        "GASFIR_JAX_NO_CACHE",
        "GASFIR_JAX_CACHE_DIR",
        "GASFIR_JAX_CACHE",
        "GASFIR_JAX_CACHE_MAX_BYTES",
    ):
        os.environ.pop(var, None)
    configure_compilation_cache(force=True)


def test_disabled_by_default(monkeypatch):
    """Off unless asked.

    Regression for a real incident: on macOS there is no /dev/shm, so the cache
    fell through to $TMPDIR -- disk -- where it grew to 40 GB in 4608 entries
    and filled the boot volume.  The design had been measured at 166 MB on
    /dev/shm, where it self-limits and evaporates at reboot.
    """
    for var in (
        "GASFIR_CACHE",
        "GASFIR_CACHE_DIR",
        "GASFIR_NO_CACHE",
        "GASFIR_JAX_CACHE",
        "GASFIR_JAX_CACHE_DIR",
        "GASFIR_JAX_NO_CACHE",
    ):
        monkeypatch.delenv(var, raising=False)
    assert configure_compilation_cache(force=True) is None
    assert cache_dir_in_use() is None
    assert cache_stats()["enabled"] is False


def test_opt_in_by_env(monkeypatch, tmp_path):
    monkeypatch.delenv("GASFIR_CACHE_DIR", raising=False)
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    monkeypatch.setenv("GASFIR_CACHE", "1")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert configure_compilation_cache(force=True) is not None


def test_jax_actually_received_it(monkeypatch, tmp_path):
    import jax

    target = tmp_path / "chosen"
    monkeypatch.setenv("GASFIR_CACHE_DIR", str(target))
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    configure_compilation_cache(force=True)
    assert jax.config.jax_compilation_cache_dir == cache_dir_in_use()


def test_cache_is_bounded_when_enabled(monkeypatch, tmp_path):
    """The 40 GB incident was possible only because nothing evicted."""
    import jax

    monkeypatch.setenv("GASFIR_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    monkeypatch.setenv("GASFIR_CACHE_MAX_BYTES", str(123_456_789))
    configure_compilation_cache(force=True)
    assert jax.config.jax_compilation_cache_max_size == 123_456_789


def test_default_bound_is_applied(monkeypatch, tmp_path):
    import jax

    from gasfir._compilation_cache import DEFAULT_MAX_BYTES

    monkeypatch.setenv("GASFIR_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.delenv("GASFIR_CACHE_MAX_BYTES", raising=False)
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    configure_compilation_cache(force=True)
    assert jax.config.jax_compilation_cache_max_size == DEFAULT_MAX_BYTES
    assert DEFAULT_MAX_BYTES < 5 * 1024**3  # far below the 40 GB reached


def test_location_is_node_local_never_home(monkeypatch):
    """The cluster-safety property: no shared filesystem, ever.

    A cache under ``$HOME`` is the failure mode this whole module exists to
    avoid -- on a cluster that is GPFS/Lustre with every rank writing at once.
    """
    monkeypatch.delenv("GASFIR_CACHE_DIR", raising=False)
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    monkeypatch.setenv("GASFIR_CACHE", "1")
    got = configure_compilation_cache(force=True)
    assert got is not None
    resolved = Path(got).resolve()
    assert (
        Path.home().resolve() not in resolved.parents
    ), f"cache landed under $HOME ({got}) -- would be a shared FS on a cluster"
    assert cache_kind() in {
        "ram (/dev/shm)",
        "node-local (SLURM_TMPDIR)",
        "node-local (JOB_SCRATCH_DIR)",
        "node-local (TMPDIR)",
    }


def test_prefers_ram_when_dev_shm_exists(monkeypatch, tmp_path):
    """/dev/shm is tmpfs, i.e. RAM -- it must win over node-local disk."""
    if not Path("/dev/shm").is_dir():
        pytest.skip("no /dev/shm on this platform (expected on macOS)")
    monkeypatch.delenv("GASFIR_CACHE_DIR", raising=False)
    monkeypatch.setenv("GASFIR_CACHE", "1")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    configure_compilation_cache(force=True)
    assert cache_kind() == "ram (/dev/shm)"


def test_no_cache_beats_opt_in(monkeypatch, tmp_path):
    """The off switch wins over every way of asking for it on."""
    monkeypatch.setenv("GASFIR_NO_CACHE", "1")
    monkeypatch.setenv("GASFIR_CACHE", "1")
    monkeypatch.setenv("GASFIR_CACHE_DIR", str(tmp_path))
    assert configure_compilation_cache(force=True) is None


def test_explicit_override_is_honoured_verbatim(monkeypatch, tmp_path):
    target = tmp_path / "chosen"
    monkeypatch.setenv("GASFIR_CACHE_DIR", str(target))
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    assert configure_compilation_cache(force=True) == str(target)
    assert cache_kind() == "explicit"
    assert target.is_dir()


def test_unwritable_location_degrades_silently(monkeypatch):
    """Caching is an optimisation; a read-only mount must not raise."""
    monkeypatch.delenv("GASFIR_NO_CACHE", raising=False)
    assert configure_compilation_cache("/proc/nonexistent/nope", force=True) is None
