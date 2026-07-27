"""The persistent compilation cache is an optimisation -- it must never break.

Measured effect on a single grid shape (1365x682): un-jitted precompute plus a
cold XLA compile costs 2540 ms; jitted with a warm cache it is 138 ms, ~18x.
The whole test suite went from 49 s to 11 s.
"""

from __future__ import annotations

import os

from gasfir_jax._compilation_cache import (
    cache_dir_in_use,
    cache_stats,
    configure_compilation_cache,
    default_cache_dir,
)


def test_cache_is_on_by_default():
    assert cache_dir_in_use() is not None, "import should have configured the cache"
    assert cache_stats()["enabled"] is True


def test_jax_actually_received_the_directory():
    import jax

    assert jax.config.jax_compilation_cache_dir == cache_dir_in_use()


def test_env_var_can_disable_it(monkeypatch):
    monkeypatch.setenv("GASFIR_JAX_NO_CACHE", "1")
    assert configure_compilation_cache(force=True) is None


def test_env_var_can_relocate_it(monkeypatch, tmp_path):
    target = tmp_path / "somewhere"
    monkeypatch.setenv("GASFIR_JAX_CACHE_DIR", str(target))
    monkeypatch.delenv("GASFIR_JAX_NO_CACHE", raising=False)
    got = configure_compilation_cache(force=True)
    assert got == str(target)
    assert target.is_dir()


def test_unwritable_location_degrades_silently(monkeypatch):
    """Caching must never be load-bearing -- a read-only home just turns it off."""
    monkeypatch.delenv("GASFIR_JAX_NO_CACHE", raising=False)
    assert configure_compilation_cache("/proc/nonexistent/nope", force=True) is None


def test_default_dir_is_platform_appropriate():
    assert "gasfir_jax" in str(default_cache_dir())


def teardown_module(_):
    """Restore the real cache for any test module that runs after this one."""
    os.environ.pop("GASFIR_JAX_NO_CACHE", None)
    os.environ.pop("GASFIR_JAX_CACHE_DIR", None)
    configure_compilation_cache(force=True)
