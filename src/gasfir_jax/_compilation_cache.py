"""Persistent XLA compilation cache.

The numba build gets this free from ``@njit(cache=True)``: compile once, reuse
across processes.  JAX does not do it by default, so every fresh interpreter
re-pays the full XLA compile -- measured at ~520 ms for a single-pulse kernel
and ~10 s for the batched Argon step-1 residual.  Switching the cache on cuts
that by roughly 6x.

Enabled automatically on import.  Control it with environment variables:

``GASFIR_JAX_CACHE_DIR``
    Where to keep the cache.  Defaults to ``$XDG_CACHE_HOME/gasfir_jax/xla``
    (``~/.cache/gasfir_jax/xla`` on Linux, ``~/Library/Caches/...`` on macOS).

``GASFIR_JAX_NO_CACHE``
    Set to ``1``/``true`` to disable entirely.

Two things to know before relying on it:

* **The key includes the jaxlib version and the backend.**  Upgrading JAX or
  moving CPU -> GPU invalidates every entry; nothing breaks, you just pay the
  compiles again.
* **Every distinct array shape is its own entry.**  Grid shape, batch size and
  chunk size all participate, so a run that buckets pulses into 4 grids
  compiles 4 times.  That is a one-off cost with the cache on, but it does mean
  the directory grows -- a single benchmark script produced 167 entries.
"""

from __future__ import annotations

import os
from pathlib import Path

_CONFIGURED: str | None = None


def default_cache_dir() -> Path:
    """Platform-appropriate cache location."""
    env = os.environ.get("XDG_CACHE_HOME")
    if env:
        base = Path(env)
    elif os.uname().sysname == "Darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "gasfir_jax" / "xla"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def configure_compilation_cache(
    cache_dir: str | Path | None = None,
    *,
    force: bool = False,
) -> str | None:
    """Point JAX at a persistent compilation cache.

    Called automatically on import.  Must run before anything is compiled,
    which is why it lives next to the x64 switch in ``__init__``.

    Args:
        cache_dir: Override the location.  ``None`` reads
            ``GASFIR_JAX_CACHE_DIR`` and falls back to
            :func:`default_cache_dir`.
        force: Re-apply even if already configured this process.

    Returns:
        The directory in use, or ``None`` if caching is off.
    """
    global _CONFIGURED
    if _CONFIGURED is not None and not force:
        return _CONFIGURED

    if _truthy(os.environ.get("GASFIR_JAX_NO_CACHE")):
        return None

    if cache_dir is None:
        cache_dir = os.environ.get("GASFIR_JAX_CACHE_DIR") or default_cache_dir()
    path = Path(cache_dir).expanduser()

    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        # read-only home, container without a writable mount, ... -- caching is
        # an optimisation, never a requirement, so fall back silently to off.
        return None

    import jax

    jax.config.update("jax_compilation_cache_dir", str(path))
    # Defaults skip anything compiling in under 1 s, which drops most of our
    # per-shape kernels; they are individually cheap but numerous.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

    _CONFIGURED = str(path)
    return _CONFIGURED


def cache_dir_in_use() -> str | None:
    """The active cache directory, or ``None`` if caching is off."""
    return _CONFIGURED


def cache_stats() -> dict:
    """Entry count and total size of the cache, for diagnostics."""
    if _CONFIGURED is None:
        return {"enabled": False, "entries": 0, "bytes": 0}
    n = total = 0
    for root, _, files in os.walk(_CONFIGURED):
        for name in files:
            n += 1
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return {"enabled": True, "dir": _CONFIGURED, "entries": n, "bytes": total}
