"""Node-local compilation cache, preferring RAM over disk.

Why a cache is needed at all
----------------------------
``jax.jit`` already caches compiled executables **in RAM**, but that cache is
per-process and only covers signatures it has itself compiled.  Measured:

    same grid, 2nd call in the same process   444 ms -> 11.7 ms   (RAM hit)
    different grid, 1st call                  243 ms              (compiles)

So the RAM cache eliminates *repeat* compiles, never *first* ones.  This test
suite hits **1005 distinct** ``(function, shapes, static args)`` signatures --
many grids, times ``n_pol``, times ``grad``/``jacfwd`` variants -- and pays
~16 s compiling them.  Only a cache that outlives the process can remove that,
because the work was already done by an earlier run.

Why not the default JAX location
--------------------------------
Pointing ``jax_compilation_cache_dir`` at ``$HOME`` is the obvious thing and the
wrong thing on a cluster: N ranks race to write identical entries onto a shared
parallel filesystem (GPFS/Lustre) at job start, which is the storage you least
want to hammer.

The fix is *where*, not *whether*.  This module only ever uses storage that is
**node-local**, preferring RAM:

1. ``GASFIR_JAX_CACHE_DIR``   -- explicit override, used as given.
2. ``/dev/shm``               -- tmpfs on Linux, i.e. actual RAM.  Node-local,
   shared between ranks on that node, never touches a disk, evaporates on
   reboot.  This is the preferred location.
3. ``SLURM_TMPDIR`` / ``TMPDIR`` -- node-local scratch, usually a local SSD.
4. Nothing suitable -> caching stays **off**.

``$HOME`` is never used as a fallback, so a cluster job cannot accidentally end
up writing to the shared filesystem.

Caveats
-------
* On ``/dev/shm`` the cache counts against the node's memory.  It was 166 MB
  after a full benchmark; budget accordingly, or set ``GASFIR_JAX_CACHE_DIR``.
* The key includes the jaxlib version and backend, so an upgrade or a CPU->GPU
  move silently invalidates everything.  Nothing breaks; you re-pay the compiles.
* macOS has no ``/dev/shm``; it falls through to ``$TMPDIR`` (node-local disk),
  which is fine for laptop work.
"""

from __future__ import annotations

import os
from pathlib import Path

_CONFIGURED: str | None = None
_KIND: str | None = None


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _candidates():
    """Node-local cache locations, best first.  Yields ``(kind, path)``."""
    override = os.environ.get("GASFIR_JAX_CACHE_DIR")
    if override:
        yield "explicit", Path(override).expanduser()
        return  # an explicit request is honoured verbatim, no fallbacks

    tag = f"gasfir_jax-{os.getuid()}"

    shm = Path("/dev/shm")
    if shm.is_dir():  # Linux tmpfs -- RAM, node-local
        yield "ram (/dev/shm)", shm / tag

    for var in ("SLURM_TMPDIR", "JOB_SCRATCH_DIR", "TMPDIR"):
        base = os.environ.get(var)
        if base:
            yield f"node-local ({var})", Path(base) / tag


def configure_compilation_cache(
    cache_dir: str | Path | None = None, *, force: bool = False
) -> str | None:
    """Enable a node-local persistent compilation cache.

    Called automatically on import; must run before anything compiles.

    Args:
        cache_dir: Explicit location, bypassing the search.
        force: Re-apply even if already configured this process.

    Returns:
        The directory in use, or ``None`` if caching is off.
    """
    global _CONFIGURED, _KIND
    if _CONFIGURED is not None and not force:
        return _CONFIGURED
    if force:
        _CONFIGURED = _KIND = None

    if _truthy(os.environ.get("GASFIR_JAX_NO_CACHE")):
        return None

    options = (
        [("explicit", Path(cache_dir).expanduser())]
        if cache_dir is not None
        else list(_candidates())
    )

    for kind, path in options:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".writable"
            probe.touch()
            probe.unlink()
        except OSError:
            continue  # caching is an optimisation, never a requirement

        import jax

        jax.config.update("jax_compilation_cache_dir", str(path))
        # The 1.0 s default skips almost everything here: our kernels are
        # individually sub-second but there are ~1000 of them.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

        _CONFIGURED, _KIND = str(path), kind
        return _CONFIGURED

    return None


def cache_dir_in_use() -> str | None:
    """Active cache directory, or ``None`` if caching is off."""
    return _CONFIGURED


def cache_kind() -> str | None:
    """Which candidate was chosen -- ``'ram (/dev/shm)'``, ``'node-local (TMPDIR)'``..."""
    return _KIND


def cache_stats() -> dict:
    """Entry count and size, for diagnostics."""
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
    return {
        "enabled": True,
        "dir": _CONFIGURED,
        "kind": _KIND,
        "entries": n,
        "bytes": total,
    }
