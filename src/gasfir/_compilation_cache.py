"""Node-local compilation cache, preferring RAM over disk.  **Off by default.**

Why it is off
-------------
It was designed for ``/dev/shm``: RAM, node-local, self-limiting because it
counts against memory, and gone at reboot.  Measured there at **166 MB** after a
full benchmark, which is why nothing bounded it.

macOS has no ``/dev/shm``, so it fell through to ``$TMPDIR`` -- ordinary disk,
where none of those properties hold.  Nothing evaporated and nothing evicted.
Measured on 2026-07-31: **40 GB in 4608 entries**, which filled a 228 GB disk to
100%, corrupted its own entries on the failed writes, and -- because macOS could
no longer grow swap -- contributed to a long fit being OOM-killed.

Two things made the entries fat as well as numerous:

* ``fields``/``target``/``sigma`` and the grid are closed over by the residual,
  so they are compile-time *literals* serialised into every entry, not runtime
  buffers.
* ``kernel.py`` bakes the ``tp``/``tm``/``valid`` index arrays as constants below
  ``BAKE_INDEX_MAX_ELEMENTS``; at that 2M cap it is ~18 MB of literals per
  executable.

And the key covers grid shape x chunk size x tangent width x function variant, so
a day of retrieval work with a shifting memory budget produced thousands of
distinct entries.

Enable it deliberately, with :envvar:`GASFIR_CACHE=1` (searches for a
node-local location) or :envvar:`GASFIR_CACHE_DIR` (explicit).  It is then
capped by :envvar:`GASFIR_CACHE_MAX_BYTES`, so it cannot do this again.  On a
cluster with ``/dev/shm`` it is genuinely worth turning on.

What it costs to leave off
--------------------------
Recompilation on every fresh process.  Measured here: ~7-31 s for the 8-bucket
H fit set, against runs lasting minutes to hours.  ``jax.jit``'s in-RAM cache is
untouched and still removes every *repeat* compile within a process.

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

1. ``GASFIR_CACHE_DIR``       -- explicit override, used as given.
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
  after a full benchmark; budget accordingly, or set ``GASFIR_CACHE_DIR``.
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

#: Ceiling when the cache is enabled, in bytes.  JAX evicts least-recently-used
#: entries past this.  2 GB is generous next to the 166 MB the design assumed and
#: nowhere near the 40 GB it actually reached.
DEFAULT_MAX_BYTES = 2 * 1024**3


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _env_cache(suffix: str) -> str | None:
    return os.environ.get(f"GASFIR_{suffix}") or os.environ.get(f"GASFIR_JAX_{suffix}")


def _candidates():
    """Node-local cache locations, best first.  Yields ``(kind, path)``."""
    override = _env_cache("CACHE_DIR")
    if override:
        yield "explicit", Path(override).expanduser()
        return  # an explicit request is honoured verbatim, no fallbacks

    tag = f"gasfir-{os.getuid()}"

    # nosec B108 -- this is a probe for the tmpfs mount, not a temp file placed
    # in a world-writable directory: nothing is created here, and the directory
    # actually used is tagged with the caller's uid (`tag` above), which is the
    # mitigation B108 exists to ask for.
    shm = Path("/dev/shm")  # nosec B108
    if shm.is_dir():  # Linux tmpfs -- RAM, node-local
        yield "ram (/dev/shm)", shm / tag

    for var in ("SLURM_TMPDIR", "JOB_SCRATCH_DIR", "TMPDIR"):
        base = os.environ.get(var)
        if base:
            yield f"node-local ({var})", Path(base) / tag


def configure_compilation_cache(
    cache_dir: str | Path | None = None, *, force: bool = False
) -> str | None:
    """Enable a node-local persistent compilation cache.  Opt-in.

    Called automatically on import, where it does nothing unless asked: the
    default is **off**, because an unbounded on-disk cache filled a 228 GB disk
    (see the module docstring).  Must run before anything compiles.

    Args:
        cache_dir: Explicit location, bypassing the search.  Passing this is
            itself a request to enable.
        force: Re-apply even if already configured this process.

    Returns:
        The directory in use, or ``None`` if caching is off.
    """
    global _CONFIGURED, _KIND
    if _CONFIGURED is not None and not force:
        return _CONFIGURED
    if force:
        _CONFIGURED = _KIND = None
        import sys

        if "jax" in sys.modules:
            _jax = sys.modules["jax"]
            _jax.config.update("jax_compilation_cache_dir", "")
            try:
                _jax.config.update("jax_compilation_cache_max_size", -1)
            except (ValueError, AttributeError):
                pass

    if _truthy(_env_cache("NO_CACHE")):
        return None
    # Opt-in: an explicit directory (as argument or env) counts as the request;
    # otherwise GASFIR_CACHE must say so.
    wanted = (
        cache_dir is not None
        or bool(_env_cache("CACHE_DIR"))
        or _truthy(_env_cache("CACHE"))
    )
    if not wanted:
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
        # Bound it.  Without this the cache is a monotonically growing pile:
        # nothing evicts, and a single executable can carry tens of MB of baked
        # literals, so it reached 40 GB before anyone noticed.
        try:
            max_bytes = int(_env_cache("CACHE_MAX_BYTES") or DEFAULT_MAX_BYTES)
            jax.config.update("jax_compilation_cache_max_size", max_bytes)
        except (ValueError, AttributeError):  # older jax lacks the knob
            pass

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
