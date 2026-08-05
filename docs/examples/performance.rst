Performance tuning
==================

What is on by default
---------------------

Both of these are on because they were measured, and both are documented in full
in :doc:`../performance`:

**XLA fast-math** -- 1.51x.  Equivalent to what legacy's numba kernel already
compiles with, which is why the port was 1.39x slower per element without it.
Disable with ``GASFIR_JAX_NO_FAST_MATH=1``.

**Spectral dT** -- 40% less work at *better* accuracy, because a uniform ``dT``
has to satisfy the bluest pulse in the set.  Legacy structurally cannot do this:
its per-pulse ``dT`` logic only ever decreases.

Together: **2.87x faster than legacy** per evaluation, 556 ms against 1593 ms on
the 51-pulse hydrogen set.

Batching
--------

Three parallel axes, consuming *different* resources:

=================  ==========================  ============================
axis               parallelises                consumes
=================  ==========================  ============================
``t``/``T``        the ``(n_T, n_t)`` array    cores, inside one op
pulses             ``vmap`` within a bucket    memory
outer              CMA population, walkers     memory, or whole devices
=================  ==========================  ============================

**Cores are consumed by the innermost axis alone.**  One pulse on a 1M-element
grid exposes ~10⁶-way parallelism against ~10 cores, so XLA saturates a CPU on
that array by itself.  Batching pulses on top adds no usable threads -- only
footprint.  That is why the outer axes are driven by memory and device count,
never by core count.

.. code-block:: python

   ionization_probability_batch(fields, grid, params, chunk_size="auto")

On an accelerator the picture changes: one grid may not fill the device, so
widening the pulse axis does buy occupancy, and the outer axis becomes what gets
sharded across devices.

Overrides
---------

.. code-block:: bash

   GASFIR_JAX_MEM_BUDGET=2500000000     # bytes; pin it rather than detect it
   GASFIR_JAX_MEM_FRACTION=0.6          # fraction of detected memory
   GASFIR_JAX_BYTES_PER_ELEMENT=256     # working bytes per kernel element
   GASFIR_JAX_PULSE_CHUNK=2             # force the pulse chunk
   GASFIR_JAX_OUTER_CHUNK=1             # force the outer chunk

.. warning::

   Pinning the budget lower does **not** always reduce the footprint.  Measured:
   at both 3.4 GB and 2.5 GB the LM Jacobian was already at its ``pulse_chunk = 1``
   floor and peaked at the same 3.2 GB either way.  What the lower budget did
   change was the *residual* phases, halving their chunk and slowing them down.
   Read the reported plan rather than assuming.

Compilation caching is off
--------------------------

``jax.jit``'s in-RAM cache is untouched, and removes every repeat compile within a
process.  The *persistent* one is opt-in:

.. code-block:: bash

   GASFIR_JAX_CACHE=1                   # node-local search; /dev/shm preferred
   GASFIR_JAX_CACHE_DIR=/path           # explicit
   GASFIR_JAX_CACHE_MAX_BYTES=2000000000

.. warning::

   It is off because it was designed for ``/dev/shm`` -- RAM, node-local,
   self-limiting, gone at reboot -- and measured at 166 MB there.  macOS has no
   ``/dev/shm``, so it fell through to ``$TMPDIR``, ordinary disk, where none of
   those properties hold.  It reached **40 GB in 4608 entries**, filled a 228 GB
   disk, corrupted its own entries on the failed writes, and by leaving no room for
   swap contributed to a long fit being OOM-killed.

   On a cluster with ``/dev/shm`` the original reasoning holds and it is worth
   enabling.  It is now capped either way.

Cost of leaving it off: one recompile per process, ~7-31 s for an 8-bucket set,
against runs lasting minutes to hours.

On a cluster
------------

Run the calibration first (:ref:`calibration`), and check the reported plan:

.. code-block:: text

   cpu: 1 device(s) x 1 process(es), 10 cores, 2.5 GB budget (cgroup memory limit)

The source in parentheses matters.  Precedence is ``GASFIR_JAX_MEM_BUDGET`` >
SLURM variables > cgroup > psutil > ``sysconf``.  If it says ``psutil available
memory`` on a job you expected to be limited, the limit is not being seen, and the
planner is budgeting from the whole node.

.. note::

   The plan is decided **once** and frozen: ``chunk_size="auto"`` resolves at
   ``jax.jit`` trace time and is baked into ``lax.map(batch_size=...)``, and the
   Jacobian mode is chosen once per phase.  A run that becomes memory-starved later
   does not adapt -- it dies.  Calibration makes the one-shot decision correct, not
   dynamic.
