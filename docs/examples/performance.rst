Performance tuning
==================

What is on by default
---------------------

The following two optimizations are enabled by default:

**XLA fast-math** -- 1.51x.  Equivalent to the fast-math flags used by Numba in
GASFIR v1.x.  Disable with ``GASFIR_NO_FAST_MATH=1``.

**Spectral dT** -- 40% less work at slightly *better* accuracy on the 51-pulse
hydrogen set (``benchmarks/RESULTS_argon_step1.md``), because a uniform ``dT``
has to satisfy the bluest pulse in the set.

Together: **2.87x faster than GASFIR v1.x** per evaluation on CPU, 556 ms against
1593 ms on the 51-pulse hydrogen set (and 444x faster on an NVIDIA A100 GPU than 1
CPU core; ``benchmarks/RESULTS_raven.md``).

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

   GASFIR_MEM_BUDGET=2500000000     # bytes; pin it rather than detect it
   GASFIR_MEM_FRACTION=0.6          # fraction of detected memory
   GASFIR_BYTES_PER_ELEMENT=256     # working bytes per kernel element
   GASFIR_PULSE_CHUNK=2             # force the pulse chunk
   GASFIR_OUTER_CHUNK=1             # force the outer chunk

.. warning::

   Pinning the budget lower does **not** always reduce the footprint.  Once the
   least-squares Jacobian is down to one pulse per batch (``pulse_chunk = 1``) it
   cannot shrink further, so its peak stays the same at any budget below that.
   What a lower budget still changes is the residual-only phases: their batches
   get smaller and they run slower.  Read the reported plan rather than assuming.

Compilation caching is off
--------------------------

``jax.jit``'s in-RAM cache is untouched, and removes every repeat compile within a
process.  The *persistent* disk cache is opt-in:

.. code-block:: bash

   GASFIR_CACHE=1                   # node-local search; /dev/shm preferred
   GASFIR_CACHE_DIR=/path           # explicit
   GASFIR_CACHE_MAX_BYTES=2000000000

.. warning::

   It is off because it was designed for ``/dev/shm``: RAM, node-local, cleared
   at reboot.  macOS has no ``/dev/shm``, so there it falls back to ``$TMPDIR``
   on ordinary disk, where nothing clears it.  A cache that keeps growing on the
   disk the system swaps to can fill it, and a full disk leaves no swap for a
   long fit.

   On a cluster with ``/dev/shm`` the original reasoning holds and it is worth
   enabling.  It is capped at ``GASFIR_CACHE_MAX_BYTES`` either way.

Cost of leaving it off: one compile per bucket in each new process, which is
small next to runs lasting minutes to hours.

On a cluster
------------

Run the calibration first (:ref:`calibration`), and check the reported plan:

.. code-block:: text

   cpu: 1 device(s) x 1 process(es), 10 cores, 2.5 GB budget (cgroup memory limit)

The source in parentheses matters.  Precedence is ``GASFIR_MEM_BUDGET`` >
SLURM variables > cgroup > psutil > ``sysconf``.  If it says ``psutil available
memory`` on a job you expected to be limited, the limit is not being seen, and the
planner is budgeting from the whole node.

.. note::

   The plan is decided **once** and frozen: ``chunk_size="auto"`` resolves at
   ``jax.jit`` trace time and is baked into ``lax.map(batch_size=...)``, and the
   Jacobian mode is chosen once per phase.  A run that later runs short of memory
   does not adapt; it fails with an out-of-memory error.  Calibration makes the
   one-shot decision correct, not dynamic.
