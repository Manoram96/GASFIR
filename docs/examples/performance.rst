Performance tuning
==================

What is on by default
---------------------

**XLA fast-math** -- 1.56x per evaluation on the 51-pulse Argon scan
(``benchmarks/RESULTS_v1_speedup.md``), for a change in the residual of about
1e-15 relative.  It matches the fast-math flags Numba uses in GASFIR v1.x.
Disable with ``GASFIR_NO_FAST_MATH=1``.

**Parallel compiled loops under jax 0.12** -- jax 0.12 runs the body of every
compiled loop (``lax.map``, ``lax.scan``) on one CPU core, because it raised
XLA's ``xla_cpu_small_while_loop_byte_threshold`` from 1024 bytes to 1e9.
gasfir loops over pulses and MCMC walkers that way, so importing gasfir sets
the option back to 1024, the value jax 0.11 uses.  The README TIPTOE scan takes
15.9 s on about 8 cores with it and 75.2 s on one core without
(``benchmarks/RESULTS_jax_loop_threads.md``).  A value of your own wins:
``XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=<bytes>``.
Older jax is left alone.  Like fast-math, it only takes effect if gasfir is
imported before the first JAX computation.

**Automatic dT** -- ``dT="auto"`` takes the excursion step from each duration
bucket's power spectrum, but never coarser than :data:`~gasfir.grids.DT_MAX`
(0.0625 a.u.), which keeps a small ``a1`` resolved.  At the default accuracy
target the cap is the binding limit for every wavelength above about 150 nm, so
on an optical or infrared scan ``"auto"`` is 0.0625 throughout: twice as fine as
v1's usual 0.125.  The per-bucket choice saves work only where the spectrum
asks for less than the cap, with a tighter target or at shorter wavelengths.

**Against GASFIR v1.x** -- on the same grid, about **1.5x faster** per
evaluation on CPU: 1093 against 1652 ms at ``dT = 0.125``, and 2254 against
3466 ms at 0.0625 (51-pulse Argon scan, ``benchmarks/RESULTS_v1_speedup.md``).
Because the default grid is twice as fine, a default evaluation (2254 ms) costs
more than a default v1 one (1652 ms).  On an NVIDIA A100 GPU a 100-pulse batch runs 444x faster than on one
CPU core (``benchmarks/RESULTS_raven.md``).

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
