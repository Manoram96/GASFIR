Performance tuning
==================

GASFIR needs no tuning for ordinary use.  This page says what it does by
default to run fast, how it decides how many pulses to evaluate at once, and
what to set on a cluster.

What is on by default
---------------------

Fast math
   XLA compiles the kernel with fast-math flags, as Numba did in GASFIR 1.x.
   On the 51-pulse argon scan this makes an evaluation 1.56 times faster and
   changes :math:`\chi^2` by :math:`2\times10^{-15}` relative
   (``benchmarks/RESULTS_v1_speedup.md``).  ``GASFIR_NO_FAST_MATH=1`` turns it
   off.

All CPU cores in compiled loops
   GASFIR loops over pulses and MCMC walkers with compiled loops
   (``lax.map``, ``lax.scan``).  jax 0.12 can run the body of such a loop on
   one CPU core, because it raised the XLA option
   ``xla_cpu_small_while_loop_byte_threshold`` from 1024 bytes to
   :math:`10^9`.  Importing GASFIR sets it back to 1024, the value of jax 0.11.
   The TIPTOE scan from the README takes 15.9 s on about 8 cores with this
   setting, and 75.2 s on one core without it
   (``benchmarks/RESULTS_jax_loop_threads.md``).  A value of your own in
   ``XLA_FLAGS`` takes precedence, and older jax is left alone.

Both settings take effect only if GASFIR is imported before the first JAX
computation of the session.

The default grid uses ``dT="auto"``, which is 0.0625 a.u. for optical and
infrared pulses (:ref:`choosing-dt-and-dT`).

Speed against GASFIR 1.x
------------------------

On the same grid, an evaluation of the 51-pulse argon scan on a CPU is about
1.5 times faster than in GASFIR 1.x (``benchmarks/RESULTS_v1_speedup.md``):

=========  ============  ============
``dT``     GASFIR 1.x    GASFIR 2
=========  ============  ============
0.125      1652 ms       1093 ms
0.0625     3466 ms       2254 ms
=========  ============  ============

The default ``dT`` of GASFIR 2 (0.0625) is half that usually used in 1.x
(0.125), so an evaluation with the defaults takes longer than one with the
1.x defaults: 2254 against 1652 ms.  For timings of single pulses and on a
GPU, see the Performance section of :doc:`../index`.

How many pulses at once
-----------------------

A batch of pulses is evaluated in chunks: ``chunk_size`` pulses at a time,
each chunk vectorized with ``vmap``.  On a CPU, one pulse already keeps every
core busy, because the kernel works on an array of about :math:`10^6`
elements (excursion times × ionization moments).  Evaluating more pulses at
once adds no parallelism there; it only uses more memory.  The chunk size is
therefore set by memory, not by the number of cores:

.. code-block:: python

   ionization_probability_batch(fields, grid, params, chunk_size="auto")

``chunk_size="auto"`` takes as many pulses as fit in the memory budget.  On a
GPU, one grid may not fill the device, and a larger chunk does make it faster.
The fit makes the same choice for its population of CMA-ES candidates and for
the MCMC walkers.

The memory budget
~~~~~~~~~~~~~~~~~

``gasfir.detect()`` reports the budget and where it came from:

.. code-block:: python

   import gasfir
   print(gasfir.detect().describe())

.. code-block:: text

   cpu: 1 device(s) x 1 process(es), 10 cores, 2.5 GB budget (cgroup memory limit)

The budget is taken from the first of these that is available:

1. ``GASFIR_MEM_BUDGET`` (bytes);
2. the SLURM variables ``SLURM_MEM_PER_NODE`` or ``SLURM_MEM_PER_CPU``;
3. the cgroup memory limit, or the free memory reported by psutil, whichever
   is smaller;
4. the total memory of the machine.

On a cluster, check the source in brackets.  SLURM often enforces ``--mem``
through a cgroup without exporting ``SLURM_MEM_PER_NODE``; GASFIR reads the
cgroup limit itself.  If the line says ``psutil available memory`` on a job
you expected to be limited, the limit is not seen, and GASFIR plans with the
free memory of the whole node: a job limited to 8 GB on a 512 GB node would
plan for 512 GB and be killed.  Set ``GASFIR_MEM_BUDGET`` in that case.

The chunk sizes are decided once, when the function is compiled, and do not
change during a run.  A run that later runs short of memory fails with an
out-of-memory error rather than shrinking its chunks.

.. _calibration:

Calibrating the memory estimate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The planner converts the budget into chunk sizes with one constant: the
working memory per element of the kernel array, ``GASFIR_BYTES_PER_ELEMENT``.
On an unfamiliar machine, measure it before a long run, from a checkout of the
source repository:

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H --calibrate

and set the reported value as ``GASFIR_BYTES_PER_ELEMENT``.  The measurement
comes from XLA's ``memory_analysis`` of one compiled program.  The whole
process can use several times more, so the measurement is a lower bound, and
calibration only ever raises the constant, never lowers it.  (Sampling the
memory use of the process does not work, because XLA reuses its buffers
between calls.)

Overrides
~~~~~~~~~

.. code-block:: bash

   GASFIR_MEM_BUDGET=2500000000     # budget in bytes, instead of detecting it
   GASFIR_MEM_FRACTION=0.6          # fraction of the detected memory to use
   GASFIR_BYTES_PER_ELEMENT=256     # working bytes per kernel element
   GASFIR_PULSE_CHUNK=2             # pulses per chunk
   GASFIR_OUTER_CHUNK=1             # CMA-ES candidates or walkers per chunk

A lower budget does not always lower the peak memory of a fit.  The
Levenberg–Marquardt Jacobian is computed one pulse at a time at the smallest,
so once it is down to one pulse per chunk its peak stays the same at any lower
budget; only the other phases get smaller chunks and run slower.

Persistent compilation cache
----------------------------

Within one Python process, ``jax.jit`` keeps every compiled kernel in memory,
so each grid size is compiled once.  A new process compiles again, which
costs about a second per grid size (:doc:`../index`).  To keep compiled
kernels on disk between processes:

.. code-block:: bash

   GASFIR_CACHE=1                   # in /dev/shm on Linux, else $TMPDIR
   GASFIR_CACHE_DIR=/path           # or in this folder
   GASFIR_CACHE_MAX_BYTES=2000000000

The cache is off by default.  ``/dev/shm`` is memory, so on a cluster node
the cache counts against the job's memory; on macOS ``$TMPDIR`` is on disk.
Either way it is capped at ``GASFIR_CACHE_MAX_BYTES``.  A new jaxlib version
or a move from CPU to GPU invalidates it, and the kernels are compiled again.
