Performance Optimization
========================

Numba JIT Compilation
---------------------

GASFIR's inner loops are JIT-compiled with Numba. The first call to any kernel
function triggers compilation, which may take several seconds. Subsequent calls
run at near-native speed. To warm up the cache before a long computation::

    from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability

    laser = create_pulse(800, 1e14, 0, 5)   # short pulse just for warm-up
    params = get_parameters("Hydrogen_SFA")
    _ = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
    # From here on, compiled kernels are cached in memory.

Pulse Result Caching
--------------------

Each :class:`~gasfir.Pulse` instance caches field/potential evaluations keyed by
the grid hash. Reusing the same time grid avoids redundant computation::

    t = laser.get_tgrid(dt=0.25)
    E1 = laser.get_electric_field(t)   # computed
    E2 = laser.get_electric_field(t)   # returned from cache

Batch Pre-Computation
---------------------

When computing probabilities for many pulses (e.g. during fitting), use
:func:`~gasfir.precompute_pulse_batch` to amortize the grid-evaluation overhead::

    from gasfir import precompute_pulse_batch
    from gasfir.kernels import get_diabatic_ionization_probability_batch, KernelParams

    precomputed = precompute_pulse_batch(pulses, dt=2, dT=0.5)
    # Only kernel evaluation is repeated per parameter update
    probs = get_diabatic_ionization_probability_batch(kernel_params, precomputed)

Choosing ``dt`` and ``dT``
--------------------------

* ``dT`` (fine grid) controls accuracy of the phase integral. Default 0.5 a.u. is
  safe for most conditions; increase to 1.0 for a ~2× speedup with mild accuracy loss.
* ``dt`` (coarse grid) controls the pulse envelope sampling. Default 2 a.u. is
  sufficient for pulses longer than ~5 optical cycles.
