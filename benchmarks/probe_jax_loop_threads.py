"""How many CPU cores code inside a compiled loop gets, under the installed jax.

jax 0.12 runs the body of a compiled loop (``lax.map``, ``lax.scan``) on one
CPU core; 0.11 used all of them.  gasfir loops over pulses and MCMC walkers
with ``lax.map``, with a chunk of 1 on a CPU, so this decides the speed of
TIPTOE scans, batch fits and sampling.  Three measurements:

1. A kernel-like calculation over 16 inputs, looped five ways.  No gasfir code
   in the loop, so this is a minimal example to report upstream.
2. ``ionization_probability_batch`` on 16 TIPTOE delays with chunks of 1 and 4
   and a plain ``vmap``.
3. The README TIPTOE case: 389 delays, warm signal.

"Cores" is CPU time divided by wall time for the process, so about 1.0 means
one core did the work.  "first_ms" is the first call, compiling included.
Run it once per jax version and compare; see ``RESULTS_jax_loop_threads.md``.

    python benchmarks/probe_jax_loop_threads.py

Since 2.0.1, importing gasfir sets XLA's small-loop threshold back to 1024
under jax 0.12 (``gasfir.resources.keep_loops_parallel``).  To see jax 0.12's
own default instead, set it yourself:

    XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1000000000 \
        python benchmarks/probe_jax_loop_threads.py
"""

import json
import os
import platform
import resource
import time

# gasfir sets the XLA flags, so it must be imported before jax.
import gasfir  # noqa: F401

# isort: split
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from gasfir import TIPTOE, create_pulse
from gasfir.observables import ionization_probability_batch
from gasfir.parameter_sets import get_parameters

jax.config.update("jax_enable_x64", True)


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def timed(f, *args, reps: int = 3) -> dict:
    """The first call (with compiling), then the mean wall time and cores of
    ``reps`` more calls."""
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    first = time.perf_counter() - t0
    w0, c0 = time.perf_counter(), cpu_seconds()
    for _ in range(reps):
        jax.block_until_ready(f(*args))
    wall = (time.perf_counter() - w0) / reps
    cores = (cpu_seconds() - c0) / reps / wall
    return {
        "first_ms": round(first * 1e3),
        "wall_ms": round(wall * 1e3),
        "cores": round(cores, 1),
    }


def kern(a):
    """Complex exponentials and a reduction, like one slice of the kernel."""
    return jnp.sum(jnp.exp(1j * a) * jnp.exp(-a * a) / (1.0 + a * a), axis=-2)


def minimal_loops() -> dict:
    xs = jax.random.normal(jax.random.PRNGKey(0), (16, 9809, 613), dtype=jnp.float64)
    one = jax.jit(kern)

    def scan(x, unroll=1):
        return jax.lax.scan(lambda c, a: (c, kern(a)), 0, x, unroll=unroll)[1]

    return {
        "vmap (no loop)": timed(jax.jit(jax.vmap(kern)), xs),
        "lax.map batch_size=1": timed(
            jax.jit(lambda x: jax.lax.map(kern, x, batch_size=1)), xs
        ),
        "lax.scan": timed(jax.jit(scan), xs),
        "lax.scan fully unrolled": timed(jax.jit(lambda x: scan(x, unroll=True)), xs),
        "python loop of jitted calls": timed(
            lambda x: jnp.stack([one(x[i]) for i in range(x.shape[0])]), xs
        ),
    }


def tiptoe_case():
    params = get_parameters("H_diabatic").to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 2.0)
    probe = create_pulse(800.0, 1e11, 0.0, 4.0)
    return TIPTOE(pump, probe), params


def gasfir_batch() -> dict:
    tip, params = tiptoe_case()
    delays = tip.return_delay_array(oversample=8)[:16]
    b = tip.precompute(delays, params=params)

    def run(chunk):
        return ionization_probability_batch(
            b.fields_batch, b.grid, params, chunk_size=chunk
        )

    return {
        "16 pulses, vmap (chunk_size=None)": timed(run, None, reps=2),
        "16 pulses, lax.map chunk 4": timed(run, 4, reps=2),
        "16 pulses, lax.map chunk 1": timed(run, 1, reps=2),
    }


def readme_tiptoe() -> dict:
    tip, params = tiptoe_case()
    delays = tip.return_delay_array(oversample=8)
    batch = tip.precompute(delays, params=params)
    out = timed(lambda: tip.signal(params, batch=batch), reps=2)
    out["n_delays"] = len(delays)
    out["peak"] = float(np.abs(np.asarray(tip.signal(params, batch=batch))).max())
    return out


if __name__ == "__main__":
    result = {
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "gasfir": gasfir.__version__,
        "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
        "machine": f"{platform.system()} {platform.machine()}",
        "minimal_loops": minimal_loops(),
        "gasfir_batch": gasfir_batch(),
        "readme_tiptoe": readme_tiptoe(),
    }
    print(json.dumps(result, indent=1))
