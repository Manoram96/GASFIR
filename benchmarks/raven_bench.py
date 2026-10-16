"""Raven benchmark: CPU core scaling, then the same batch on one A100.

One run = one row appended to ``benchmarks/RESULTS_raven.md``::

    python benchmarks/raven_bench.py --device cpu --cores 4
    python benchmarks/raven_bench.py --device gpu --cores 1

The workload is fixed: 100 two-cycle pulses over 400-1200 nm at 1e14 W/cm^2,
Argon parameters, one shared grid.  Timed is the batched kernel with fields
already prepared -- the part a fit repeats every evaluation.

``--cores k`` pins the process to k *physical* cores before JAX starts (XLA
sizes its thread pool from the affinity mask), so one Slurm allocation can be
swept from 1 to 10 cores.

Two columns answer whether the host CPU is free while the GPU computes:

* **host busy** -- CPU time this process used during the timed runs divided by
  wall time, i.e. how many cores it kept busy (CPU runs: ~k; GPU runs: the
  cost of driving the GPU).
* **overlap** -- the GPU batch is dispatched, a CPU-only numpy task of about
  the same length runs meanwhile, then the result is awaited.  Reported as
  ``overlapped / (gpu + cpu one after the other)``: ~0.5 means the CPU work
  was completely hidden behind the GPU, 1.0 means nothing overlapped.
"""

from __future__ import annotations

import argparse
import os
import resource
import socket
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "RESULTS_raven.md"

HEADER = """# Raven benchmark results

Rows are appended by `benchmarks/raven_bench.py`; see that file for what is
measured.  Workload: *pulses* two-cycle pulses, 400-1200 nm, 1e14 W/cm^2, Argon,
one shared grid, float64.  *time* = warm wall time for the whole batch (median).
*speed-up* = relative to the 1-core CPU row of the same pulse count in this file.
*host busy* = cores kept busy by this process during the timed runs.
*overlap* = (GPU batch with CPU work running meanwhile) / (both one after the
other); 0.5 = CPU work fully hidden, 1.0 = no overlap.

| date | host | device | cores | pulses | chunk | time (s) | pulses/s | speed-up | host busy | overlap |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
"""


def physical_cores(k: int) -> list[int]:
    """The first ``k`` allowed logical CPUs that sit on distinct physical cores."""
    allowed = sorted(os.sched_getaffinity(0))
    seen, pick = set(), []
    for cpu in allowed:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            core = (
                (topo / "physical_package_id").read_text().strip(),
                (topo / "core_id").read_text().strip(),
            )
        except OSError:
            core = ("?", str(cpu))
        if core not in seen:
            seen.add(core)
            pick.append(cpu)
    if k > len(pick):
        raise SystemExit(f"asked for {k} cores, allocation has {len(pick)}")
    return pick[:k]


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--cores", type=int, default=1, help="physical cores to use")
    ap.add_argument("--n-pulses", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=None, help="pulses per vmap")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    # Both must happen before JAX initialises its backend.
    os.sched_setaffinity(0, physical_cores(args.cores))
    os.environ["JAX_PLATFORMS"] = "cuda" if args.device == "gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

    import jax
    import numpy as np

    import gasfir_jax  # noqa: F401  (fast-math flags, float64)
    from gasfir_jax import Grid, KernelParams, create_pulse
    from gasfir_jax.grids import dT_for_pulses
    from gasfir_jax.observables import (
        ionization_probability_batch,
        prepare,
        stack_fields,
    )

    n = args.n_pulses
    chunk = args.chunk or (10 if args.device == "cpu" else 16)
    pulses = [
        create_pulse(float(lam), 1e14, 0.0, 2.0) for lam in np.linspace(400, 1200, n)
    ]
    grid = Grid.covering(
        [p.time_interval() for p in pulses],
        dt=2.0,
        dT=dT_for_pulses(pulses, 2.0),
        exact_window=True,
    )
    params = KernelParams(E_g=0.5791543, a0=16.4, a1=4.4, a2=2.8, a3=2.6, a4=0.0)
    fields = jax.block_until_ready(stack_fields([prepare(p, grid) for p in pulses]))
    run = jax.jit(
        lambda f: ionization_probability_batch(
            f, grid, params, chunk_size=None if chunk >= n else chunk
        )
    )
    jax.block_until_ready(run(fields))  # compile

    times = []
    c0 = cpu_seconds()
    for _ in range(args.reps):
        t0 = time.perf_counter()
        jax.block_until_ready(run(fields))
        times.append(time.perf_counter() - t0)
    busy = (cpu_seconds() - c0) / sum(times)
    t = float(np.median(times))

    overlap = "--"
    if args.device == "gpu":
        # CPU-only work of about the GPU's duration, single-threaded numpy.
        x = np.random.default_rng(0).standard_normal(200_000)

        def cpu_work(iters):
            acc = 0.0
            for _ in range(iters):
                acc += float(np.sin(x).sum())
            return acc

        t0 = time.perf_counter()
        cpu_work(20)
        per_iter = (time.perf_counter() - t0) / 20
        iters = max(1, int(t / per_iter))
        t0 = time.perf_counter()
        cpu_work(iters)
        t_cpu = time.perf_counter() - t0

        t0 = time.perf_counter()
        pending = run(fields)  # returns at once: JAX dispatch is asynchronous
        cpu_work(iters)
        jax.block_until_ready(pending)
        t_both = time.perf_counter() - t0
        overlap = f"{t_both / (t + t_cpu):.2f}"

    dev = jax.devices()[0]
    device = dev.device_kind if args.device == "gpu" else "cpu"
    host = socket.gethostname()
    cpu1 = speedup_ref(args.out, n)
    speed = f"{cpu1 / t:.1f}x" if cpu1 else "--"
    row = (
        f"| {time.strftime('%Y-%m-%d')} | {host} | {device} | {args.cores} | {n} "
        f"| {chunk} | {t:.3f} | {n / t:.1f} | {speed} | {busy:.2f} "
        f"| {overlap} |\n"
    )
    if not args.out.exists():
        args.out.write_text(HEADER)
    with args.out.open("a") as f:
        f.write(row)
    print(row, end="")


def speedup_ref(path: Path, n: int) -> float | None:
    """Time of the most recent 1-core CPU row with the same pulse count."""
    if not path.exists():
        return None
    ref = None
    for line in path.read_text().splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if (
            len(cols) == 11
            and cols[2] == "cpu"
            and cols[3] == "1"
            and cols[4] == str(n)
        ):
            ref = float(cols[6])
    return ref


if __name__ == "__main__":
    main()
