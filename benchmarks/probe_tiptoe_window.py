"""TIPTOE: how the time window and the batching affect speed and accuracy.

Setup as ``bench_tiptoe_fast.py``: 800 nm pump (1e14 W/cm^2, 2 cycles), 700 nm
probe (1e10 W/cm^2, 2 cycles), ``H_diabatic``, the default fast delays (209),
``dt = 2`` and the default ``dT``.  Only the grid of ionization moments and
excursion times changes between variants:

``default``
    :meth:`gasfir.pulses.PumpProbe.time_window`: the pump's interval plus
    ``PUMP_PROBE_MARGIN_AU`` on each side.
``scale S``
    The pump's interval multiplied by ``S`` (``S = 2`` was the default before
    the window was tied to the durations).
``sequential S``
    The ``scale S`` grid, one delay at a time instead of batched.
``per delay``
    Each delay on its own grid covering the pump and the probe at that delay
    (``SumOfPulses.time_interval``), one at a time.
``reference``
    The union of the pump and the probe at every delay (the ``fast=False``
    window), on every 4th delay.  No part of either pulse is cut off.

Each variant runs in its own process, one after another.  Errors are against
the reference at its delays, relative to the signal's peak.

    PYTHONPATH=src python benchmarks/probe_tiptoe_window.py

Writes ``benchmarks/results_tiptoe_window.json``.  About 12 minutes; run it on
an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

VARIANTS = [
    ("default", ["--grid", "default"]),
    ("scale 1", ["--grid", "scale", "--scale", "1"]),
    ("scale 1.5", ["--grid", "scale", "--scale", "1.5"]),
    ("scale 2", ["--grid", "scale", "--scale", "2"]),
    ("sequential 1", ["--grid", "scale", "--scale", "1", "--sequential"]),
    ("sequential 2", ["--grid", "scale", "--scale", "2", "--sequential"]),
    ("per delay", ["--grid", "perdelay"]),
    ("scale 3", ["--grid", "scale", "--scale", "3", "--subset", "4"]),
    ("reference", ["--grid", "union", "--subset", "4"]),
]


def run_variant(args) -> dict:
    # gasfir sets the XLA flags, so it must be imported before jax.
    import gasfir  # noqa: F401  # isort: skip
    import jax
    import jax.numpy as jnp

    from gasfir import TIPTOE, Grid, create_pulse
    from gasfir.grids import dT_for_pulses
    from gasfir.observables import ionization_probability
    from gasfir.parameter_sets import get_parameters
    from gasfir.pulses import SumOfPulses, precompute_fields

    params = get_parameters("H_diabatic").kernel_params
    pump = create_pulse(800.0, 1e14, 0.0, 2.0)
    probe = create_pulse(700.0, 1e10, 0.0, 2.0)
    tip = TIPTOE(pump, probe)
    delays = tip.return_delay_array()[:: args.subset]
    dt = 2.0
    dT = dT_for_pulses([pump, probe], dt)
    p_lo, p_hi = pump.time_interval()
    out = {"n_delays": int(len(delays))}

    def timed(fn):
        t0 = time.perf_counter()
        val = np.asarray(fn())
        return val, time.perf_counter() - t0

    if args.grid == "perdelay":
        r_lo, r_hi = probe.time_interval()
        pump_grid = Grid(t_min=p_lo, t_max=p_hi, dt=dt, dT=dT, exact_window=True)

        def setup():
            items = []
            for tau in delays:
                g = Grid(
                    t_min=min(p_lo, tau + r_lo),
                    t_max=max(p_hi, tau + r_hi),
                    dt=dt,
                    dT=dT,
                    exact_window=True,
                )
                comb = SumOfPulses([pump, probe], delays=[0.0, float(tau)])
                items.append((precompute_fields(comb, g), g))
            np.asarray(items[-1][0].A)
            return items

        t0 = time.perf_counter()
        items = setup()
        out["precompute_s"] = time.perf_counter() - t0
        pump_f = precompute_fields(pump, pump_grid)
        out["points_per_delay"] = float(np.mean([g.n_t * g.n_T for _, g in items]))
        out["distinct_grids"] = len({(g.n_t, g.n_T) for _, g in items})

        def signal():
            p0 = ionization_probability(pump_f, pump_grid, params)
            vals = [ionization_probability(f, g, params) for f, g in items]
            return jnp.stack(vals) - p0

    else:
        if args.grid == "default":
            grid = None
        elif args.grid == "union":
            lo, hi = tip.time_window(delays, fast=False)
            grid = Grid(t_min=lo, t_max=hi, dt=dt, dT=dT, exact_window=True)
        else:
            s = float(args.scale)
            grid = Grid(t_min=s * p_lo, t_max=s * p_hi, dt=dt, dT=dT, exact_window=True)
        t0 = time.perf_counter()
        batch = tip.precompute(delays, grid=grid)
        np.asarray(batch.fields_batch.A)
        out["precompute_s"] = time.perf_counter() - t0
        g = batch.grid
        out["grid"] = {"t_min": g.t_min, "t_max": g.t_max, "n_t": g.n_t, "n_T": g.n_T}
        out["points_per_delay"] = g.n_t * g.n_T

        if args.sequential:
            one = jax.jit(lambda f: ionization_probability(f, g, params))

            def signal():
                p0 = one(batch.pump_fields)
                vals = [
                    one(jax.tree_util.tree_map(lambda x, i=i: x[i], batch.fields_batch))
                    for i in range(len(delays))
                ]
                return jnp.stack(vals) - p0

        else:

            def signal():
                return tip.signal(params, batch=batch)

    sig, out["first_signal_s"] = timed(signal)
    warm = [timed(signal)[1] for _ in range(args.repeats)]
    out["warm_signal_s"] = float(np.median(warm))
    out["delays"] = [float(d) for d in delays]
    out["signal"] = [float(s) for s in sig]
    return out


def errors(rows):
    ref = rows["reference"]
    rd = np.array(ref["delays"])
    rs = np.array(ref["signal"])
    peak = float(np.abs(rs).max())
    core = np.abs(rd) <= 260.0
    for name, r in rows.items():
        d = np.array(r["delays"])
        s = np.array(r["signal"])
        idx = [int(np.argmin(np.abs(d - x))) for x in rd]
        e = np.abs(s[idx] - rs) / peak
        r["max_error"] = float(e.max())
        r["max_error_at_delay"] = float(rd[int(e.argmax())])
        r["core_error"] = float(e[core].max())


def driver(args) -> None:
    rows = {}
    for name, extra in VARIANTS:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--variant", *extra]
        cmd += ["--repeats", str(args.repeats)]
        print(f"{name} ...", flush=True)
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        rows[name] = json.loads(res.stdout.strip().splitlines()[-1])
    errors(rows)

    print(
        f"\n{'variant':<14} {'delays':>6} {'points/delay':>13} {'setup s':>8} "
        f"{'warm s':>8} {'max err':>9} {'core err':>9}"
    )
    for name, r in rows.items():
        print(
            f"{name:<14} {r['n_delays']:6d} {r['points_per_delay'] / 1e6:12.1f}M "
            f"{r['precompute_s']:8.1f} {r['warm_signal_s']:8.1f} "
            f"{r['max_error']:9.1e} {r['core_error']:9.1e}"
        )
    record = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": platform.platform(),
        "cpu_count": os.cpu_count(),
        "repeats": args.repeats,
        "variants": rows,
    }
    path = HERE / "results_tiptoe_window.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--grid", default="default")
    ap.add_argument("--scale", default="2")
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--subset", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    if args.variant:
        print(json.dumps(run_variant(args)))
    else:
        driver(args)


if __name__ == "__main__":
    main()
