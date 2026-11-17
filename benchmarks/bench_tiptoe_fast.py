"""TIPTOE delay sampling: probe-rate (``fast=True``) against band-gap-rate.

Setup: 800 nm pump (1e14 W/cm^2, 2 cycles), 700 nm probe (1e10 W/cm^2,
2 cycles), hydrogen (``H_diabatic``), every other setting at its default.  All
runs cover the same default delay range and use the same time window (the
weak-probe window of ``PumpProbe.time_window``); only the delay step differs:

``fast``
    The default: six delays per probe period.
``full``
    ``fast=False``: four delays per period of the fastest of pump, probe and
    band gap (here the band gap).
``fast, oversample 8`` / ``fast, oversample 4``
    The probe-rate grid, denser and sparser than the default.

For each mode the script times

* the field precompute for every delay (``TIPTOE.precompute``), which
  includes its compilation;
* the first signal evaluation, which includes compiling the kernel;
* a warm signal evaluation (median of ``--repeats``), which is what each
  iteration of a fit over the kernel parameters pays once the fields are
  precomputed.

It then rebuilds the full-mode signal from the fast samples by band-limited
(sinc) interpolation and reports the largest difference relative to the
signal's peak, which is the check that the probe-rate samples lose nothing.

    PYTHONPATH=src python benchmarks/bench_tiptoe_fast.py

Writes ``benchmarks/results_tiptoe_fast.json``.  Run it on an otherwise idle
machine: the full mode is the heavy one.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

import gasfir  # noqa: F401  (sets the XLA flags before jax initialises)
from gasfir import TIPTOE, create_pulse
from gasfir.parameter_sets import get_parameters

HERE = Path(__file__).resolve().parent
PARAMS = "H_diabatic"


def run_mode(scanner, params, fast, oversample, repeats):
    t0 = time.perf_counter()
    delays = scanner.return_delay_array(params=params, fast=fast, oversample=oversample)
    # The weak-probe window for every run, so only the delay sampling differs.
    batch = scanner.precompute(delays, params=params, fast=True)
    np.asarray(batch.fields_batch.A)  # wait for the asynchronous precompute
    t_pre = time.perf_counter() - t0

    t0 = time.perf_counter()
    sig = np.asarray(scanner.signal(params, batch=batch))
    t_first = time.perf_counter() - t0

    warm = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.asarray(scanner.signal(params, batch=batch))
        warm.append(time.perf_counter() - t0)

    g = batch.grid
    return (
        delays,
        sig,
        {
            "n_delays": int(len(delays)),
            "delay_step_au": float(delays[1] - delays[0]),
            "delay_range_au": [float(delays[0]), float(delays[-1])],
            "grid": {"n_t": int(g.n_t), "n_T": int(g.n_T), "dt": g.dt, "dT": g.dT},
            "precompute_s": t_pre,
            "first_signal_s": t_first,
            "warm_signal_s": float(np.median(warm)),
            "warm_signal_each_s": warm,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    params = get_parameters(PARAMS).to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 2.0)
    probe = create_pulse(700.0, 1e10, 0.0, 2.0)
    scanner = TIPTOE(pump, probe)

    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "setup": {
            "pump": "800 nm, 1e14 W/cm^2, 2 cycles FWHM, CEP 0",
            "probe": "700 nm, 1e10 W/cm^2, 2 cycles FWHM, CEP 0",
            "params": PARAMS,
            "E_g_au": float(params.E_g),
        },
    }
    # (name, fast, oversample); None is the default (6 fast, 4 full).
    modes = [
        ("fast", True, None),
        ("full", False, None),
        ("fast, oversample 8", True, 8),
        ("fast, oversample 4", True, 4),
    ]
    signals = {}
    out["modes"] = {}
    for name, fast, over in modes:
        print(f"{name} ...", flush=True)
        delays, sig, res = run_mode(scanner, params, fast, over, args.repeats)
        signals[name] = (delays, sig)
        out["modes"][name] = res
        print(
            f"    {res['n_delays']} delays, step {res['delay_step_au']:.2f} a.u.; "
            f"precompute {res['precompute_s']:.1f} s, first signal "
            f"{res['first_signal_s']:.1f} s, warm signal {res['warm_signal_s']:.2f} s",
            flush=True,
        )

    dd, sd = signals["full"]
    peak = np.abs(sd).max()
    out["signal_peak"] = float(peak)
    full = out["modes"]["full"]
    print()
    for name, fast, _ in modes:
        if not fast:
            continue
        df, sf = signals[name]
        h = df[1] - df[0]
        rebuilt = np.sinc((dd[:, None] - df[None, :]) / h) @ sf
        res = out["modes"][name]
        res["rebuild_max_error_rel_peak"] = float(np.abs(rebuilt - sd).max() / peak)
        res["speedup_vs_full"] = {
            "warm_signal": full["warm_signal_s"] / res["warm_signal_s"],
            "precompute": full["precompute_s"] / res["precompute_s"],
            "precompute_plus_first_signal": (
                full["precompute_s"] + full["first_signal_s"]
            )
            / (res["precompute_s"] + res["first_signal_s"]),
        }
        sp = res["speedup_vs_full"]
        print(
            f"{name:<20} rebuild error {res['rebuild_max_error_rel_peak']:.1e} "
            f"of peak; vs full: warm signal {sp['warm_signal']:.1f}x, "
            f"precompute {sp['precompute']:.1f}x, "
            f"both {sp['precompute_plus_first_signal']:.1f}x"
        )
    path = HERE / "results_tiptoe_fast.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
