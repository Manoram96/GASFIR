"""Per-evaluation speed of GASFIR v2 against GASFIR v1 (numba), on one workload.

Workload: 51 pulses at 1e14 W/cm^2, 2 cycles FWHM, CEP 0, 200-1200 nm every
20 nm, with the Argon parameters of ``argon_config``.  One *evaluation* is the
residual over all 51 pulses at a new parameter point -- what an optimiser pays
per step.

Configurations measured, each on the same ``dt = 2`` grid family:

``v1 dT=0.125``
    GASFIR v1 (``gasfir.fitting.ret_residual_function``) at its usual step.
``v1 dT=0.0625``
    GASFIR v1 at the step v2 chooses by default for this workload.
``v2 dT=0.125``
    This package, fast-math on, at v1's usual step.
``v2 default``
    This package with its defaults: ``dT="auto"`` and fast-math on.  For
    200-1200 nm, ``dT="auto"`` gives 0.0625 (:data:`gasfir.grids.DT_MAX`).
``v2 default, no fast-math``
    As ``v2 default`` with ``GASFIR_NO_FAST_MATH=1``.

The speed-ups reported compare configurations on the *same* grid, so they
measure the implementation rather than a difference in resolution.

The two packages are both called ``gasfir`` and live in different environments,
so each configuration runs in its own process.  Processes run **one at a
time**, never together, and the order is reversed every round (A B C D, then
D C B A, ...) so a slow drift of the machine's speed affects every
configuration about equally.  Each process also times a fixed point before and
after its run, so that drift is visible in the output.

Run the driver from the gasfir_jax environment::

    python benchmarks/bench_v1_speedup.py \\
        --v1-python /path/to/v1-env/bin/python --v1-src /path/to/gasfir-v1/src

It writes ``benchmarks/results_v1_speedup.json``.  ``--side`` runs a single
configuration and is what the driver calls.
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
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

WAVELENGTHS = np.arange(200.0, 1200.0 + 1e-9, 20.0)  # 51 values
INTENSITY = 1e14
FWHM_CYCLES = 2.0
DT = 2.0
N_BUCKETS = 8
N_EVAL = 30
N_BASELINE = 3
POINT_SEED = 0

CONFIGS = {
    "v1 dT=0.125": {"side": "v1", "dT": 0.125},
    "v1 dT=0.0625": {"side": "v1", "dT": 0.0625},
    "v2 dT=0.125": {"side": "v2", "dT": 0.125},
    "v2 default": {"side": "v2", "dT": "auto"},
    "v2 default, no fast-math": {
        "side": "v2",
        "dT": "auto",
        "env": {"GASFIR_NO_FAST_MATH": "1"},
    },
}

#: (faster, slower, what the ratio measures), all on matched grids.
COMPARISONS = [
    ("v2 dT=0.125", "v1 dT=0.125", "v2 vs v1, both at dT = 0.125"),
    ("v2 default", "v1 dT=0.0625", "v2 defaults vs v1 on the same grid"),
    ("v2 default", "v2 default, no fast-math", "fast-math alone"),
]


def workload():
    """The pulse table, identical on both sides."""
    import pandas as pd

    n = len(WAVELENGTHS)
    return pd.DataFrame(
        {
            "wavel": WAVELENGTHS,
            "intens": np.full(n, INTENSITY),
            "cep": np.zeros(n),
            "FWHM_OC": np.full(n, FWHM_CYCLES),
            # Timing does not depend on the targets; any positive value works.
            "Y": np.full(n, 1e-3),
        }
    )


def parameter_points(n=N_EVAL):
    """The same sequence of points, inside the bounds, on both sides."""
    rng = np.random.default_rng(POINT_SEED)
    lo = np.array([cfg.BOUNDS[k][0] for k in cfg.VARY])
    hi = np.array([cfg.BOUNDS[k][1] for k in cfg.VARY])
    return lo + rng.random((n, len(cfg.VARY))) * (hi - lo)


def v1_residual(table, dT):
    """``theta -> residual`` using GASFIR v1."""
    import lmfit

    from gasfir.fitting import ret_residual_function
    from gasfir.pulse import ret_pulse_from_pandas_table

    table = table.copy()
    table["pulses"] = ret_pulse_from_pandas_table(table)
    fn = ret_residual_function(
        table,
        uncertainty_Nadiabatic=cfg.RELATIVE_SIGMA * table.Y.values,
        dt=DT,
        dT=dT,
    )
    params = lmfit.Parameters()
    for k, v in cfg.FIXED.items():
        params.add(k, value=v, vary=False)
    params.add("αPol", value=0.0, vary=False)
    for k in cfg.VARY:
        params.add(k, value=cfg.START[k], vary=True)

    def residual(theta):
        for k, v in zip(cfg.VARY, theta):
            params[k].value = float(v)
        return np.asarray(fn(params))

    return residual, None, [dT]


def v2_residual(table, dT):
    """``theta -> residual`` using this package, bucketed by pulse duration."""
    import jax
    import jax.numpy as jnp

    from gasfir.datasets import build_dataset, fwhm_au_from_row
    from gasfir.kernel import KernelParams
    from gasfir.observables import ionization_probability_batch

    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    buckets = [
        build_dataset(
            table.iloc[idx].reset_index(drop=True),
            dt=DT,
            dT=dT,
            relative_sigma=cfg.RELATIVE_SIGMA,
        )
        for idx in np.array_split(order, N_BUCKETS)
        if len(idx)
    ]
    elements = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets)

    fns = []
    for b in buckets:

        @jax.jit
        def one(theta, _f=b.fields, _g=b.grid, _t=b.target, _s=b.sigma):
            d = dict(cfg.FIXED)
            d.update({k: theta[i] for i, k in enumerate(cfg.VARY)})
            model = ionization_probability_batch(
                _f, _g, KernelParams(**d), chunk_size="auto"
            )
            return (model - _t) / _s

        fns.append(one)

    def residual(theta):
        theta = jnp.asarray(theta, dtype=jnp.float64)
        return np.concatenate([np.asarray(f(theta)) for f in fns])

    return residual, int(elements), sorted({float(b.grid.dT) for b in buckets})


def run_side(args) -> dict:
    """Time one configuration in this process and return the measurements."""
    table = workload()
    t0 = time.perf_counter()
    dT = "auto" if args.dT == "auto" else float(args.dT)
    if args.side == "v1":
        residual, elements, dT_used = v1_residual(table, dT)
    else:
        residual, elements, dT_used = v2_residual(table, dT)
    t_setup = time.perf_counter() - t0

    theta0 = np.array([cfg.START[k] for k in cfg.VARY])
    t0 = time.perf_counter()
    r0 = residual(theta0)  # compiles (numba or XLA)
    t_first = time.perf_counter() - t0
    residual(theta0)

    def timed(theta):
        t = time.perf_counter()
        residual(theta)
        return time.perf_counter() - t

    before = [timed(theta0) for _ in range(N_BASELINE)]
    per_eval = [timed(theta) for theta in parameter_points(args.n_eval)]
    after = [timed(theta0) for _ in range(N_BASELINE)]

    return {
        "setup_s": t_setup,
        "first_eval_s": t_first,
        "chi2_start": float(np.sum(np.asarray(r0) ** 2)),
        "kernel_elements": elements,
        "dT_used": dT_used,
        "baseline_before_s": float(np.median(before)),
        "baseline_after_s": float(np.median(after)),
        "per_eval_s": per_eval,
        "per_eval_median_s": float(np.median(per_eval)),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }


def driver(args) -> None:
    order = list(CONFIGS)
    runs = {name: [] for name in order}
    for rnd in range(args.rounds):
        seq = order if rnd % 2 == 0 else order[::-1]
        for name in seq:
            spec = CONFIGS[name]
            env = dict(os.environ)
            env.pop("GASFIR_NO_FAST_MATH", None)
            env.update(spec.get("env", {}))
            if spec["side"] == "v1":
                python = args.v1_python
                env["PYTHONPATH"] = args.v1_src
            else:
                python = sys.executable
                env["PYTHONPATH"] = str(HERE.parent / "src")
            cmd = [python, str(Path(__file__).resolve()), "--side", spec["side"]]
            cmd += ["--n-eval", str(args.n_eval)]
            if "dT" in spec:
                cmd += ["--dT", str(spec["dT"])]
            print(f"round {rnd + 1}: {name} ...", flush=True)
            out = subprocess.run(
                cmd, env=env, check=True, capture_output=True, text=True
            ).stdout
            res = json.loads(out.strip().splitlines()[-1])
            runs[name].append(res)
            print(
                f"    {res['per_eval_median_s'] * 1e3:7.1f} ms/eval  "
                f"(drift {res['baseline_after_s'] / res['baseline_before_s']:.2f}x)",
                flush=True,
            )

    def ms(name):
        return float(np.mean([r["per_eval_median_s"] for r in runs[name]])) * 1e3

    summary = {}
    print(f"\n{'configuration':<26} {'ms/eval':>9} {'elements':>10}  dT")
    for name in order:
        first = runs[name][0]
        el = first["kernel_elements"]
        summary[name] = {
            "per_eval_ms": ms(name),
            "per_eval_ms_each_round": [
                r["per_eval_median_s"] * 1e3 for r in runs[name]
            ],
            "kernel_elements": el,
            "dT_used": first["dT_used"],
            "chi2_start": first["chi2_start"],
        }
        el_s = f"{el / 1e6:.0f}M" if el else "-"
        print(f"{name:<26} {ms(name):9.1f} {el_s:>10}  {first['dT_used']}")

    ratios = []
    print()
    for fast, slow, what in COMPARISONS:
        r = ms(slow) / ms(fast)
        ratios.append({"faster": fast, "slower": slow, "measures": what, "ratio": r})
        print(f"{r:5.2f}x  {what}")

    record = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "workload": {
            "wavelengths_nm": [float(WAVELENGTHS[0]), float(WAVELENGTHS[-1]), 20.0],
            "n_pulses": len(WAVELENGTHS),
            "intensity_Wcm2": INTENSITY,
            "fwhm_cycles": FWHM_CYCLES,
            "dt": DT,
            "buckets": N_BUCKETS,
            "evaluations_per_run": args.n_eval,
            "medium": "Ar (argon_config.FIXED + START)",
        },
        "rounds": args.rounds,
        "summary": summary,
        "ratios": ratios,
        "runs": runs,
    }
    path = HERE / "results_v1_speedup.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--side", choices=["v1", "v2"])
    ap.add_argument("--dT", default="auto")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n-eval", dest="n_eval", type=int, default=N_EVAL)
    ap.add_argument("--v1-python")
    ap.add_argument("--v1-src")
    args = ap.parse_args()

    if args.side:
        if args.side == "v2":
            import jax

            import gasfir  # noqa: F401  (sets the fast-math XLA flags first)

            jax.config.update("jax_enable_x64", True)
        print(json.dumps(run_side(args)))
    else:
        if not (args.v1_python and args.v1_src):
            ap.error("the driver needs --v1-python and --v1-src")
        driver(args)


if __name__ == "__main__":
    main()
