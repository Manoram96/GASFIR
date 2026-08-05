"""Print the legacy-vs-JAX comparison from the two results JSONs.

    /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python \
      benchmarks/compare_argon_step1.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def at_evals(trace, n):
    """Best chi2 reached within ``n`` evaluations."""
    vals = [c for e, _t, c in trace if e <= n]
    return min(vals) if vals else float("nan")


def at_time(trace, seconds):
    """Best chi2 reached within ``seconds`` of wall clock."""
    vals = [c for _e, t, c in trace if t <= seconds]
    return min(vals) if vals else float("nan")


def first_time_below(trace, target):
    """Wall-clock seconds at which chi2 first drops below ``target``."""
    for _e, t, c in trace:
        if c <= target:
            return t
    return float("inf")


def main() -> None:
    import sys

    sys.path.insert(0, str(HERE))
    import argon_config as cfg

    L = json.loads(cfg.results_path("legacy").read_text())
    J = json.loads(cfg.results_path("jax").read_text())
    nd = L["n_data"]
    assert L["n_points"] == J["n_points"], (
        f"size mismatch: legacy {L['n_points']} vs jax {J['n_points']} -- "
        "set GASFIR_BENCH_N identically for both runs"
    )

    print(
        f"Argon step-1 global search  |  {L['n_points']} pulses  "
        f"[{L['filter']}]  seed {L['seed']}"
    )
    print(f"dt={L['dt']} dT={L['dT']}  |  free params a0,a2,a3  |  n_data={nd}\n")

    print("Fixed cost")
    print(f"  {'':26s} {'legacy (numba)':>16s} {'gasfir-jax':>16s}")
    rows = [
        ("precompute (Layers 1+2)", L["t_precompute_s"], J["t_precompute_s"], "s"),
        ("first residual (JIT)", L["t_first_residual_s"], J["t_first_residual_s"], "s"),
        (
            "residual, warm",
            L["t_residual_warm_s"] * 1e3,
            J["t_residual_warm_s"] * 1e3,
            "ms",
        ),
    ]
    for name, a, b, unit in rows:
        print(
            f"  {name:26s} {a:13.2f} {unit:<2s} {b:13.2f} {unit:<2s}" f"   {a/b:5.2f}x"
        )
    print(
        f"  {'chi2 at start':26s} {L['chi2_start']:13.6e}    "
        f"{J['chi2_start']:13.6e}"
    )

    print("\nGlobal search")
    print(
        f"  {'run':22s} {'evals':>6s} {'wall':>8s} {'ms/eval':>9s} "
        f"{'red-chi2':>10s}"
    )
    runs = [
        (
            "legacy CMA-ES",
            L["cma_n_eval"],
            L["t_cma_s"],
            L["chi2_best_cma"],
            L["trace_cma"],
        ),
        (
            "jax CMA-ES",
            J["cma_n_eval"],
            J["t_cma_s"],
            J["chi2_best_cma"],
            J["trace_cma"],
        ),
    ]
    if "chi2_best_de" in J:
        runs.append(
            ("jax DE", J["de_n_eval"], J["t_de_s"], J["chi2_best_de"], J["trace_de"])
        )
    if "chi2_best_gn" in J:
        runs.append(
            (
                "jax multistart GN",
                J["gn_n_eval"],
                J["t_gauss_newton_s"],
                J["chi2_best_gn"],
                None,
            )
        )
    for name, n, t, c, _tr in runs:
        print(f"  {name:22s} {n:6d} {t:7.1f}s {t/max(n, 1)*1e3:8.0f}  " f"{c/nd:10.4g}")

    # ---- budget-matched: where was each optimiser at the *same* eval count ----
    budget = min(n for _nm, n, _t, _c, tr in runs if tr is not None)
    print(f"\nBudget-matched at {budget} evaluations (red-chi2)")
    for name, _n, _t, _c, tr in runs:
        if tr is None:
            continue
        print(f"  {name:22s} {at_evals(tr, budget)/nd:10.4g}")

    # ---- the question you actually care about: time to a given chi2 ----
    target = max(L["chi2_best_cma"], J["chi2_best_cma"]) * 1.02
    print(
        f"\nTime to reach red-chi2 <= {target/nd:.4g} (2% above the best "
        "either CMA run found)"
    )
    for name, _n, _t, _c, tr in runs:
        if tr is None:
            continue
        tt = first_time_below(tr, target)
        print(
            f"  {name:22s} {tt:7.1f}s"
            if tt != float("inf")
            else f"  {name:22s}   never"
        )

    wall = min(t for _nm, _n, t, _c, tr in runs if tr is not None)
    print(f"\nBest red-chi2 within a common {wall:.0f}s wall clock")
    for name, _n, _t, _c, tr in runs:
        if tr is None:
            continue
        print(f"  {name:22s} {at_time(tr, wall)/nd:10.4g}")

    # ---- the honest headline: fixed cost is paid too ----
    fixed_L = L["t_precompute_s"] + L["t_first_residual_s"]
    fixed_J = J["t_precompute_s"] + J["t_first_residual_s"]
    print("\nEnd-to-end, cold start (precompute + JIT + CMA-ES search)")
    print(
        f"  legacy  {fixed_L:5.1f}s fixed + {L['t_cma_s']:5.1f}s search "
        f"= {fixed_L + L['t_cma_s']:5.1f}s"
    )
    print(
        f"  jax     {fixed_J:5.1f}s fixed + {J['t_cma_s']:5.1f}s search "
        f"= {fixed_J + J['t_cma_s']:5.1f}s"
    )
    d_fixed = fixed_J - fixed_L
    d_eval = L["t_per_eval_s"] - J["t_per_eval_cma_s"]
    print(
        f"  JAX pays {d_fixed:.1f}s more up front, saves "
        f"{d_eval*1e3:.0f} ms/eval -> break-even at "
        f"{d_fixed/d_eval:.0f} evaluations"
    )

    print("\nBucketing (JAX only)")
    for i, (sz, (nT, nt)) in enumerate(zip(J["bucket_sizes"], J["bucket_grids"])):
        print(
            f"  bucket {i}: {sz:2d} pulses  grid {nT}x{nt} = "
            f"{nT*nt/1e6:.2f}M elems/pulse"
        )
    print(
        f"  total kernel work {J['kernel_work_Melements']:.0f}M elements; "
        f"one shared grid would be "
        f"{J['kernel_work_shared_grid_Melements']:.0f}M "
        f"({J['kernel_work_shared_grid_Melements']/J['kernel_work_Melements']:.2f}x)"
    )

    print("\nBest-fit parameters")
    print(f"  legacy CMA  {L['best_cma']}")
    print(f"  jax CMA     {J['best_cma']}")
    print(f"  jax DE      {J['best_de']}")
    if "best_gn" in J:
        print(f"  jax GN      {J['best_gn']}")


if __name__ == "__main__":
    main()
