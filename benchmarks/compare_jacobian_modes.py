"""Cost and accuracy of the three Jacobian modes, on the real H fit set.

The question is whether the local polish should use finite differences, as legacy
did (scipy ``least_squares`` with no ``jac``), instead of forward-mode AD.

Counting says FD should win on wall clock:

    fd           n_free plain residuals,      tangent width 0
    columnwise   n_free jvps ~ 2*n_free units, tangent width 1
    batched      1 jacfwd  ~ (1+n_free) units, tangent width n_free

but tangent width also sets the pulse chunk (``chunk_size="auto"`` is resolved at
trace time against ``1 + tangents``), so FD gets a wider chunk as well -- two
effects in the same direction, which is exactly the kind of reasoning that has
been wrong here before.  Hence measurement, interleaved, in one process.

    PYTHONPATH=src python benchmarks/compare_jacobian_modes.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scan_retrieval as S  # noqa: E402

from gasfir_jax import resources as R  # noqa: E402
from gasfir_jax.retrieval import (  # noqa: E402
    Parameters,
    RetrievalConfig,
    _free_residual,
    make_jacobian,
    run_local_polish,
)

REPEATS = 3


def build(medium="H", n_buckets=8):
    spec = S.MEDIA[medium]
    table, _ = S.load_scan(spec)
    buckets, _ = S.build_buckets(table, n_buckets)
    fixed = dict(S.COMMON_FIXED, **spec.get("fixed", {}))
    params = Parameters()
    for k, v in fixed.items():
        params.add(k, v, vary=False)
    FB = S.fit_bounds()
    for k, v in S.to_fit(spec["start"]).items():
        lo, hi = FB[k]
        params.add(k, v, vary=True, min=lo, max=hi)
    return spec, table, buckets, params


def time_one_jacobian(mode, spec, buckets, params):
    """One Jacobian in `mode`: (seconds, J, pulse_chunk, compile_seconds).

    The closure is built **once** and then called repeatedly.  Building it per
    call measures compilation, not evaluation -- the first version of this
    benchmark did exactly that and reported 20.7 s for fd against a 20.6 s
    compile, i.e. it timed the compiler.  With the persistent cache off there is
    nothing to absorb that, so the distinction is the whole measurement.
    """
    R.set_tangent_width(
        0 if mode == "fd" else (1 if mode == "columnwise" else len(params.free_names))
    )
    residual = S.make_residual(buckets, "auto", spec["E_g"])
    cfg = RetrievalConfig(
        lm_jacobian_mode=mode,
        verbose=False,
        max_grid_elements=max(b.grid.n_T * b.grid.n_t for b in buckets),
    )
    jac, resolved, res = make_jacobian(residual, params, cfg)
    x0 = params.to_vector()

    t0 = time.perf_counter()
    r0 = np.asarray(res(jnp.asarray(x0)))
    J = jac(x0, r0)  # first call: compiles
    t_compile = time.perf_counter() - t0

    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        jac(x0, r0)
        ts.append(time.perf_counter() - t0)
    chunk = R.plan_kernel(
        max(b.grid.n_T * b.grid.n_t for b in buckets), max(len(b) for b in buckets)
    ).pulse_chunk
    return float(np.median(ts)), np.asarray(J), chunk, t_compile


def main():
    spec, table, buckets, params = build()
    n_free = len(params.free_names)
    print(
        f"H fit set: {len(table)} pulses, {n_free} free params, "
        f"{sum(len(b)*b.grid.n_T*b.grid.n_t for b in buckets)/1e6:.0f}M "
        f"kernel elements"
    )
    print(f"  {R.detect().describe()}")

    # One plain residual for reference, at tangent width 0.
    R.set_tangent_width(0)
    residual = S.make_residual(buckets, "auto", spec["E_g"])
    f = jax.jit(_free_residual(residual, params))
    x0 = jnp.asarray(params.to_vector())
    jax.block_until_ready(f(x0))
    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        jax.block_until_ready(f(x0))
        ts.append(time.perf_counter() - t0)
    t_res = float(np.median(ts))
    print(f"  one residual: {t_res*1e3:.0f} ms\n")

    # Batched holds 1 + n_free copies of one pulse's working set and cannot
    # chunk below a single pulse, so on a small machine it is not merely slow --
    # it swaps or is killed.  Only measure it if the estimate says it fits.
    ge = max(b.grid.n_T * b.grid.n_t for b in buckets)
    peak_batched = ge * R.get_bytes_per_element() * (1 + n_free)
    modes = ["fd", "columnwise"]
    if peak_batched <= R.detect().memory_bytes:
        modes.append("batched")
    else:
        print(
            f"  skipping 'batched': estimated peak "
            f"{peak_batched/1e9:.1f} GB exceeds the "
            f"{R.detect().memory_bytes/1e9:.1f} GB budget\n"
        )

    # Interleave the modes so a drifting machine cannot favour one of them.
    order = modes * 2
    seen, results = set(), {}
    for mode in order:
        try:
            t, J, chunk, first = time_one_jacobian(mode, spec, buckets, params)
        except Exception as e:  # noqa: BLE001
            print(f"  {mode:11s} FAILED: {type(e).__name__}: {e}")
            seen.add(mode)
            continue
        prev = results.get(mode)
        if prev is None or t < prev[0]:
            results[mode] = (t, J, chunk, first)
        if mode not in seen:
            seen.add(mode)

    print(
        f"  {'mode':12s}{'per Jacobian':>14s}{'x residual':>12s}"
        f"{'pulse chunk':>13s}{'compile':>17s}"
    )
    print("  " + "-" * 68)
    for mode in ("fd", "columnwise", "batched"):
        if mode not in results:
            continue
        t, J, chunk, first = results[mode]
        print(
            f"  {mode:12s}{t*1e3:11.0f} ms{t/t_res:12.2f}{chunk:13d}" f"{first:14.1f} s"
        )

    if "fd" in results and "columnwise" in results:
        tf, tc = results["fd"][0], results["columnwise"][0]
        print(
            f"\n  fd vs columnwise: {tc/tf:.2f}x "
            f"({'fd faster' if tf < tc else 'columnwise faster'})"
        )

    # Which FD step is actually right?  scipy's sqrt(eps) assumes a residual
    # accurate to machine epsilon; with fast-math on, this one is not.  Error
    # goes as noise/h + h*curvature, so there is a floor and it must be found,
    # not assumed.
    ref = results.get("batched", results.get("columnwise"))
    if ref is not None:
        Jad = ref[1]
        scale = np.maximum(np.abs(Jad).max(axis=0), 1e-300)
        print("\n  FD step sweep (max column-relative deviation from AD):")
        for h in (1e-9, 1.5e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            R.set_tangent_width(0)
            resid = S.make_residual(buckets, "auto", spec["E_g"])
            cfg = RetrievalConfig(
                lm_jacobian_mode="fd", lm_max_iter=0, lm_fd_step=h, verbose=False
            )
            _, inf = run_local_polish(resid, params, cfg)
            rel = np.abs(np.asarray(inf["jacobian"]) - Jad) / scale
            print(
                f"    h={h:8.1e}   max {rel.max():.3e}   "
                f"median {np.median(rel):.3e}"
            )

    # Accuracy: FD against forward-mode AD, which is exact to rounding.
    ref = results.get("batched", results.get("columnwise"))
    if "fd" in results and ref is not None:
        Jfd, Jad = results["fd"][1], ref[1]
        scale = np.maximum(np.abs(Jad).max(axis=0), 1e-300)
        rel = np.abs(Jfd - Jad) / scale
        print(
            f"\n  FD vs AD Jacobian: max column-relative deviation "
            f"{rel.max():.2e}, median {np.median(rel):.2e}"
        )
        print("  per parameter:")
        for j, k in enumerate(params.free_names):
            print(f"    {k:10s} max {rel[:, j].max():.2e}")
        print(
            "\n  (reduced chi2 is O(1e3) here, so anything below ~1e-3 is "
            "irrelevant to the fit)"
        )


if __name__ == "__main__":
    main()
