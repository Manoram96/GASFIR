"""Wavelength-scan retrieval: fit ``a0..a3`` on a 20 nm grid, validate between.

One medium-parameterised entry point for the scan fits.  Each preset fixes a
dataset, an intensity and ``E_g``; everything else -- 2-cycle, CEP 0, 200-1200
nm, 20 nm spacing -- is shared, so results across media are comparable.

The held-out set is the *interleaved* 10 nm offsets: same range, same density,
never seen by the fit.  That makes the validation a test of interpolation in
wavelength, which is the thing a kernel's wavelength dependence should be
judged on, rather than a random split that mostly re-tests the fitted points.

    PYTHONPATH=src python benchmarks/scan_retrieval.py --medium H
    PYTHONPATH=src python benchmarks/scan_retrieval.py --medium Ar --size-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import ionization_probability_batch  # noqa: E402
from gasfir_jax.resources import detect  # noqa: E402
from gasfir_jax.retrieval import (  # noqa: E402
    Parameters,
    RetrievalConfig,
    retrieve,
    validation_metrics,
)

DATA = HERE.parent / "Data/Unprocessed"

#: Shared across media so the fits are comparable.
CYCLES, CEP, STEP_NM = 2.0, 0.0, 20.0
DT, DTT, REFINE = 2.0, 0.125, 2
RELATIVE_SIGMA = 1e-2
#: 4 points across the term0 peak of half-width a1; see the a1 note below.
A1_MIN = 4.0 * DTT

MEDIA = {
    "Ar": dict(
        csv="Ar_SAE.csv", intensity=1.0e14, E_g=0.5791543,
        start=dict(a0=16.4, a1=4.4, a2=2.8, a3=0.0),
        fixed=dict(a4=0.0),
    ),
    # H_TDSE, not H_SFA: TDSE is the exact numerical reference (the analogue of
    # Ar_SAE), and fitting the kernel to SFA data would be fitting one
    # approximation to another.  E_g = 0.5 exactly, as legacy uses.
    "H": dict(
        csv="H_TDSE.csv", intensity=8.0e13, E_g=0.5,
        start=dict(a0=3.376633520215513, a1=3.5,
                   a2=2.035789354025642, a3=0.27574597131861167,
                   a4=0.0),
        fixed={},
    ),
}

BOUNDS = {"a0": (0.1, 1.0e4), "a1": (A1_MIN, 20.0),
          "a2": (0.0, 10.0), "a3": (-5.0, 5.0), "a4": (-5.0, 5.0)}
#: Always fixed; media may fix more (see ``fixed`` in :data:`MEDIA`).
COMMON_FIXED = {"a5": 1.0, "a6": 1.0}

# a4 enters as ``term0**(1.5 + a4)``.  Since ``term0 ~ i/T`` at large T, the
# pre-exponential goes as ``T**-(1.5 + a4)``, so any ``a4 < -1.5`` makes it
# *grow* with T instead of decaying, leaving only the phase damping to hold the
# integral together.  The [-5, 5] box therefore contains a region where the
# tail is numerically delicate; watch for the fit drifting below -1.5.


def load_scan(spec):
    """``(fit, validation)`` -- the 20 nm grid, and the offsets between it."""
    import pandas as pd

    df = pd.read_csv(DATA / spec["csv"])
    df = df.drop_duplicates(
        subset=[c for c in ("intens", "wavel", "cep", "FWHM_OC") if c in df])
    df = df.dropna(subset=["Y"])
    df = df[np.isclose(df.intens, spec["intensity"])
            & (df.FWHM_OC == CYCLES)
            & np.isclose(df.cep, CEP)]
    df = df.sort_values("wavel").reset_index(drop=True)
    on_grid = np.isclose(np.mod(df.wavel.to_numpy(), STEP_NM), 0.0)
    return df[on_grid].reset_index(drop=True), df[~on_grid].reset_index(drop=True)


def build_buckets(table, n_buckets):
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    out, rows = [], []
    for idx in np.array_split(order, n_buckets):
        if not len(idx):
            continue
        sub = table.iloc[idx].reset_index(drop=True)
        out.append(build_dataset(sub, dt=DT, dT=DTT, refine=REFINE,
                                 relative_sigma=RELATIVE_SIGMA))
        rows.append(sub)
    return out, rows


def make_residual(buckets, chunk, e_g):
    fns = []
    for b in buckets:
        @jax.jit
        def one(d, _f=b.fields, _g=b.grid, _t=b.target, _s=b.sigma):
            model = ionization_probability_batch(
                _f, _g, KernelParams(E_g=e_g, **d), chunk_size=chunk)
            return (model - _t) / _s
        fns.append(one)

    def residual(values):
        # E_g is fixed and folded in above, so it must not arrive twice.
        d = {k: v for k, v in values.items() if k != "E_g"}
        return jnp.concatenate([f(d) for f in fns])

    return residual


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--medium", default="H", choices=sorted(MEDIA))
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--chunk", default="auto")
    ap.add_argument("--cma-evals", type=int, default=600)
    ap.add_argument("--phases", default="global,local")
    ap.add_argument("--size-only", action="store_true")
    args = ap.parse_args()

    spec = MEDIA[args.medium]
    table, val_table = load_scan(spec)
    print(f"{args.medium} scan [{spec['csv']}]: {len(table)} pulses "
          f"{table.wavel.min():.0f}-{table.wavel.max():.0f} nm every "
          f"{STEP_NM:.0f} nm, I={spec['intensity']:.0e} W/cm2, "
          f"{CYCLES:.0f}-cycle, CEP {CEP:g}")
    print(f"  held out: {len(val_table)} pulses at the interleaved "
          f"{STEP_NM/2:.0f} nm offsets")
    print(f"  Y {table.Y.min():.3e} .. {table.Y.max():.3e}   E_g {spec['E_g']}")
    print(f"  dt={DT}, dT={DTT}, refine={REFINE}, a1 floor {A1_MIN}")
    print(f"  free: {sorted(spec['start'])}   "
          f"fixed: {dict(COMMON_FIXED, **spec.get('fixed', {}))}")
    print(f"  {detect().describe()}")

    t0 = time.perf_counter()
    buckets, rows = build_buckets(table, args.buckets)
    t_pre = time.perf_counter() - t0
    work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets) / 1e6
    print(f"  precompute {t_pre:.1f}s   kernel work {work:.0f}M elements")

    residual = make_residual(buckets, args.chunk, spec["E_g"])
    fixed = dict(COMMON_FIXED, **spec.get("fixed", {}))
    d0 = dict(fixed, **spec["start"])
    t0 = time.perf_counter()
    r = jax.block_until_ready(residual(d0))
    print(f"  first residual (incl. compile) {time.perf_counter()-t0:.1f}s")
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(residual(d0))
        ts.append(time.perf_counter() - t0)
    t_res = float(np.median(ts))
    n_data, chi2_0 = int(r.shape[0]), float(jnp.sum(r ** 2))
    print(f"  warm residual {t_res*1e3:.0f} ms   start chi2 {chi2_0:.4e}  "
          f"red {chi2_0/(n_data-len(spec['start'])):.1f}")
    print(f"  projected CMA {args.cma_evals} evals ~ "
          f"{args.cma_evals*t_res/60:.0f} min")
    if args.size_only:
        return

    params = Parameters()
    for k, v in fixed.items():
        params.add(k, v, vary=False)
    for k, v in spec["start"].items():
        lo, hi = BOUNDS[k]
        params.add(k, v, vary=True, min=lo, max=hi)

    cfg = RetrievalConfig(medium_name=args.medium,
                          cma_maxfevals=args.cma_evals, cma_seed=42,
                          max_grid_elements=max(
                              b.grid.n_T * b.grid.n_t for b in buckets),
                          verbose=True)
    res = retrieve(residual, params, cfg, phases=args.phases)

    print(f"\n== {res.method} ==  {sum(res.timings.values()):.0f}s  "
          f"{ {k: round(v) for k, v in res.timings.items()} }")
    for tag, inf_ in (("global", res.global_result), ("local", res.local_result)):
        if inf_ and inf_.get("n_nonfinite"):
            print(f"  [{tag}] non-finite evaluations: {inf_['n_nonfinite']}")
    if res.local_result:
        li = res.local_result
        print(f"  LM: {li['n_iter']} iters, {li['n_jacobian']} jacobians, "
              f"mode={li['jacobian_mode']}, stop='{li['stop_reason']}'")
    print(f"  chi2 {res.chisqr:.6e}   red-chi2 {res.redchi:.4f}   "
          f"ndata {res.ndata}  nvarys {res.nvarys}")
    for k in res.var_names:
        p = res.params[k]
        lo, hi = BOUNDS[k]
        at = ""
        if abs(p.value - lo) <= 1e-6 * max(1.0, abs(lo)):
            at = "  <-- AT LOWER BOUND"
        elif abs(p.value - hi) <= 1e-6 * max(1.0, abs(hi)):
            at = "  <-- AT UPPER BOUND"
        e = "n/a" if p.stderr is None else f"{p.stderr:.4g}"
        print(f"    {k:3s} {p.value:12.6f}  +/- {e:>10s}   "
              f"[{lo}, {hi}]{at}")

    if res.covar is not None:
        sd = np.sqrt(np.diag(res.covar))
        C = res.covar / np.outer(sd, sd)
        names = res.var_names
        print("\n  correlation matrix (Laplace):")
        print("        " + "".join(f"{k:>8s}" for k in names))
        for i, k in enumerate(names):
            print(f"    {k:4s}" + "".join(f"{C[i, j]:8.3f}"
                                          for j in range(len(names))))
        iu = np.triu_indices(len(names), 1)
        w = int(np.argmax(np.abs(C[iu])))
        pair = (names[iu[0][w]], names[iu[1][w]])
        print(f"    strongest: {pair[0]}-{pair[1]} = {C[iu][w]:+.4f}"
              + ("   <-- degenerate; not separately identifiable"
                 if abs(C[iu][w]) > 0.99 else ""))

    print("\nout-of-sample validation (interleaved wavelengths)")
    v_buckets, _ = build_buckets(val_table, args.buckets)
    v_residual = make_residual(v_buckets, args.chunk, spec["E_g"])
    v_sigma = np.concatenate([np.asarray(b.sigma) for b in v_buckets])
    vstats = validation_metrics(v_residual, res.params, v_sigma)
    print(f"    N {vstats['N']}   chi2 {vstats['chisqr']:.4e}   "
          f"redchi {vstats['redchi']:.2f}   rmse {vstats['rmse']:.4e}")
    print(f"    in-sample redchi {res.redchi:.2f}  -> ratio "
          f"{vstats['redchi']/max(res.redchi,1e-30):.2f}")
    res.val_stats = {"wavelength_interleaved": vstats}

    out = dict(medium=args.medium, csv=spec["csv"],
               intensity=spec["intensity"], E_g=spec["E_g"],
               n_pulses=int(len(table)), cycles=CYCLES, cep=CEP,
               step_nm=STEP_NM, dt=DT, dT=DTT, refine=REFINE,
               chi2=res.chisqr, redchi=res.redchi, ndata=res.ndata,
               best={k: res.params[k].value for k in res.var_names},
               stderr={k: res.params[k].stderr for k in res.var_names},
               validation=vstats, timings=res.timings, method=res.method)
    path = HERE / f"results_scan_{args.medium}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
