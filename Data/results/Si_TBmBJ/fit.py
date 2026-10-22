"""Si, TBmBJ: GASFIR fit to the SALMON single-pulse TDDFT scan.

    python Data/results/Si_TBmBJ/fit.py                  # full fit
    python Data/results/Si_TBmBJ/fit.py --phases global,local
    python Data/results/Si_TBmBJ/fit.py --plot-only      # redraw from the result

Writes everything to this folder (or ``--out``), wherever it is run from.
The procedure is gasfir_jax.retrieval's; what is specific to Si is the block
of settings below.  No validation split: every point above the noise floor is
fitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gasfir_jax.datasets import build_dataset, load_table
from gasfir_jax.kernel import KernelParams
from gasfir_jax.normalization import convert_units
from gasfir_jax.observables import ionization_probability_batch
from gasfir_jax.parameter_sets import get_parameters
from gasfir_jax.retrieval import (
    RetrievalConfig,
    cold_start_params,
    generate_corner_plot,
    generate_points_plot,
    generate_trace_plot,
    load_result,
    retrieve,
    save_result,
    scan_curves,
    setup_parameters,
)

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# --- Si ----------------------------------------------------------------------
NAME = "Si_TBmBJ"
#: Y = holes (n_h) per atom: they count every excitation out of the valence
#: bands.  n_e (electrons projected on the 16 conduction bands kept) misses
#: those driven higher: n_h/n_e - 1 reaches 12 % at 0.5 V/A within 900-1500 nm
#: and 52 % at 3800 nm, 0.4 V/A.  The n_e table is Si_xc_TBmBJ.csv.
TABLE = ROOT / "Data/Unprocessed/Si_xc_TBmBJ_nh.csv"
CELL = get_parameters(NAME).cell  # SALMON's 8-atom cubic cell, 10.26 bohr
#: Below this n_e is TDDFT noise, not injection; such points would dominate
#: chi2 at a 5 % relative error.  Applied in n_e per nm^3, as the legacy cut.
#: 1e-3, not legacy's 1e-5: it drops exactly the seven 0.05 V/A points
#: (1.2e-5 to 6.9e-4 nm^-3).  Two of them, 1000 and 1100 nm, carried 63 % of
#: the legacy fit's chi2, and in SiO2 the lowest-field points flatten onto a
#: noise floor.  The lowest point kept is 1.26e-3 (1500 nm, 0.1 V/A).
MIN_NE_NM3 = 1e-3
#: Only wavelengths from here up are fitted.  Below 900 nm the yields pin m_eff at
#: ~0.08, where the model's slow-field (TIPTOE) response has the wrong sign;
#: from 900 nm on, m_eff = 0.104 costs only delta-chi2 = 13 (an LM profile).
MIN_WAVELENGTH_NM = 900.0
#: Above this fraction of the valence electrons promoted, the valence band is
#: depleted too far for GASFIR's picture to hold.
MAX_INJECTION = 0.10
VALENCE_PER_ATOM = 4.0  # 8 atoms x 4 valence electrons / 8
RELATIVE_SIGMA = 0.05
#: The default dT accuracy target; measured 3e-4 from converged on this set.
DT_TARGET = 1e-3
#: Cold start in the standard per-atom box: legacy's Si a0 (1919 per atom) is
#: far outside every other material's range, and this tests whether Si fits
#: inside it.  E_g from the stored set; m_eff is free for a solid.
INITIAL, BOUNDS = cold_start_params(get_parameters(NAME).values, cell=CELL)
INITIAL["m_eff"] = 0.2
#: m_eff >= 0.1: the 600-1500 nm yields alone put it at ~0.08, where the model's
#: response to a slow field has the wrong sign (static-field limit -0.06 against
#: +0.07 adiabatic; inverted 3600 nm TIPTOE trace).  It turns positive between
#: 0.08 and 0.12, and the >= 1200 nm data alone fit best at 0.12.
BOUNDS["m_eff"] = (0.1, 2.0)
#: a0 to 1e4 per atom: a cold start pinned a0 at the default ceiling, while the
#: legacy Si sets (1919 and 3379 per atom) fit the same points far better.
BOUNDS["a0"] = (BOUNDS["a0"][0], 1e4)
FIXED = ["a4"]
# -----------------------------------------------------------------------------


def select(table):
    """``(fitted, excluded)``: no validation split, only physical cuts.

    Excluded: below the noise floor, above ``MAX_INJECTION`` of the valence
    electrons, or below ``MIN_WAVELENGTH_NM``.  ``Y`` is per atom, so the
    yield limits are per atom too.
    """
    floor = convert_units(
        MIN_NE_NM3 * 0.0529177210903**3, CELL, "per_bohr3", "per_atom"
    )
    keep = (
        (table.Y >= floor)
        & (table.Y <= MAX_INJECTION * VALENCE_PER_ATOM)
        & (table.wavel >= MIN_WAVELENGTH_NM)
    )
    return table[keep].reset_index(drop=True), table[~keep].reset_index(drop=True)


#: Buckets by wavelength.  Every pulse in a bucket gets the grid of its longest
#: one, so 900-4200 nm needs more than 4: 8 cut the kernel work from 1.26e9
#: to 0.94e9 grid elements per evaluation.
N_BUCKETS = 8


def build_buckets(table, n_buckets=N_BUCKETS):
    """Datasets sorted by wavelength, so similar pulses share a grid."""
    order = np.argsort(table.wavel.to_numpy(), kind="stable")
    return [
        build_dataset(
            table.iloc[idx], relative_sigma=RELATIVE_SIGMA, dT_target=DT_TARGET
        )
        for idx in np.array_split(order, min(n_buckets, len(table)))
    ]


def make_residual(sets):
    """``f(values) -> (model - Y) / sigma``, with ``Y`` and ``a0`` per atom."""

    def residual(values):
        p = KernelParams(**values)
        return jnp.concatenate(
            [
                (
                    ionization_probability_batch(
                        d.fields,
                        d.grid,
                        p,
                        return_electron_density=True,  # uncapped n_e, a solid
                        chunk_size="auto",
                    )
                    - d.target
                )
                / d.sigma
                for d in sets
            ]
        )

    return residual


def report(result):
    a0 = result.params["a0"].value
    print(f"  redchi {result.redchi:.3f}  ({result.ndata} points, {result.method})")
    for k in result.var_names:
        p = result.params[k]
        err = f" +- {p.stderr:.3g}" if p.stderr else ""
        print(f"    {k:6s} {p.value:.6g}{err}")
    for unit in ("per_cell", "per_bohr3"):
        print(f"    a0 {unit:9s} {convert_units(a0, CELL, 'per_atom', unit):.6g}")


def plot(result, fitted, excluded, out):
    fields = sorted(set(fitted.E0) | set(excluded.E0))
    pts = np.concatenate([fitted.wavel, excluded.wavel])
    wl = np.linspace(pts.min(), pts.max(), 40)
    curves = dict(
        fields_VA=fields,
        wavelengths_nm=wl,
        Y=scan_curves(result.params.values_dict, fields, wl, dT_target=DT_TARGET),
    )
    generate_points_plot(
        fitted,
        out / f"{NAME}_fit.png",
        excluded=excluded,
        curves=curves,
        cell=CELL,
        title=(
            f"{NAME}: {len(fitted)} fitted, {len(excluded)} excluded by cuts "
            f"(red$\\chi^2$ {result.redchi:.2f})"
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phases", default="global,local,mcmc")
    ap.add_argument("--cma-evals", type=int, default=3000)
    ap.add_argument("--cma-restarts", type=int, default=None)
    ap.add_argument(
        "--cma-plateau",
        type=float,
        default=None,
        help="plateau stop threshold; default: the package's (0.1 %%); 0 = off",
    )
    ap.add_argument("--mcmc-steps", type=int, default=3000)
    ap.add_argument(
        "--mcmc-resume",
        action="store_true",
        help="continue the chain stored in --out instead of starting a new one; "
        "use with --phases local,mcmc --start-from <out>/Si_TBmBJ_local_result.json",
    )
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE, help="default: this folder")
    ap.add_argument(
        "--start-from",
        type=Path,
        default=None,
        help="start from a saved result's values, e.g. the *_local_result.json "
        "a run writes before MCMC; use with --phases local,mcmc",
    )
    ap.add_argument(
        "--fix",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="hold a parameter fixed at VALUE (repeatable), e.g. --fix m_eff=1; "
        "use with --out so the run does not overwrite the free fit",
    )
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    fitted, excluded = select(load_table(TABLE))
    print(f"{NAME}: {len(fitted)} fitted, {len(excluded)} excluded (physical cuts)")
    result_path = out / f"{NAME}_result.json"

    if args.plot_only:
        result = load_result(result_path)
    else:
        sets = build_buckets(fitted)
        initial = dict(INITIAL)
        if args.start_from is not None:
            start = load_result(args.start_from).params
            initial.update({k: start[k].value for k in initial if k in start})
            print(f"starting from {args.start_from}: {initial}")
        fixed = list(FIXED)
        for item in args.fix:
            k, v = item.split("=", 1)
            if k not in initial:
                raise SystemExit(f"--fix {item}: unknown parameter {k!r}")
            initial[k] = float(v)
            fixed.append(k)
        if args.fix:
            print(f"fixed: {', '.join(args.fix)}")
        params = setup_parameters(
            initial,
            fixed_params=fixed,
            is_crystal=True,
            cell=CELL,
            param_bounds=BOUNDS,
            verbose=True,
        )
        config = RetrievalConfig(
            medium_name=NAME,
            output_dir=str(out),
            cell=CELL,
            cma_maxfevals=args.cma_evals,
            **(
                {}
                if args.cma_plateau is None
                else {"cma_plateau_thr": args.cma_plateau}
            ),
            **(
                {} if args.cma_restarts is None else {"cma_restarts": args.cma_restarts}
            ),
            mcmc_nsteps=args.mcmc_steps,
            mcmc_resume=args.mcmc_resume,
            # What one walker costs, so MCMC can batch walkers on a GPU.
            max_batch_elements=max(len(d) * d.grid.n_T * d.grid.n_t for d in sets),
            verbose=True,
        )
        result = retrieve(make_residual(sets), params, config, phases=args.phases)
        save_result(result, result_path)
        if result.flat_samples is not None:
            generate_corner_plot(result, out / f"{NAME}_corner.png")
        if result.chain is not None:
            generate_trace_plot(
                result.chain, result.var_names, out / f"{NAME}_trace.png"
            )
    report(result)
    plot(result, fitted, excluded, out)
    print(f"  written to {out}")


if __name__ == "__main__":
    main()
