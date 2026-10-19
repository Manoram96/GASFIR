"""SiO2 (alpha-quartz), TBmBJ: GASFIR fit to the SALMON single-pulse TDDFT scan.

    python Data/results/SiO2_TBmBJ/fit.py                  # full fit
    python Data/results/SiO2_TBmBJ/fit.py --phases global,local
    python Data/results/SiO2_TBmBJ/fit.py --plot-only      # redraw from the result

Writes everything to this folder (or ``--out``), wherever it is run from.
The procedure is gasfir_jax.retrieval's; what is specific to SiO2 is the block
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

# --- SiO2 --------------------------------------------------------------------
NAME = "SiO2_TBmBJ"
TABLE = ROOT / "Data/Unprocessed/SiO2_xc_TBmBJ.csv"  # Y = n_e per atom
CELL = get_parameters(NAME).cell  # SALMON's 18-atom orthorhombic quartz cell
#: Below this n_e is TDDFT noise, not injection; such points would dominate
#: chi2 at a 5 % relative error.  Applied in n_e per nm^3, as the legacy cut.
MIN_NE_NM3 = 1e-5
#: Above this fraction of the valence electrons promoted, the valence band is
#: depleted too far for GASFIR's picture to hold.
MAX_INJECTION = 0.10
VALENCE_PER_ATOM = 96 / 18  # 96 valence electrons per 18-atom cell
RELATIVE_SIGMA = 0.05
#: Stricter than the 1e-3 default: at the default dT (0.286 a.u. for
#: 1120-1400 nm) a weak point was 25 % from converged -- the high photon
#: order of a 10 eV gap makes the oscillatory integral cancel hard.  At
#: half that dT every point is within 3e-4.
DT_TARGET = 1e-4
#: Cold start, as for Si: neutral starting values and the standard boxes
#: (a3 down to -50, which contains the stored set's -30).  Only E_g is taken
#: from the stored set, because the gap is known from the band structure;
#: m_eff is free for a solid.
INITIAL, BOUNDS = cold_start_params(get_parameters(NAME).values, cell=CELL)
INITIAL["m_eff"] = 0.2
BOUNDS["m_eff"] = (0.02, 2.0)
#: a3 down to -150: a cold start piled up against the default -50 (a3 = -44,
#: posterior cut off by the box); only the side it presses on is widened.
BOUNDS["a3"] = (-150.0, BOUNDS["a3"][1])
FIXED = ["a4"]
# -----------------------------------------------------------------------------


def select(table):
    """``(fitted, excluded)``: no validation split, only physical cuts.

    Excluded: below the noise floor, or above ``MAX_INJECTION`` of the
    valence electrons.  ``Y`` is per atom, so both limits are per atom too.
    """
    floor = convert_units(
        MIN_NE_NM3 * 0.0529177210903**3, CELL, "per_bohr3", "per_atom"
    )
    keep = (table.Y >= floor) & (table.Y <= MAX_INJECTION * VALENCE_PER_ATOM)
    return table[keep].reset_index(drop=True), table[~keep].reset_index(drop=True)


def build_buckets(table, n_buckets=4):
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
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE, help="default: this folder")
    ap.add_argument(
        "--start-from",
        type=Path,
        default=None,
        help="start from a saved result's values, e.g. the *_local_result.json "
        "a run writes before MCMC; use with --phases local,mcmc",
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
        params = setup_parameters(
            initial,
            fixed_params=FIXED,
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
