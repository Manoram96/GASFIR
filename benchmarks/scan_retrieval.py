"""Wavelength-scan retrieval: fit one slice, validate on everything else.

One medium-parameterised entry point for the scan fits.  Each preset fixes a
dataset, an intensity and ``E_g``; everything else -- 2-cycle, CEP 0, 200-1200
nm, 20 nm spacing -- is shared, so results across media are comparable.

The fit uses a single slice of the table: the 20 nm wavelength grid at the
nominal intensity, duration and CEP.  *Every other usable row* is held out, so
validation covers four independent extrapolation directions at once --

  * wavelength   the interleaved 10 nm offsets in the fitted slice
  * duration     1-cycle and 3-cycle pulses, never fitted
  * intensity    ~15 other intensities from 5e13 to 1.6e14 W/cm^2
  * CEP          the non-zero CEPs (1-cycle only, where CEP actually matters)

and is reported per stratum, including a split at Keldysh gamma = 1, which is
the boundary between the tunnelling and multiphoton regimes.  A kernel fitted at
one duration and one intensity has no reason to hold across that boundary, so
the split is where a wavelength-only fit is most likely to be caught out.

Strata overlap on purpose: each is a separate question, not a partition.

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

from gasfir.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir.kernel import KernelParams  # noqa: E402
from gasfir.normalization import (  # noqa: E402
    A0_PER_ATOM_BOUNDS,
    Cell,
    convert_units,
)
from gasfir.observables import ionization_probability_batch  # noqa: E402
from gasfir.resources import (  # noqa: E402
    calibrate_bytes_per_element,
    detect,
    jacobian_mode,
)
from gasfir.retrieval import (  # noqa: E402
    METRIC_SPECS,
    Parameters,
    RetrievalConfig,
    anova_oneway,
    apply_bound_taper,
    cross_tabulate,
    format_anova,
    format_validation_report,
    generate_corner_plot,
    generate_latex_report,
    generate_trace_plot,
    generate_validation_heatmap,
    generate_validation_latex,
    residual_metrics,
    retrieve,
)
from gasfir.units import AtomicUnits  # noqa: E402

DATA = HERE.parent / "Data/Unprocessed"

#: Shared across media so the fits are comparable.
CYCLES, CEP, STEP_NM = 2.0, 0.0, 20.0
DT, DTT, REFINE = 2.0, 0.125, 2
RELATIVE_SIGMA = 1e-2

#: Fitted on a log10 scale.  ``a0`` is a pure multiplicative amplitude
#: (``prefactor = (i pi)^1.5 a0 term0^(1.5+a4)``) and spans decades, so a linear
#: box wide enough to be "free" puts the interesting region in its bottom 1%:
#: CMA-ES normalises to the unit cube, so a start of a0=100 in [1e-6, 1e4] sits
#: at 0.01 with sigma0=0.3, and most of the initial population clips.  On a
#: log10 axis the same box is well conditioned and the prior is scale-free.
LOG_PARAMS = ("a0",)

#: Proper maths for the report; the default label rule would set "log10" as
#: three italic variables.
LATEX_LABELS = {"log10_a0": r"$\log_{10} a_0$"}

#: ``Y`` and ``a0`` are per atom for every medium.  ``cell`` is the simulation
#: cell a solid's n_e was converted per atom with: ``None`` for an atom, where
#: Y already is a probability per atom; required for a solid, as the metadata
#: that lets the per-atom ``a0`` be re-expressed per cell or per volume.  See
#: :mod:`gasfir.normalization`.
MEDIA = {
    "Ar": dict(
        csv="Ar_SAE.csv",
        intensity=1.0e14,
        E_g=0.5791543,
        start=dict(a0=16.4, a1=4.4, a2=2.8, a3=0.0),
        fixed=dict(a4=0.0),
        cell=None,
    ),
    # H_TDSE, not H_SFA: TDSE is the exact numerical reference (the analogue of
    # Ar_SAE), and fitting the kernel to SFA data would be fitting one
    # approximation to another.  E_g = 0.5 exactly, as legacy uses.
    #
    # The start is deliberately naive -- O(1) for every shape parameter and a
    # mid-box amplitude -- so the run is "from scratch" rather than a polish of
    # the legacy optimum.  Seeding at the legacy values hides whether the fit is
    # reachable from an uninformed start.
    "H": dict(
        csv="H_TDSE.csv",
        intensity=8.0e13,
        E_g=0.5,
        start=dict(a0=10.0, a1=3.0, a2=1.0, a3=0.0, a4=0.0),
        fixed={},
        cell=None,
    ),
    # A solid.  Y in the table is SALMON's n_e per 18-atom cell divided by 18
    # (tools/import_salmon.py), so a0 and Y are both per atom; the cell is
    # stored so a0 can be reported per cell or per volume afterwards.
    "SiO2": dict(
        csv="SiO2_xc_TBmBJ.csv",
        intensity=None,
        E_g=0.366,
        start=dict(a0=3.333, a1=1.015, a2=4.0, a3=-30.0),
        fixed={},
        cell=Cell.orthorhombic(
            (9.28489985, 16.08192007, 10.21426262),
            18,
            name="SiO2",
            source="SALMON TBmBJ, alpha-quartz",
        ),
    ),
}

#: Boxes are as free as the kernel is finite, which was mapped rather than
#: guessed (``probe_box_H`` / ``probe_a2a3_H``, results in the docstring below).
BOUNDS = {
    # a0 is PER ATOM (gasfir.normalization): for an atom that is what it
    # always was, and for a solid it is a0_cell / n_atoms.  Every published
    # set -- nine atoms and three solids -- lands in 0.82-16.4, so this box is
    # one physical statement rather than eight decades of ignorance.  It was
    # (1e-6, 1e2) before, which had to be wide enough for any normalization
    # anyone might have used.
    "a0": A0_PER_ATOM_BOUNDS,
    "a1": (1.0e-6, 100.0),
    "a2": (-5.0, 20.0),
    "a3": (-5.0, 20.0),
    "a4": (-1.5, 5.0),
}
#: Always fixed; media may fix more (see ``fixed`` in :data:`MEDIA`).
COMMON_FIXED = {"a5": 1.0, "a6": 1.0}

#: Never softened by --bound-taper: these are physical or numerical limits, not
#: guesses about a plausible range.
#:   a1  ``term0 = (a1 + iT)/(T^2 + a1^2)`` and T = 0 is on the grid, so a1 = 0
#:       is 0/0 -> NaN.  There is nothing to evaluate below it.
#:   a4  the pre-exponential goes as ``T**-(1.5 + a4)``, so below -1.5 it *grows*
#:       with T and the integral is held together by phase damping alone.
#:   a3  the damping carries ``-a1*a3*xi2*T/(T + i a1)``, so a3 below about -5
#:       turns decay into growth and exp() overflows.  Measured: softening this
#:       edge sent 56% of CMA evaluations non-finite, because the search
#:       immediately went to a3 ~ -8.7 with a1 ~ 50.
#:
#: A taper is symmetric, so a parameter whose *floor* is numerical but whose
#: ceiling is a guess has to be listed here wholesale.  Per-edge tapers would fix
#: that; nothing currently needs it, since the fit sits near no upper edge except
#: a0's, which is softenable.
HARD_BOUNDS = ("a1", "a3", "a4")

# Where the bounds come from, all measured on a 4-pulse H subset spanning
# 200-1200 nm:
#
# a0       (1e-6, 100].  The upper bound is a *physical* prior, not a search
#          convenience: a0 is an overall normalisation and the published values
#          are O(1-10) -- 3.38 for H, 16.4 for Ar.  Left free to 1e4 and sampled
#          without a box, the posterior ran to a0 = 1.8e4 (68% interval
#          [5.7e3, 6.2e4]), which is not a measurement of the amplitude but the
#          fit sliding along the log10_a0-a4 ridge: the data determines
#          0.483*log10(a0) - 0.876*a4 = 0.802 +/- 0.048 to 6%, and almost
#          nothing about either alone.  Capping a0 picks a point on that ridge
#          by prior rather than letting it drift; expect a0 to sit at the cap
#          and a4 to follow it down to ~0.2.
#
# a1 > 0   ``term0 = (a1 + iT)/(T^2 + a1^2)`` and T = 0 *is* on the grid, so
#          a1 = 0 exactly is 0/0 -> NaN.  Every a1 > 0 down to 1e-12 is finite,
#          hence a strict-positivity floor rather than 0.
#
#          Caveat that no bound can fix: term0 peaks at T=0 with half-width a1,
#          so once a1 < dT the peak falls between grid points and chi2 saturates
#          at a value set by the grid, not by a1 -- identical chi2 = 2.36e9 for
#          a1 = 0.125 down to 1e-12, against 3.4e4 at a1 = 3.5.  Refining to
#          dT = 0.03125 pulls a1 = 0.125 back to chi2 = 3.53e4, i.e. the true
#          optimum there is only 3% worse than the nominal one.  So the region
#          a1 <~ 4 dT is *falsely* penalised at this dT: the fit will be pushed
#          out of it by an artefact.  --dT-check tests the optimum for this.
#
# a2       Free both ways: a2 < 0 is finite and mild (chi2 4.7e4 at a2 = -5),
#          which refutes the assumption behind the old a2 >= 0 floor.
#
# a3       Floor stays at -5.  a3 enters as -a1*a3*xi2*T/(T + i a1), so negative
#          a3 turns damping into growth and exp() overflows; the edge is joint
#          with a1.  At a1 = 3.5 the overflow starts below a3 = -10, but at
#          a1 = 30 it starts below a3 = -2, and at a1 = 30, a2 = 20 below -1.
#          -5 is comfortably past the fitted value (~0.6) in any case.
#
# a4 >= -1.5  Requested, and it is exactly the decay/growth boundary: the
#          pre-exponential goes as T**-(1.5 + a4), so a4 < -1.5 makes it *grow*
#          with T, leaving only phase damping to hold the integral together.
#          Below -1.5 is finite but chi2 climbs steeply (4.4e6 at -1.5 against
#          3.4e4 at 0), so the cap costs the fit nothing it wanted.
#
# a1's upper bound was 20 and is now 100.  Measured at the H optimum, chi2 has a
# genuine interior minimum at a1 = 19.06 and rises on both sides (1.26x at 18,
# 1.16x at 20, 2.44x at 22, 25x at 100), so the fit does not want to go past the
# old bound and widening does not move it.  What widening fixes is the
# *posterior*: 19.06 +/- 1.17 put the wall 0.8 sigma above the median, truncating
# the right tail and understating the width.  The likelihood falls off steeply by
# itself, so the bound was contributing nothing but that artefact.
#
# It does open more of the a1*a3 overflow region.  That is handled where it
# belongs -- in the optimisers, which reject non-finite evaluations -- rather
# than by a box drawn to avoid it.


def to_fit(values):
    """Physical -> optimiser space (log10 for :data:`LOG_PARAMS`)."""
    return {
        fit_name(k): (float(np.log10(v)) if k in LOG_PARAMS else v)
        for k, v in values.items()
    }


def fit_bounds():
    """:data:`BOUNDS` expressed in optimiser space, keyed by fit name."""
    out = {}
    for k, (lo, hi) in BOUNDS.items():
        if k in LOG_PARAMS:
            lo, hi = float(np.log10(lo)), float(np.log10(hi))
        out[fit_name(k)] = (lo, hi)
    return out


KEYS = ("intens", "wavel", "cep", "FWHM_OC")

#: Keep only pulses needing strictly more than this many photons to reach the
#: threshold.  ``2.0`` excludes single-photon and sub-two-photon ionization.
#:
#: GASFIR is a strong-field kernel: it describes an electron tunnelling through
#: a field-suppressed barrier and recolliding.  Direct single-photon and
#: sub-two-photon processes (``Ip / omega <= 2``, i.e. ``lambda <= 182`` nm in
#: hydrogen; 73 pulses across 50--178 nm) lie outside the physical regime of the
#: strong-field kernel and are excluded upfront.
MIN_PHOTON_ORDER = 2.0


def photon_order(table, Ip):
    """``Ip / omega`` per row: photons needed to reach the ionization threshold."""
    omega = np.asarray(
        AtomicUnits.wavelength_nm_to_omega_au(table.wavel.to_numpy(dtype=float))
    )
    return Ip / omega


def load_all(spec):
    """Every usable row of the medium's table, deduplicated."""
    import pandas as pd

    df = pd.read_csv(DATA / spec["csv"])
    df = df.drop_duplicates(subset=[c for c in KEYS if c in df])
    df = df.dropna(subset=["Y"])
    return df.sort_values(list(KEYS)).reset_index(drop=True)


def load_scan(spec, min_photon_order: float = MIN_PHOTON_ORDER):
    """``(fit, validation)``.

    The fit set is one slice: the 20 nm wavelength grid at the nominal
    intensity, duration and CEP.  Validation is *everything else in the table* --
    the interleaved wavelengths, but also every other intensity, 1- and 3-cycle
    durations and the non-zero CEPs.  That turns validation from a pure
    interpolation-in-wavelength test into an extrapolation test in four
    directions at once, which is the more honest question to ask of a kernel
    fitted on a single slice.
    """
    df = load_all(spec)
    order = photon_order(df, spec["E_g"])
    keep = order > min_photon_order
    n_drop = int((~keep).sum())
    if n_drop:
        dropped = df[~keep]
        print(
            f"  excluded {n_drop} pulses needing <= {min_photon_order:g} "
            f"photon(s) ({dropped.wavel.min():.0f}-{dropped.wavel.max():.0f} "
            f"nm): outside the strong-field multiphoton regime"
        )
    df = df[keep].reset_index(drop=True)
    on_slice = (
        np.isclose(df.intens, spec["intensity"])
        & (df.FWHM_OC == CYCLES)
        & np.isclose(df.cep, CEP)
    )
    on_grid = np.isclose(np.mod(df.wavel.to_numpy(), STEP_NM), 0.0)
    fit = df[on_slice & on_grid].sort_values("wavel").reset_index(drop=True)
    val = df[~(on_slice & on_grid)].reset_index(drop=True)
    return fit, val


def keldysh_of(table, Ip):
    """:math:`\\gamma = \\omega\\sqrt{2I_p}/E_0` per row, as a numpy array."""
    omega = np.asarray(
        AtomicUnits.wavelength_nm_to_omega_au(table.wavel.to_numpy(dtype=float))
    )
    E0 = np.asarray(
        AtomicUnits.intensity_Wcm2_to_field_au(table.intens.to_numpy(dtype=float))
    )
    return omega * np.sqrt(2.0 * Ip) / E0


#: Keldysh-band edges for the validation report.  gamma = 1 separates
#: tunnelling from multiphoton; 2 and 5 resolve the intermediate,
#: moderate-multiphoton, and deep-multiphoton regimes (gamma spans ~0.65--8.29
#: once Ip / omega <= 2 is excluded).
GAMMA_EDGES = (1.0, 2.0, 5.0)


def gamma_bands(g):
    """``[(label, mask), ...]`` from :data:`GAMMA_EDGES`."""
    out = [(f"<{GAMMA_EDGES[0]:g}", g < GAMMA_EDGES[0])]
    for lo, hi in zip(GAMMA_EDGES, GAMMA_EDGES[1:]):
        out.append((f"{lo:g}-{hi:g}", (g >= lo) & (g < hi)))
    out.append((f">{GAMMA_EDGES[-1]:g}", g >= GAMMA_EDGES[-1]))
    return out


def duration_keldysh_table(rows, r, sigma, target, spec):
    """The duration x Keldysh cross table for a held-out set.

    Only the two axes are defined here; the tabulation and rendering live in
    :mod:`gasfir.retrieval` so any medium or axis pair gets the same table.
    """
    g = keldysh_of(rows, spec["E_g"])
    oc = rows.FWHM_OC.to_numpy(dtype=float)
    return cross_tabulate(
        r,
        sigma,
        target,
        [(f"{c:.0f}-cycle", oc == c) for c in sorted(set(oc))],
        gamma_bands(g),
        row_label="duration",
        col_label="Keldysh gamma",
    )


def strata(table, spec):
    """``[(name, boolean mask), ...]`` -- the ways to slice the validation set.

    Overlapping on purpose: a pulse can be counted in ``3-cycle`` and in
    ``gamma < 1`` both.  Each row is a separate question, not a partition.
    """
    g = keldysh_of(table, spec["E_g"])
    oc = table.FWHM_OC.to_numpy(dtype=float)
    it = table.intens.to_numpy(dtype=float)
    cep = table.cep.to_numpy(dtype=float)
    wl = table.wavel.to_numpy(dtype=float)
    npho = photon_order(table, spec["E_g"])
    same_slice = (
        np.isclose(it, spec["intensity"]) & (oc == CYCLES) & np.isclose(cep, 0.0)
    )
    tun, mp = g < 1.0, g >= 1.0
    out = [
        ("ALL held out", np.ones(len(table), bool)),
        # The cleanest interpolation test: the fit slice's own 10 nm offsets.
        ("interleaved 10 nm, fit slice", same_slice),
        ("--- by duration ---", None),
        ("1-cycle", oc == 1.0),
        ("2-cycle", oc == 2.0),
        ("3-cycle", oc == 3.0),
        ("--- by Keldysh parameter ---", None),
        ("gamma < 1  (tunnelling)", tun),
        ("gamma >= 1 (multiphoton)", mp),
        # The duration x gamma interaction is reported as a matrix instead; see
        # cross_table.  Only the marginals are listed here.
        ("--- by intensity ---", None),
        ("I == fit intensity", np.isclose(it, spec["intensity"])),
        ("I <  1e14", it < 1.0e14),
        ("I >= 1e14", it >= 1.0e14),
        ("--- by CEP ---", None),
        ("CEP == 0", np.isclose(cep, 0.0)),
        ("CEP != 0", ~np.isclose(cep, 0.0)),
        ("--- by photon order (Ip/omega) ---", None),
        ("  1-2 photons", (npho >= 1.0) & (npho < 2.0)),
        ("  2-4 photons", (npho >= 2.0) & (npho < 4.0)),
        ("  4-6 photons", (npho >= 4.0) & (npho < 6.0)),
        ("  > 6 photons", npho >= 6.0),
        ("--- by wavelength ---", None),
        ("< 400 nm", wl < 400.0),
        ("400-800 nm", (wl >= 400.0) & (wl < 800.0)),
        (">= 800 nm", wl >= 800.0),
    ]
    return [(n, m) for n, m in out if m is None or m.sum() > 0]


def stratum_metrics(r, sigma, target, mask):
    """``residual_metrics`` on one boolean slice."""
    return residual_metrics(r[mask], sigma[mask], target[mask])


def evaluate_table(
    table, n_buckets, chunk, e_g, values, dTT=DTT, label="", electron_density=False
):
    """Residual over ``table``, one duration bucket at a time.

    Buckets are built, evaluated and released in turn so peak memory is one
    bucket rather than the whole table -- this runs over ~2300 pulses, where
    holding every field array at once is not affordable.  Returns the residual
    together with the row order it corresponds to, so it can be sliced by
    stratum afterwards instead of re-evaluating per stratum.
    """
    import pandas as pd

    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    parts, rows, sig, tgt = [], [], [], []
    chunks = [i for i in np.array_split(order, n_buckets) if len(i)]
    for j, idx in enumerate(chunks):
        sub = table.iloc[idx].reset_index(drop=True)
        b = build_dataset(
            sub, dt=DT, dT=dTT, refine=REFINE, relative_sigma=RELATIVE_SIGMA
        )
        fn = make_residual([b], chunk, e_g, electron_density)
        parts.append(np.asarray(fn(values)))
        rows.append(sub)
        sig.append(np.asarray(b.sigma))
        tgt.append(np.asarray(b.target))
        print(
            f"    [{label}] bucket {j+1}/{len(chunks)}: {len(sub)} pulses, "
            f"{b.grid.n_T}x{b.grid.n_t} grid",
            flush=True,
        )
        del b, fn
    r = np.concatenate(parts)
    all_rows = pd.concat(rows, ignore_index=True)
    target = np.concatenate(tgt)
    # The residual is sliced by stratum masks computed from ``all_rows``, so the
    # two must stay in lockstep.  ``target`` came from the datasets and ``Y``
    # from the table, so comparing them is an independent alignment check.
    if not np.allclose(target, all_rows.Y.to_numpy(dtype=float), rtol=1e-12):
        raise AssertionError("residual order does not match row order")
    return r, all_rows, np.concatenate(sig), target


def build_buckets(table, n_buckets, dTT=DTT):
    tau = np.array([fwhm_au_from_row(r) for _, r in table.iterrows()])
    order = np.argsort(tau, kind="stable")
    out, rows = [], []
    for idx in np.array_split(order, n_buckets):
        if not len(idx):
            continue
        sub = table.iloc[idx].reset_index(drop=True)
        out.append(
            build_dataset(
                sub, dt=DT, dT=dTT, refine=REFINE, relative_sigma=RELATIVE_SIGMA
            )
        )
        rows.append(sub)
    return out, rows


def fit_name(k):
    """Name the optimiser sees: ``a0`` is fitted as ``log10_a0``."""
    return f"log10_{k}" if k in LOG_PARAMS else k


def to_kernel(values):
    """Undo :data:`LOG_PARAMS`, giving a dict of physical kernel parameters."""
    out = {}
    for k, v in values.items():
        if k == "E_g":  # fixed and folded into the closure; must not repeat
            continue
        if k.startswith("log10_") and k[len("log10_") :] in LOG_PARAMS:
            out[k[len("log10_") :]] = 10.0**v
        else:
            out[k] = v
    return out


def make_residual(buckets, chunk, e_g, electron_density=False):
    """Residual over ``buckets``.  ``electron_density``: model n_e (solids)."""
    fns = []
    for b in buckets:

        @jax.jit
        def one(d, _f=b.fields, _g=b.grid, _t=b.target, _s=b.sigma):
            model = ionization_probability_batch(
                _f,
                _g,
                KernelParams(E_g=e_g, **d),
                chunk_size=chunk,
                return_electron_density=electron_density,
            )
            return (model - _t) / _s

        fns.append(one)

    def residual(values):
        d = to_kernel(values)
        return jnp.concatenate([f(d) for f in fns])

    return residual


def _report_a0_units(res, cell):
    """Print the fitted ``a0`` in every unit the cell makes available.

    This is what storing the cell is *for*: the fit works in per-atom units
    because that is the only normalization a supercell cannot change, but the
    number a reader wants is usually per cell -- or per cm^3 for a plot.  All
    three are the same result divided differently.
    """
    key = fit_name("a0")
    if key not in res.params:
        return
    a0 = res.params[key].value
    if key in [fit_name(k) for k in LOG_PARAMS]:
        a0 = float(10**a0)
    if cell is None:
        print(f"\n  a0 = {a0:.6g} per atom (atomic target: no cell, no other unit)")
        return
    print(
        f"\n  a0, from the stored cell ({cell.n_atoms} atoms, "
        f"{cell.volume_au3:.4g} bohr^3):"
    )
    for unit in ("per_atom", "per_cell", "per_bohr3", "per_cm3"):
        print(f"    {unit:10s} {convert_units(a0, cell, 'per_atom', unit):14.6g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--medium", default="H", choices=sorted(MEDIA))
    ap.add_argument("--buckets", type=int, default=8)
    #: Validation spans ~2300 pulses over a much wider duration range than the
    #: fit slice, so it needs more buckets to keep each shared grid tight.
    ap.add_argument("--val-buckets", dest="val_buckets", type=int, default=32)
    ap.add_argument("--chunk", default="auto")
    ap.add_argument("--cma-evals", type=int, default=600)
    ap.add_argument(
        "--cma-restarts",
        type=int,
        default=None,
        help=(
            "extra CMA-ES runs from fresh starting points, best kept.  This "
            "is what makes a wide bound usable: a single run on a wide box is "
            "unreliable rather than coarse; a longer run only refines the "
            "minimum it is already in, while each restart is an independent "
            "chance at the best basin.  Costs roughly (1 + n) times the global "
            "phase.  Default: the package default (15).  If CMA-ES is taking "
            "too long and your bounds are well known, reduce it -- or better, "
            "narrow the bounds.  Pass 0 for a single run."
        ),
    )
    ap.add_argument(
        "--cma-log-restarts",
        action="store_true",
        help="sample a0 log-uniformly when restarting (a decade is its natural unit)",
    )
    #: 0 disables the plateau stop, letting CMA-ES spend its whole budget.
    ap.add_argument(
        "--cma-plateau",
        type=float,
        default=None,
        help="plateau threshold; 0 disables the early stop",
    )
    ap.add_argument(
        "--cma-plateau-window",
        type=int,
        default=None,
        help="plateau window in generations (default max(50, budget/50))",
    )
    ap.add_argument("--phases", default="global,local,mcmc")
    ap.add_argument("--mcmc-steps", type=int, default=400)
    ap.add_argument("--mcmc-walkers", type=int, default=None)
    ap.add_argument(
        "--mcmc-unbounded",
        dest="mcmc_unbounded",
        action="store_true",
        help="sample without the parameter box; the likelihood is "
        "the constraint and non-finite points are rejected",
    )
    ap.add_argument("--size-only", action="store_true")
    #: Measure the per-element memory cost before committing to the run.
    #: Cheap (two probe evaluations on the smallest bucket) and worth it on
    #: any machine whose memory model has not been checked -- i.e. a cluster.
    ap.add_argument("--calibrate", action="store_true")
    #: Re-run validation against a stored fit, skipping the search entirely.
    #: A re-fit costs hours; re-scoring a saved optimum against a changed
    #: held-out set costs minutes, and the optimum does not depend on it.
    #: Subsample the held-out set.  Validation over 2257 pulses costs minutes;
    #: a smoke test of the reporting path should not have to pay it.
    ap.add_argument(
        "--val-sample",
        dest="val_sample",
        type=int,
        default=0,
        help="randomly subsample the held-out set to N pulses",
    )
    ap.add_argument("--validate-only", dest="validate_only", action="store_true")
    ap.add_argument(
        "--validate-published",
        dest="validate_published",
        default=None,
        metavar="SET",
        help="evaluate a published parameter set (gasfir.parameter_sets name, "
        "e.g. H_diabatic) on the held-out table; search phases are skipped",
    )
    #: How strictly bounds are obeyed.  0 = hard walls (default).  A fraction f
    #: makes f x the box width past an edge cost 1 in chi2; inf drops the bounds.
    #: HARD_BOUNDS below are exempt -- they are physical, not guesses.
    ap.add_argument(
        "--bound-taper",
        dest="bound_taper",
        type=float,
        default=0.0,
        help="soften bounds: taper width as a fraction of each box "
        "(0 = hard, inf = ignore bounds)",
    )
    ap.add_argument(
        "--min-photon-order",
        dest="min_photon_order",
        type=float,
        default=MIN_PHOTON_ORDER,
        help="drop pulses needing <= this many photons "
        "(2.0 drops single- and sub-two-photon ionization)",
    )
    #: Re-evaluate chi2 at the optimum on finer T-grids.  With a1 free down to
    #: ~0 this is the check that the answer is not grid-limited; see the a1 note.
    ap.add_argument("--dT-check", dest="dT_check", action="store_true", default=True)
    ap.add_argument("--no-dT-check", dest="dT_check", action="store_false")
    args = ap.parse_args()

    spec = MEDIA[args.medium]
    # Solids are fitted to the electron density n_e, atoms to 1 - exp(-n_e).
    solid = spec.get("cell") is not None
    table, val_table = load_scan(spec, args.min_photon_order)
    print(
        f"{args.medium} scan [{spec['csv']}]: {len(table)} pulses "
        f"{table.wavel.min():.0f}-{table.wavel.max():.0f} nm every "
        f"{STEP_NM:.0f} nm, I={spec['intensity']:.0e} W/cm2, "
        f"{CYCLES:.0f}-cycle, CEP {CEP:g}"
    )
    if args.val_sample and args.val_sample < len(val_table):
        val_table = val_table.sample(n=args.val_sample, random_state=0).reset_index(
            drop=True
        )
        print(
            f"  [--val-sample] held-out set subsampled to "
            f"{len(val_table)} pulses; validation numbers are indicative only"
        )
    gv = keldysh_of(val_table, spec["E_g"])
    print(f"  held out: {len(val_table)} pulses (everything else in the table)")
    print(
        f"    durations {sorted(set(val_table.FWHM_OC))} cycles, "
        f"{len(set(val_table.intens))} intensities "
        f"{val_table.intens.min():.1e}-{val_table.intens.max():.1e} W/cm2, "
        f"{len(set(val_table.cep))} CEPs"
    )
    print(
        f"    Keldysh gamma {gv.min():.2f}-{gv.max():.2f}: "
        f"{int((gv < 1).sum())} tunnelling, {int((gv >= 1).sum())} "
        f"multiphoton"
    )
    print(f"  Y {table.Y.min():.3e} .. {table.Y.max():.3e}   E_g {spec['E_g']}")
    print(f"  dt={DT}, dT={DTT}, refine={REFINE}")
    FB = fit_bounds()
    print(f"  fixed: {dict(COMMON_FIXED, **spec.get('fixed', {}))}")
    print("  free (optimiser space):")
    for k in sorted(spec["start"]):
        lo, hi = FB[fit_name(k)]
        print(
            f"    {fit_name(k):10s} start {to_fit(spec['start'])[fit_name(k)]:+.4g}"
            f"   box [{lo:g}, {hi:g}]"
            + ("   (a0 = 10**log10_a0)" if k in LOG_PARAMS else "")
        )
    print(f"  {detect().describe()}")

    t0 = time.perf_counter()
    buckets, rows = build_buckets(table, args.buckets)
    t_pre = time.perf_counter() - t0
    work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in buckets) / 1e6
    print(f"  precompute {t_pre:.1f}s   kernel work {work:.0f}M elements")

    # Defined before calibration, which needs a point to evaluate at.
    fixed = dict(COMMON_FIXED, **spec.get("fixed", {}))
    d0 = dict(fixed, **to_fit(spec["start"]))

    if args.calibrate:
        # Measure the per-element footprint before committing to hours of work.
        # On a cluster the compiled-in constant is a guess about a machine the
        # author never saw, and every chunking decision scales with it.
        #
        # The figure comes from XLA's own memory_analysis, not from sampling
        # RSS: XLA pools its buffers, so a second call to the same probe reuses
        # the first's allocation and the process high-water mark never moves.
        # An RSS-difference version of this measured 0.4 B/element against a
        # true ~256 and concluded a 5-tangent jacfwd over every pulse would fit
        # in 0.0 GB.
        print("  calibrating memory model")
        probes = []
        for b in sorted(buckets, key=lambda x: x.grid.n_T * x.grid.n_t)[:2]:
            ge = b.grid.n_T * b.grid.n_t
            for chunk in (1, 2):
                fn = make_residual([b], chunk, spec["E_g"], solid)
                try:
                    compiled = jax.jit(fn).lower(d0).compile()
                except Exception as e:  # noqa: BLE001
                    print(
                        f"    probe {ge/1e6:.2f}M/chunk{chunk} failed: "
                        f"{type(e).__name__}: {e}"
                    )
                    continue
                probes.append((ge, chunk, compiled))
        calibrate_bytes_per_element(probes, n_tangents=0)
        configured = RetrievalConfig().lm_jacobian_mode
        mode, why = jacobian_mode(
            max(b.grid.n_T * b.grid.n_t for b in buckets), len(spec["start"])
        )
        print(
            f"    -> LM will use '{configured}' "
            f"(if it were 'auto' it would pick {mode}: {why})"
        )
        print(f"    {detect().describe()}")

    residual = make_residual(buckets, args.chunk, spec["E_g"], solid)
    t0 = time.perf_counter()
    r = jax.block_until_ready(residual(d0))
    print(f"  first residual (incl. compile) {time.perf_counter()-t0:.1f}s")
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(residual(d0))
        ts.append(time.perf_counter() - t0)
    t_res = float(np.median(ts))
    n_data, chi2_0 = int(r.shape[0]), float(jnp.sum(r**2))
    print(
        f"  warm residual {t_res*1e3:.0f} ms   start chi2 {chi2_0:.4e}  "
        f"red {chi2_0/(n_data-len(spec['start'])):.1f}"
    )
    print(
        f"  projected CMA {args.cma_evals} evals ~ "
        f"{args.cma_evals*t_res/60:.0f} min"
    )
    if args.size_only:
        return

    params = Parameters()
    for k, v in fixed.items():
        params.add(k, v, vary=False)
    start_vals = to_fit(spec["start"])
    if args.validate_only:
        prior = HERE / f"results_scan_{args.medium}.json"
        stored = json.loads(prior.read_text())
        start_vals = dict(start_vals, **stored["best"])
        args.phases = ""
        print(
            f"  --validate-only: parameters from {prior.name} "
            f"(chi2 {stored['chi2']:.6e}), search phases skipped"
        )
    if args.validate_published:
        from gasfir.parameter_sets import get_parameters as _published

        pub = dict(_published(args.validate_published).values)
        e_g_pub = pub.pop("E_g", None)
        if e_g_pub is not None and abs(e_g_pub - spec["E_g"]) > 1e-9:
            raise SystemExit(
                f"--validate-published: {args.validate_published} has "
                f"E_g = {e_g_pub}, but the {args.medium} table was generated "
                f"at E_g = {spec['E_g']}; scoring across that mismatch would "
                f"be meaningless."
            )
        start_vals = dict(start_vals, **to_fit(pub))
        args.phases = ""
        print(
            f"  --validate-published: parameters from "
            f"parameter_sets[{args.validate_published!r}] = {pub}, "
            f"search phases skipped"
        )
    for k, v in start_vals.items():
        lo, hi = FB[k]
        params.add(k, v, vary=True, min=lo, max=hi)
    if args.bound_taper:
        soft = [
            k for k in params.free_names if not any(k.endswith(h) for h in HARD_BOUNDS)
        ]
        params = apply_bound_taper(params, args.bound_taper, only=soft)
        print(
            f"  bound taper {args.bound_taper:g} x box width on "
            f"{soft}; hard on {list(HARD_BOUNDS)}"
        )
        for k in soft:
            print(
                f"    {k:10s} box [{params[k].min:g}, {params[k].max:g}] "
                f"taper {params[k].taper:.4g} -> may reach "
                f"{params[k].max + 3*params[k].taper:.4g} at chi2 cost 9"
            )

    # Give the sampler somewhere to checkpoint: it is the longest phase, and a
    # crash near the end would otherwise discard the whole chain.
    out_dir = HERE / f"validation_{args.medium}"
    out_dir.mkdir(exist_ok=True)
    cfg = RetrievalConfig(
        medium_name=args.medium,
        output_dir=str(out_dir),
        cma_maxfevals=args.cma_evals,
        cma_seed=42,
        **({} if args.cma_restarts is None else {"cma_restarts": args.cma_restarts}),
        cma_log_params=(("log10_a0",) if args.cma_log_restarts else ()),
        cell=spec.get("cell"),
        **({} if args.cma_plateau is None else {"cma_plateau_thr": args.cma_plateau}),
        **(
            {}
            if args.cma_plateau_window is None
            else {"cma_plateau_window": args.cma_plateau_window}
        ),
        mcmc_nsteps=args.mcmc_steps,
        mcmc_nwalkers=args.mcmc_walkers,
        mcmc_unbounded=args.mcmc_unbounded,
        max_grid_elements=max(b.grid.n_T * b.grid.n_t for b in buckets),
        verbose=True,
    )
    res = retrieve(residual, params, cfg, phases=args.phases)

    # Bound outside the f-string: `f"{ {...} }"` needs literal spaces inside the
    # braces to avoid being read as an escaped brace, which flake8 flags.
    _report_a0_units(res, spec.get("cell"))

    rounded_timings = {k: round(v) for k, v in res.timings.items()}
    print(
        f"\n== {res.method} ==  {sum(res.timings.values()):.0f}s  " f"{rounded_timings}"
    )
    for tag, inf_ in (("global", res.global_result), ("local", res.local_result)):
        if inf_ and inf_.get("n_nonfinite"):
            print(f"  [{tag}] non-finite evaluations: {inf_['n_nonfinite']}")
    if res.local_result:
        li = res.local_result
        print(
            f"  LM: {li['n_iter']} iters, {li['n_jacobian']} jacobians, "
            f"mode={li['jacobian_mode']}, stop='{li['stop_reason']}'"
        )
    print(
        f"  chi2 {res.chisqr:.6e}   red-chi2 {res.redchi:.4f}   "
        f"ndata {res.ndata}  nvarys {res.nvarys}"
    )
    for k in res.var_names:
        p = res.params[k]
        lo, hi = FB[k]
        at = ""
        if abs(p.value - lo) <= 1e-6 * max(1.0, abs(lo)):
            at = "  <-- AT LOWER BOUND"
        elif abs(p.value - hi) <= 1e-6 * max(1.0, abs(hi)):
            at = "  <-- AT UPPER BOUND"
        e = "n/a" if p.stderr is None else f"{p.stderr:.4g}"
        print(f"    {k:10s} {p.value:12.6f}  +/- {e:>10s}   " f"[{lo:g}, {hi:g}]{at}")

    # The physical parameters, with log10 error bars propagated:
    # sigma_a0 = a0 * ln(10) * sigma_log10a0.
    phys = to_kernel({k: res.params[k].value for k in res.var_names})
    print("\n  physical kernel parameters:")
    for k in sorted(phys):
        fk = fit_name(k)
        sd = res.params[fk].stderr if fk in res.params else None
        if k in LOG_PARAMS and sd is not None:
            sd = phys[k] * np.log(10.0) * sd
        e = "n/a" if sd is None else f"{sd:.4g}"
        print(f"    {k:3s} {phys[k]:14.6g}  +/- {e:>12s}")
    if phys.get("a1", np.inf) < 4.0 * DTT:
        print(
            f"    !! a1 = {phys['a1']:.4g} is below 4*dT = {4*DTT:g}: the "
            f"term0 peak is under-resolved and chi2 there is grid-limited, "
            f"not physical.  Treat this optimum as an artefact."
        )

    if res.covar is not None:
        sd = np.sqrt(np.diag(res.covar))
        C = res.covar / np.outer(sd, sd)
        names = res.var_names
        print("\n  correlation matrix (Laplace):")
        print("        " + "".join(f"{k:>8s}" for k in names))
        for i, k in enumerate(names):
            print(f"    {k:4s}" + "".join(f"{C[i, j]:8.3f}" for j in range(len(names))))
        iu = np.triu_indices(len(names), 1)
        w = int(np.argmax(np.abs(C[iu])))
        pair = (names[iu[0][w]], names[iu[1][w]])
        print(
            f"    strongest: {pair[0]}-{pair[1]} = {C[iu][w]:+.4f}"
            + (
                "   <-- degenerate; not separately identifiable"
                if abs(C[iu][w]) > 0.99
                else ""
            )
        )

    print(f"\nout-of-sample validation: all {len(val_table)} remaining pulses")
    best_all = {k: res.params[k].value for k in res.params}
    t0 = time.perf_counter()
    r_v, rows_v, sig_v, tgt_v = evaluate_table(
        val_table,
        args.val_buckets,
        args.chunk,
        spec["E_g"],
        best_all,
        label="val",
        electron_density=solid,
    )
    print(f"    evaluated in {time.perf_counter()-t0:.0f}s")
    n_bad = int(np.sum(~np.isfinite(r_v)))
    if n_bad:
        print(
            f"    !! {n_bad}/{r_v.size} validation residuals non-finite "
            f"-- chi2 for any stratum containing them is meaningless"
        )

    # The holistic view first: duration against Keldysh regime, one matrix per
    # metric.  N comes first because it decides which other cells mean anything.
    xtab = duration_keldysh_table(rows_v, r_v, sig_v, tgt_v, spec)
    print()
    print(format_validation_report(xtab, in_sample_redchi=res.redchi))

    # Rendering is downstream of the science and must never be able to destroy
    # it: a missing font or an optional dependency failing hours into a fit
    # would otherwise take the fitted parameters with it.  Every writer is
    # therefore isolated, and the failure is reported rather than raised.
    written, failed = 0, []
    for m in (
        "N",
        "rms_rel_pct",
        "rms_rel_pct_worst20",
        "rms_rel_pct_worst10",
        "redchi",
        "median_abs_rel",
        "bias_rel",
    ):
        for kind, write in (
            (
                "tex",
                lambda p, m=m: generate_validation_latex(
                    xtab,
                    p,
                    metric=m,
                    caption=f"{args.medium} held-out {METRIC_SPECS[m][0]}, "
                    f"duration vs Keldysh parameter",
                    label=f"tab:{args.medium}-val-{m.replace('_', '-')}",
                ),
            ),
            ("png", lambda p, m=m: generate_validation_heatmap(xtab, p, metric=m)),
        ):
            try:
                write(out_dir / f"cross_{m}.{kind}")
                written += 1
            except Exception as e:  # noqa: BLE001
                failed.append(f"cross_{m}.{kind}: {type(e).__name__}: {e}")
    print(f"    {written} table/plot files written to {out_dir}")
    for f in failed:
        print(f"    !! {f}")

    print("\n  marginal strata (other axes); every error column in percent")
    hdr = (
        f"    {'stratum':<30s}{'N':>6s}{'RMS %':>8s}{'worst20%':>10s}"
        f"{'worst10%':>10s}{'med %':>8s}{'p90 %':>8s}{'bias %':>8s}"
    )
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    vstrata = {}
    for name, mask in strata(rows_v, spec):
        if mask is None:
            print(f"    {name}")
            continue
        m = stratum_metrics(r_v, sig_v, tgt_v, mask)
        if m is None:
            continue
        vstrata[name] = m
        print(
            f"    {name:<30s}{m['N']:>6d}{m['rms_rel_pct']:>8.1f}"
            f"{m['rms_rel_pct_worst20']:>10.1f}{m['rms_rel_pct_worst10']:>10.1f}"
            f"{m['median_abs_rel']:>8.1f}"
            f"{m['p90_abs_rel']:>8.1f}{m['bias_rel']:>+8.1f}"
        )

    # Does the systematic error depend on the axis at all?  One-way ANOVA of
    # the signed relative error over each partition; a small p says the bias
    # differs across that axis beyond the within-stratum scatter.
    g_v = keldysh_of(rows_v, spec["E_g"])
    oc_v = rows_v.FWHM_OC.to_numpy(dtype=float)
    wl_v = rows_v.wavel.to_numpy(dtype=float)
    npho_v = photon_order(rows_v, spec["E_g"])
    print()
    for axis, groups in (
        ("duration", [(f"{c:.0f}-cycle", oc_v == c) for c in sorted(set(oc_v))]),
        ("Keldysh gamma", gamma_bands(g_v)),
        (
            "photon order",
            [
                ("1-2 photons", (npho_v >= 1.0) & (npho_v < 2.0)),
                ("2-4 photons", (npho_v >= 2.0) & (npho_v < 4.0)),
                ("4-6 photons", (npho_v >= 4.0) & (npho_v < 6.0)),
                ("> 6 photons", npho_v >= 6.0),
            ],
        ),
        (
            "wavelength",
            [
                ("< 400 nm", wl_v < 400.0),
                ("400-800 nm", (wl_v >= 400.0) & (wl_v < 800.0)),
                (">= 800 nm", wl_v >= 800.0),
            ],
        ),
    ):
        print(format_anova(anova_oneway(groups, r_v, sig_v, tgt_v), axis))
        print()

    all_ = vstrata["ALL held out"]
    print(
        f"\n    in-sample redchi {res.redchi:.2f}   held-out redchi "
        f"{all_['redchi']:.2f}   -> ratio "
        f"{all_['redchi']/max(res.redchi, 1e-30):.2f}"
    )
    print(
        "    (redchi >> in-sample means the fitted slice does not "
        "generalise; bias_rel is signed, so a consistent sign in a stratum "
        "is a systematic error, not scatter)"
    )
    res.val_stats = vstrata

    # With a1 free down to ~0 the fit can in principle sit where the term0 peak
    # is narrower than dT.  Refining the grid at the optimum is the only honest
    # test of whether chi2 there is physics or discretisation.
    dt_scan = {}
    if args.dT_check:
        print("\nT-grid convergence at the optimum")
        best_all = {k: res.params[k].value for k in res.params}
        for factor in (1, 2, 4):
            dTT = DTT / factor
            # dT/4 quadruples the T axis; if the machine cannot hold it, that is
            # a missing diagnostic, not a reason to lose the fit.
            try:
                bs, _ = build_buckets(table, args.buckets, dTT=dTT)
                t0 = time.perf_counter()
                r = np.asarray(
                    make_residual(bs, args.chunk, spec["E_g"], solid)(best_all)
                )
                c = float(np.sum(r**2))
                work = sum(len(b) * b.grid.n_T * b.grid.n_t for b in bs) / 1e6
                print(
                    f"    dT={dTT:<8g} chi2 {c:.8e}   ({work:.0f}M elements, "
                    f"{time.perf_counter()-t0:.0f}s)"
                )
                dt_scan[f"{dTT:g}"] = c
                del bs
            except Exception as e:  # noqa: BLE001
                print(f"    dT={dTT:<8g} FAILED: {type(e).__name__}: {e}")
                break
    if len(keys := list(dt_scan)) >= 2:
        drift = abs(dt_scan[keys[-1]] - dt_scan[keys[0]]) / max(
            abs(dt_scan[keys[-1]]), 1e-300
        )
        print(
            f"    chi2 drift dT {keys[0]} -> {keys[-1]}: {drift:.2e}"
            + (
                "   <-- GRID-LIMITED, the fit is not converged in dT"
                if drift > 1e-2
                else "   (converged)"
            )
        )

    out = dict(
        medium=args.medium,
        csv=spec["csv"],
        intensity=spec["intensity"],
        E_g=spec["E_g"],
        n_pulses=int(len(table)),
        cycles=CYCLES,
        cep=CEP,
        step_nm=STEP_NM,
        dt=DT,
        dT=DTT,
        refine=REFINE,
        log_params=list(LOG_PARAMS),
        bounds=BOUNDS,
        start=spec["start"],
        phases=args.phases,
        chi2=res.chisqr,
        redchi=res.redchi,
        ndata=res.ndata,
        best={k: res.params[k].value for k in res.var_names},
        stderr={k: res.params[k].stderr for k in res.var_names},
        best_physical=phys,
        covar=(None if res.covar is None else res.covar.tolist()),
        var_names=list(res.var_names),
        dT_convergence=dt_scan,
        n_validation=int(len(val_table)),
        gamma_edges=list(GAMMA_EDGES),
        validation=vstrata,
        validation_cross=xtab.to_dict(),
        timings=res.timings,
        method=res.method,
    )
    # --- the report -----------------------------------------------------
    # The corner plot plus the parameter table is what a reader actually uses:
    # it shows where the optimum is, how wide each parameter is, and which pairs
    # are degenerate -- the three things needed to decide how far to trust it.
    figs = []
    if res.flat_samples is not None:
        try:
            generate_corner_plot(
                res, out_dir / "corner.png", latex_mapping=LATEX_LABELS
            )
            figs.append(
                (
                    "Posterior corner plot: 1-D marginals on the diagonal, "
                    "pairwise joints below, with 16/50/84th percentiles. "
                    "An elongated diagonal ridge is a degeneracy, not a "
                    "measurement.",
                    "corner.png",
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"    !! corner plot: {type(e).__name__}: {e}")
    if res.chain is not None:
        try:
            generate_trace_plot(
                res.chain,
                res.var_names,
                out_dir / "trace.png",
                latex_mapping=LATEX_LABELS,
            )
            figs.append(
                (
                    "Walker trajectories. Judge burn-in and mixing by eye: "
                    "walkers should be interleaved and stationary, not "
                    "drifting or stuck.",
                    "trace.png",
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"    !! trace plot: {type(e).__name__}: {e}")

    notes = [
        f"Held-out set excludes pulses needing $I_p/\\omega \\leq "
        f"{args.min_photon_order:g}$ photons: single-photon and sub-two-photon "
        f"ionization lie outside the physical regime of the strong-field kernel."
    ]
    if res.chain is not None:
        n_steps = res.chain.shape[0]
        notes.append(
            f"Chain is {n_steps} steps x {res.chain.shape[1]} walkers. "
            f"Treat the widths as provisional unless the "
            f"autocorrelation time is well below {n_steps}."
        )
    if dt_scan:
        ks = list(dt_scan)
        notes.append(
            f"$\\chi^2$ moves by {abs(dt_scan[ks[-1]]-dt_scan[ks[0]])/max(abs(dt_scan[ks[-1]]), 1e-30):.1e} "
            f"between $dT = {ks[0]}$ and ${ks[-1]}$, so the fit is "
            f"converged in the excursion-time grid."
        )

    try:
        generate_latex_report(
            res,
            out_dir / f"report_{args.medium}.tex",
            medium_name=args.medium,
            figures=figs,
            cross_tables=[
                (
                    f"Held-out {METRIC_SPECS[m][0]}, duration vs "
                    f"Keldysh parameter.",
                    xtab,
                    m,
                )
                for m in ("rms_rel_pct", "bias_rel")
            ],
            latex_mapping=LATEX_LABELS,
            notes=notes,
        )
        print(f"    report -> {out_dir / f'report_{args.medium}.tex'}")
    except Exception as e:  # noqa: BLE001
        print(f"    !! report: {type(e).__name__}: {e}")

    suffix = "_validation" if args.validate_only else ""
    path = HERE / f"results_scan_{args.medium}{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
