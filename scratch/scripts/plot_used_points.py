"""Show which data points are training vs (unfiltered) validation, for the
crystal media Diamond_TBmBJ and Si_TBmBJ.

For each material: n_e (per nm^3) vs wavelength, coloured by peak field E0,
with the GASFIR fit drawn as smooth lines.  Training points (Used_for_fit ==
True) are marked in black; ALL validation points are shown (no wavelength /
FWHM / cep filtering) so it is easy to spot validation points that are not
useful (e.g. n_e far below any physically meaningful level).

    python scratch/scripts/plot_used_points.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from gasfir import get_diabatic_ionization_probability_vec, get_parameters
from gasfir.pulse import ret_pulse_from_pandas_table

# optional thesis style; fall back gracefully if scienceplots is absent
try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "ieee"])
except Exception:
    pass
mpl.rcParams.update({"figure.dpi": 150, "font.size": 9})

_NM_PER_AU = 0.0529177210903

MATERIALS = {
    "Diamond_TBmBJ": {"lat_au": 6.74},
    "Si_TBmBJ": {"lat_au": 10.21},
    "SiO2_Ulmic": {"lat_au": 1.0, "csv": "SiO2_ulmic_P_fit.csv"},
}

_AU_VOLTS_PER_ANGSTROM = 51.42206313


def _chain_median_params(chain_dir: str):
    """Posterior-median parameters from a saved emcee run (the true fit)."""
    import json, glob, emcee
    d = Path(chain_dir)
    js = (glob.glob(str(d / "*final_result.json")) +
          glob.glob(str(d / "*retrieval_result.json")))
    var_names = json.load(open(js[0]))["var_names"]
    h5 = glob.glob(str(d / "*emcee_chain.h5"))[0]
    b = emcee.backends.HDFBackend(h5, read_only=True)
    flat = b.get_chain(discard=b.iteration // 3, flat=True)
    return {n: float(np.median(flat[:, i])) for i, n in enumerate(var_names)}


def make_plot(medium: str, lat_au: float, csv_name: str | None = None,
              chain_dir: str | None = None):
    csv = _REPO / "Data" / "withFit" / (csv_name or f"{medium}_P_fit.csv")
    df = pd.read_csv(csv)
    if "pulses" in df.columns:
        df = df.drop(columns=["pulses"])

    lat_nm = lat_au * _NM_PER_AU
    Vcell = lat_nm**3                       # cell volume in nm^3 (lat=1 a.u. -> per a.u.^3)
    df["n_e_nm3"] = df["Y"] / Vcell         # Y is electrons per unit cell (or per a.u.^3)

    # Peak field for the colour axis, in V/Å.  Some CSVs store E0 in atomic
    # units (max << 1); convert those, leave V/Å ones (max ~ O(1)) as-is.
    e0_factor = _AU_VOLTS_PER_ANGSTROM if df["E0"].abs().max() < 0.1 else 1.0
    df["E0_VA"] = df["E0"] * e0_factor

    # GASFIR params: prefer the actual fit (emcee chain medians) over the
    # rounded stored values — aggressive rounding of the stored params can
    # shift the predicted n_e by tens of percent (multiplicative offset).
    if chain_dir:
        params = _chain_median_params(chain_dir)          # a0 already in kernel form
        print(f"   using chain-median params from {chain_dir}")
    else:
        params = dict(get_parameters(medium))
        params["a0"] = params["a0_per_au3"] * lat_au**3

    train = df[df["Used_for_fit"] == True]
    val = df[df["Used_for_fit"] == False]

    norm = Normalize(vmin=df["E0_VA"].min(), vmax=df["E0_VA"].max())
    cmap = cm.tab20b

    fig, ax = plt.subplots(figsize=(5.0, 3.4))

    for E0 in np.sort(df["E0"].unique()):
        color = cmap(norm(E0 * e0_factor))
        grp = df[df["E0"] == E0].sort_values("wavel")

        # smooth GASFIR fit line over the wavelength span of this field
        wl = np.arange(grp["wavel"].min(), max(grp["wavel"].max(), 1200) + 10, 10.0)
        fit = pd.DataFrame({
            "wavel": wl,
            "intens": grp["intens"].iloc[0],
            "FWHM_OC": grp["FWHM_OC"].iloc[0],
            "cep": grp["cep"].iloc[0],
        })
        fit["pulses"] = ret_pulse_from_pandas_table(fit)
        ne_fit = np.asarray(
            get_diabatic_ionization_probability_vec(
                fit["pulses"].tolist(), params, ret_electron_density=True
            )
        ) / Vcell
        wl_s = np.linspace(wl.min(), wl.max(), 600)
        ax.plot(wl_s / 1000, interp1d(wl, ne_fit, kind="cubic",
                                      fill_value="extrapolate")(wl_s),
                color=color, lw=0.8, alpha=0.9)

        # validation points (unfiltered) coloured by field
        v = grp[grp["Used_for_fit"] == False]
        ax.scatter(v["wavel"] / 1000, v["n_e_nm3"], color=color, s=10, alpha=0.8)
        # training points in black
        t = grp[grp["Used_for_fit"] == True]
        ax.scatter(t["wavel"] / 1000, t["n_e_nm3"], facecolors="none",
                   edgecolors="black", s=22, linewidths=0.7, zorder=5)

    ax.set_yscale("log")
    ax.set_xlabel(r"Wavelength (µm)")
    ax.set_ylabel(r"$n_e$ (nm$^{-3}$)")
    ax.set_title(f"{medium}:  training (black) vs validation ({len(val)} pts)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(r"Field $E_0$ (V/Å)")

    legend = [
        Line2D([0], [0], color="gray", lw=1, label="GASFIR fit"),
        Line2D([0], [0], marker="o", color="gray", linestyle="None",
               markersize=4, label="Validation (all)"),
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="black",
               linestyle="None", markersize=5, label="Training (used for fit)"),
    ]
    ax.legend(handles=legend, fontsize=7, frameon=True)

    fig.tight_layout()
    out = _REPO / medium / f"{medium}_used_points.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"{medium}: train={len(train)} val={len(val)}  ->  {out}")
    # report the very low-density validation points (candidates to drop)
    faint = val[val["n_e_nm3"] < 1e-5].sort_values("n_e_nm3")
    print(f"   validation points with n_e < 1e-5 nm^-3 (likely not useful): {len(faint)}")
    return out


for medium, cfg in MATERIALS.items():
    make_plot(medium, cfg["lat_au"], cfg.get("csv"), cfg.get("chain"))
