"""Apply physically-motivated validation cuts for Si and Diamond, plot the
kept vs discarded points, and re-report the out-of-sample validation chi^2
with and without the cuts.

Cuts
----
* Saturation (both):  the perturbative photo-injection picture breaks once a
  large fraction of the available valence electrons is promoted.  Discard
  points whose FINAL electron density exceeds 50 % of the valence-electron
  density, n_e > 0.5 * (N_valence_per_cell / V_cell).
* Low density (Si):   discard n_e < 1e-5 nm^-3 (below any meaningful injection;
  dominated by ab-initio noise, blows up the 5 %-relative chi^2).
* Wavelength (Diamond): the lowest physically relevant wavelength is 400 nm;
  discard shorter wavelengths.

    python scratch/scripts/validate_cuts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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

_NM_PER_AU = 0.0529177210903
VALENCE_E_PER_CELL = 32          # 8 atoms/conventional cubic cell x 4 valence e-

MATERIALS = {
    "Diamond_TBmBJ": {"lat_au": 6.74,  "min_wavel_nm": 400, "min_ne_nm3": None},
    "Si_TBmBJ":      {"lat_au": 10.21, "min_wavel_nm": None, "min_ne_nm3": 1e-5},
}


def fit_ne(df, params, Vcell):
    """GASFIR final electron density (per nm^3) at the rows of df."""
    d = df.copy()
    if "pulses" in d.columns:
        d = d.drop(columns=["pulses"])
    d["pulses"] = ret_pulse_from_pandas_table(d)
    ne = np.asarray(get_diabatic_ionization_probability_vec(
        d["pulses"].tolist(), params, ret_electron_density=True))
    return ne / Vcell


def redchi(ne_fit, ne_dat):
    """Reduced chi^2 with 5 % relative uncertainty on the data."""
    r = (ne_fit - ne_dat) / (0.05 * ne_dat)
    return float(np.sum(r**2) / len(r)) if len(r) else float("nan")


for medium, cfg in MATERIALS.items():
    lat_au = cfg["lat_au"]
    lat_nm = lat_au * _NM_PER_AU
    Vcell = lat_nm**3
    sat_ne = 0.5 * VALENCE_E_PER_CELL / Vcell        # saturation threshold, nm^-3

    df = pd.read_csv(_REPO / "Data" / "withFit" / f"{medium}_P_fit.csv")
    if "pulses" in df.columns:
        df = df.drop(columns=["pulses"])
    df["n_e_nm3"] = df["Y"] / Vcell

    params = dict(get_parameters(medium))
    params["a0"] = params["a0_per_au3"] * lat_au**3

    val = df[df["Used_for_fit"] == False].copy()
    val["n_e_fit"] = fit_ne(val, params, Vcell)

    # build the "useful" mask
    keep = np.ones(len(val), dtype=bool)
    reasons = {}
    sat_mask = val["n_e_nm3"].to_numpy() > sat_ne
    keep &= ~sat_mask
    reasons[f"saturation (n_e > {sat_ne:.3g} nm^-3 = 50% valence)"] = int(sat_mask.sum())
    if cfg["min_ne_nm3"] is not None:
        low = val["n_e_nm3"].to_numpy() < cfg["min_ne_nm3"]
        keep &= ~low
        reasons[f"low density (n_e < {cfg['min_ne_nm3']:.0e} nm^-3)"] = int(low.sum())
    if cfg["min_wavel_nm"] is not None:
        short = val["wavel"].to_numpy() < cfg["min_wavel_nm"]
        keep &= ~short
        reasons[f"wavelength < {cfg['min_wavel_nm']} nm"] = int(short.sum())

    val_keep = val[keep]
    val_cut = val[~keep]

    rc_all = redchi(val["n_e_fit"].to_numpy(), val["n_e_nm3"].to_numpy())
    rc_keep = redchi(val_keep["n_e_fit"].to_numpy(), val_keep["n_e_nm3"].to_numpy())

    print(f"\n{'='*64}\n{medium}  (V_cell={Vcell:.4f} nm^3, valence density="
          f"{VALENCE_E_PER_CELL/Vcell:.0f} nm^-3)\n{'='*64}")
    print(f"  validation points: {len(val)}  ->  kept {len(val_keep)}, cut {len(val_cut)}")
    for r, n in reasons.items():
        print(f"     cut: {r:55s} {n} pts")
    print(f"  reduced chi^2  ALL validation : {rc_all:.3f}")
    print(f"  reduced chi^2  KEPT (useful)  : {rc_keep:.3f}")

    # ---------- plot ----------
    norm = Normalize(vmin=df["E0"].min(), vmax=df["E0"].max())
    cmap = cm.tab20b
    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    for E0 in np.sort(df["E0"].unique()):
        color = cmap(norm(E0))
        grp = df[df["E0"] == E0].sort_values("wavel")
        wl = np.arange(grp["wavel"].min(), max(grp["wavel"].max(), 1200) + 10, 10.0)
        fitdf = pd.DataFrame({"wavel": wl, "intens": grp["intens"].iloc[0],
                              "FWHM_OC": grp["FWHM_OC"].iloc[0], "cep": grp["cep"].iloc[0]})
        ne_line = fit_ne(fitdf, params, Vcell)
        wl_s = np.linspace(wl.min(), wl.max(), 600)
        ax.plot(wl_s/1000, interp1d(wl, ne_line, kind="cubic",
                fill_value="extrapolate")(wl_s), color=color, lw=0.8, alpha=0.9)

    # kept validation (colored), cut validation (grey x), training (open black)
    ax.scatter(val_keep["wavel"]/1000, val_keep["n_e_nm3"],
               c=[cmap(norm(e)) for e in val_keep["E0"]], s=14, alpha=0.9, zorder=4)
    ax.scatter(val_cut["wavel"]/1000, val_cut["n_e_nm3"],
               marker="x", c="0.5", s=30, linewidths=1.2, zorder=4, label="_nolegend_")
    tr = df[df["Used_for_fit"] == True]
    ax.scatter(tr["wavel"]/1000, tr["n_e_nm3"], facecolors="none",
               edgecolors="black", s=22, linewidths=0.7, zorder=5)

    # threshold guides
    ax.axhline(sat_ne, color="red", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[1], sat_ne, "  50% valence", color="red",
            va="bottom", ha="right", fontsize=6)
    if cfg["min_ne_nm3"]:
        ax.axhline(cfg["min_ne_nm3"], color="darkorange", ls="--", lw=0.8)
    if cfg["min_wavel_nm"]:
        ax.axvline(cfg["min_wavel_nm"]/1000, color="purple", ls=":", lw=0.9)

    ax.set_yscale("log")
    ax.set_xlabel(r"Wavelength (µm)")
    ax.set_ylabel(r"$n_e$ (nm$^{-3}$)")
    ax.set_title(f"{medium}: kept {len(val_keep)} / cut {len(val_cut)} "
                 f"(red$\\chi^2$ {rc_all:.2f} → {rc_keep:.2f})")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02).set_label(r"Field $E_0$ (V/Å)")
    ax.legend(handles=[
        Line2D([0], [0], color="gray", lw=1, label="GASFIR fit"),
        Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=4, label="Validation kept"),
        Line2D([0], [0], marker="x", color="0.5", linestyle="None", markersize=5, label="Validation cut"),
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="black",
               linestyle="None", markersize=5, label="Training"),
    ], fontsize=6, frameon=True, loc="lower left")

    fig.tight_layout()
    out = _REPO / medium / f"{medium}_validation_cuts.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")
