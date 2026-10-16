"""Import single-pulse SALMON TDDFT exports into ``Data/``.

::

    python tools/import_salmon.py /path/to/SALMON_data

For each material this does two things:

1. Copies SALMON's export as it is -- the per-run summary ``<sys>_xc_<xc>.csv``,
   the ``_nex.csv.gz`` / ``_rt.csv.gz`` time series and the material's config
   ``.yaml`` -- into ``Data/input/<material>/``.  Nothing there is edited; the
   summary file's own ``#`` header says how to read it.
2. Writes the fitter's table ``Data/Unprocessed/<sys>_xc_<xc>.csv``: one row
   per run, the SALMON columns plus the ones the retrieval reads (``Y``,
   ``intens``, ``wavel``, ``cep``, ``FWHM_OC``, ...), derived exactly as the
   legacy ``Data/withFit/*_P_fit.csv`` tables did, except that ``Y`` is
   **per atom**: ``n_e_final`` (SALMON's, per simulation cell) divided by the
   cell's ``natom`` from the material's SALMON config.  GASFIR's ``a0`` is per
   atom, so the data it is fitted to must be too.  ``cep`` is in radians.

Rerun it after SALMON re-exports; it overwrites both.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gasfir_jax.units import AtomicUnits  # noqa: E402

#: material folder -> (SALMON system prefix, SALMON config file)
MATERIALS = {
    "Si": ("Si", "silicon.yaml"),
    "diamond": ("diamond", "diamond.yaml"),
    "SiO2": ("SiO2", "sio2.yaml"),
}

#: The single-pulse summary columns, in SALMON's order, then the fitter's.
FIT_COLUMNS = ["Y", "E0", "intens", "wavel", "omega0", "cep", "FWHM_OC", "fwhmau"]


def atoms_per_cell(config: Path) -> int:
    """``natom`` from a SALMON config: the atoms in the simulation cell."""
    m = re.search(r"^\s*natom:\s*(\d+)", config.read_text(), re.M)
    if not m:
        raise ValueError(f"no natom in {config}")
    return int(m.group(1))


def fitter_table(summary: pd.DataFrame, n_atoms: int) -> pd.DataFrame:
    """SALMON's per-run summary plus the columns the retrieval reads.

    ``n_e_final`` stays as SALMON reports it, per cell; ``Y`` is per atom.
    """
    df = summary.copy()
    df["n_atoms"] = n_atoms
    e0_au = AtomicUnits.VA_to_au(df.E0_V_A.to_numpy(float))
    omega = AtomicUnits.wavelength_nm_to_omega_au(df.wavelength_nm.to_numpy(float))
    df["Y"] = df.n_e_final / n_atoms
    df["E0"] = df.E0_V_A
    df["intens"] = AtomicUnits.field_au_to_intensity_Wcm2(e0_au)
    df["wavel"] = df.wavelength_nm
    df["omega0"] = omega
    df["cep"] = 2 * np.pi * df.cep  # SALMON's phi_cep is in units of 2 pi
    df["FWHM_OC"] = df.fwhm_optcyc
    df["fwhmau"] = df.fwhm_optcyc * 2 * np.pi / omega
    if df.duplicated(["wavelength_nm", "E0_V_A"]).any():
        raise ValueError("duplicate (wavelength, E0) runs in the SALMON summary")
    return df.sort_values(["wavelength_nm", "E0_V_A"]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("salmon", type=Path, help="root of the SALMON_data repository")
    args = ap.parse_args(argv)
    src = args.salmon / "csv_outputs"

    for material, (sys_name, yaml) in MATERIALS.items():
        dest = ROOT / "Data" / "input" / material
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.salmon / "config" / yaml, dest / yaml)
        n_atoms = atoms_per_cell(dest / yaml)
        for summary in sorted(src.glob(f"{sys_name}_xc_*.csv")):
            stem = summary.stem  # e.g. Si_xc_TBmBJ
            if stem.endswith(("_merged", "_ptmp")):
                continue  # superseded pre-2026-10 exports
            series = [src / f"{stem}_nex.csv.gz", src / f"{stem}_rt.csv.gz"]
            for f in [summary, *series]:
                if f.exists():
                    shutil.copy2(f, dest / f.name)
            table = fitter_table(pd.read_csv(summary, comment="#"), n_atoms)
            out = ROOT / "Data" / "Unprocessed" / f"{stem}.csv"
            table.to_csv(out, index=False)
            n_inc = int((table.status != "complete").sum())
            print(
                f"{material:8s} {stem:16s} {len(table):4d} runs "
                f"({n_inc} incomplete), Y per atom (/{n_atoms}) "
                f"-> {out.relative_to(ROOT)}"
            )


if __name__ == "__main__":
    main()
