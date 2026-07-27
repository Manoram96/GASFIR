"""Parameter retrieval for Diamond (TBmBJ functional).

Run with the gasfir conda environment:

    /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python \\
        scripts/run_diamond_retrieval.py

Results are saved to  ./Diamond_TBmBJ/  (JSON, HDF5 chain, corner plot,
trace plot, LaTeX summary).  Re-run with run_phases=(False, False, True)
to extend the MCMC chain without repeating CMA-ES + LS.

Notes on parameterisation
--------------------------
E_g and m_eff are genuine fit parameters here — ultrafast electron dynamics
are Γ-point limited and neither the band gap nor the effective mass can be
read reliably from TBmBJ band structure.

The initial guess uses a previously converged result (redchi≈3.73) as the
starting point for CMA-ES rather than the rough stored reference values,
which live in a very different basin (a1≈14 vs a1≈70, a0≈107 vs a0≈1540).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]  # scratch/scripts/<file> -> repo root
sys.path.insert(0, str(_REPO / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

import numpy as np
import pandas as pd

try:
    import lmfit
except ImportError:
    sys.exit("Missing lmfit — run: pip install gasfir[retrieval]")

from gasfir import get_parameters
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir.retrieval import RetrievalConfig, retrieve

# ── data ─────────────────────────────────────────────────────────────────────
_CSV = _REPO / "Data" / "withFit" / "Diamond_TBmBJ_P_fit.csv"

if not _CSV.exists():
    sys.exit(f"Data file not found: {_CSV}")

df = pd.read_csv(_CSV)
fit_col = next(c for c in df.columns if "used" in c.lower() and "fit" in c.lower())
train = df[df[fit_col] == True].copy().reset_index(drop=True)
val   = df[df[fit_col] == False].copy().reset_index(drop=True)

for split in (train, val):
    if "pulses" in split.columns:
        split.drop(columns=["pulses"], inplace=True)

train["pulses"] = ret_pulse_from_pandas_table(train)
val["pulses"]   = ret_pulse_from_pandas_table(val)

print(f"  Train: {len(train)} points   Val: {len(val)} points", flush=True)

# ── clean stale chain ─────────────────────────────────────────────────────────
# Delete any existing HDF5 chain so emcee starts from the CMA-ES/LS result
# rather than resuming from a chain produced with different parameters.
_chain_file = _REPO / "Diamond_TBmBJ" / "Diamond_TBmBJ_emcee_chain.h5"
if _chain_file.exists():
    _chain_file.unlink()
    print(f"  Removed stale chain: {_chain_file}", flush=True)

# ── initial parameters ────────────────────────────────────────────────────────
# The stored parameters are the MCMC medians from a previous run (confirmed by
# the corner plot); they are the correct starting point for CMA-ES.
ref = get_parameters("Diamond_TBmBJ")
lat = ref["lattice_constant_au"]   # 6.74 a.u.

initial_params = {
    "E_g":   ref["E_g"],              # 0.235 a.u.  (6.4 eV)
    "m_eff": ref["m_eff"],            # 0.115
    "a0":    ref["a0_per_au3"] * lat**3,  # 0.35 × 6.74³ ≈ 107
    "a1":    ref["a1"],               # 14
    "a2":    ref["a2"],               # 1.7
    "a3":    ref["a3"],               # -3.0
}

# ── LaTeX labels ──────────────────────────────────────────────────────────────
latex_mapping = {
    "E_g":   r"$E_g$ [a.u.]",
    "m_eff": r"$m_{\mathrm{eff}}$",
    "a0":    r"$a_0$",
    "a1":    r"$a_1$",
    "a2":    r"$a_2$",
    "a3":    r"$a_3$",
}

# ── uncertainty ───────────────────────────────────────────────────────────────
uncertainty = 0.05 * np.maximum(train["Y"].to_numpy(), 1e-15)

# ── config ────────────────────────────────────────────────────────────────────
cfg = RetrievalConfig(
    medium_name="Diamond_TBmBJ",
    # output_dir defaults to ./Diamond_TBmBJ/
    initial_params=initial_params,
    fixed_params=["a4"],          # only a4 held fixed at 0
    is_crystal=True,
    ret_electron_density=True,    # Y is electron density
    relative_bound=3.0,           # ±3× initial value; keeps bounds reasonable
                                  # around the known good region
    # --- global search ---
    global_method="cma",
    cma_sigma0=0.15,              # tighter than default — good starting point
    cma_maxiter=5000,             # run to budget; early-stop criteria disabled
    # --- local polish ---
    ls_method="least_squares",
    # --- emcee ---
    emcee_nsteps=3000,
    emcee_nwalkers=None,          # auto: max(32, 4×ndim)
    emcee_max_autocorr_loops=5,
    latex_mapping=latex_mapping,
    trial_run="--trial" in sys.argv,
)

# ── run ───────────────────────────────────────────────────────────────────────
result = retrieve(
    data_NA=train,
    uncertainty_NA=uncertainty,
    data_validation=val,
    config=cfg,
    run_phases=(True, True, True),
)
