"""Parameter retrieval for Si (TBmBJ functional).

Run with the gasfir environment:

    python scratch/scripts/run_si_retrieval.py

Starts from CMA-ES, then least-squares polish, then emcee MCMC.
Results are saved to  ./Si_TBmBJ/  (JSON, HDF5 chain, corner plot,
trace plot, LaTeX summary).  Re-run with run_phases=(False, False, True)
to extend the MCMC chain without repeating CMA-ES + LS.

Crystal parameterisation: E_g and m_eff are genuine fit parameters
(ultrafast dynamics are Gamma-point limited; the band gap / effective mass
cannot be read reliably from the TBmBJ band structure).  Only a4 is fixed.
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
    import lmfit  # noqa: F401
except ImportError:
    sys.exit("Missing lmfit — run: pip install gasfir[retrieval]")

from gasfir import get_parameters
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir.retrieval import RetrievalConfig, retrieve

# ── data ─────────────────────────────────────────────────────────────────────
_CSV = _REPO / "Data" / "withFit" / "Si_TBmBJ_P_fit.csv"

if not _CSV.exists():
    sys.exit(f"Data file not found: {_CSV}")

df = pd.read_csv(_CSV)
fit_col = next(c for c in df.columns if "used" in c.lower() and "fit" in c.lower())
train = df[df[fit_col] == True].copy().reset_index(drop=True)
val = df[df[fit_col] == False].copy().reset_index(drop=True)

for split in (train, val):
    if "pulses" in split.columns:
        split.drop(columns=["pulses"], inplace=True)

train["pulses"] = ret_pulse_from_pandas_table(train)
val["pulses"] = ret_pulse_from_pandas_table(val)

print(f"  Train: {len(train)} points   Val: {len(val)} points", flush=True)

# ── resume mode ───────────────────────────────────────────────────────────────
# Default: full pipeline (CMA -> LS -> emcee), deleting any stale chain first.
# --resume: skip CMA + LS and continue the existing emcee chain to the target.
_RESUME = "--resume" in sys.argv

_chain_file = _REPO / "Si_TBmBJ" / "Si_TBmBJ_emcee_chain.h5"
if _RESUME:
    if not _chain_file.exists():
        sys.exit(f"--resume given but no chain to resume: {_chain_file}")
    print(f"  Resuming emcee from existing chain: {_chain_file}", flush=True)
elif _chain_file.exists():
    _chain_file.unlink()
    print(f"  Removed stale chain: {_chain_file}", flush=True)

# ── initial parameters (from the stored Si_TBmBJ reference) ───────────────────
ref = get_parameters("Si_TBmBJ")
lat = ref["lattice_constant_au"]  # 10.21 a.u.

initial_params = {
    "E_g":   ref["E_g"],                  # 0.105 a.u.
    "m_eff": ref["m_eff"],                # 0.09
    "a0":    ref["a0_per_au3"] * lat**3,  # 16.0 × 10.21³
    "a1":    ref["a1"],                   # 21
    "a2":    ref["a2"],                   # 0.4
    "a3":    ref["a3"],                   # 10.0
}
print("  Initial params:", {k: round(v, 4) for k, v in initial_params.items()}, flush=True)

latex_mapping = {
    "E_g":   r"$E_g$ [a.u.]",
    "m_eff": r"$m_{\mathrm{eff}}$",
    "a0":    r"$a_0$",
    "a1":    r"$a_1$",
    "a2":    r"$a_2$",
    "a3":    r"$a_3$",
}

# ── uncertainty (5% relative, floored) ────────────────────────────────────────
uncertainty = 0.05 * np.maximum(train["Y"].to_numpy(), 1e-15)

# ── config ────────────────────────────────────────────────────────────────────
cfg = RetrievalConfig(
    medium_name="Si_TBmBJ",
    # output_dir defaults to ./Si_TBmBJ/
    initial_params=initial_params,
    fixed_params=["a4"],          # only a4 held fixed at 0
    is_crystal=True,
    ret_electron_density=True,    # Y is electron density, not probability
    relative_bound=3.0,
    # --- global search ---
    global_method="cma",
    cma_sigma0=0.15,
    cma_maxiter=5000,
    # --- local polish ---
    ls_method="least_squares",
    # --- emcee ---
    emcee_nsteps=3000,
    emcee_nwalkers=None,          # auto: max(32, 4×ndim)
    emcee_max_autocorr_loops=5,
    latex_mapping=latex_mapping,
    trial_run="--trial" in sys.argv,
)

# ── run: CMA-ES -> least squares -> emcee ─────────────────────────────────────
result = retrieve(
    data_NA=train,
    uncertainty_NA=uncertainty,
    data_validation=val,
    config=cfg,
    # --resume: emcee only (continue chain); otherwise full CMA -> LS -> emcee
    run_phases=(False, False, True) if _RESUME else (True, True, True),
)
