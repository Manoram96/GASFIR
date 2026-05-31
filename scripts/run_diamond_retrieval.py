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

_REPO = Path(__file__).resolve().parent.parent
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

# ── initial parameters ────────────────────────────────────────────────────────
# Use the previously converged best-fit values as the CMA-ES starting point.
# The stored reference params (a1≈14, a0≈107) are rough guesses that live in
# a completely different basin from the true minimum (a1≈70, a0≈1540).
# CMA-ES doesn't need variable transformations, but it does need to start
# near the correct basin.
initial_params = {
    "E_g":   0.256,    # previously converged value
    "m_eff": 0.111,    # previously converged value
    "a0":    1540.7,   # previously converged value
    "a1":    69.67,    # previously converged value
    "a2":    0.248,    # previously converged value
    "a3":   -2.838,    # previously converged value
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
