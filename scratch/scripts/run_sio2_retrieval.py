"""Standalone retrieval pipeline demo for SiO2 (Ulmic model).

Run this script directly — it is NOT part of the pytest suite:

    python scripts/run_sio2_retrieval.py

What it tests
-------------
1.  **First run** — CMA-ES global search → least-squares polish → emcee
    (5 steps, just enough to create and populate the HDF5 chain backend).
    Results are saved to ``results/SiO2_Ulmic/``.

2.  **Parameter check after LS** — compares the least-squares result to the
    stored reference values.

3.  **Persistence check** — verifies that the output directory, JSON result
    file, and HDF5 chain file were all created.

4.  **Resumption run** — re-runs ``retrieve()`` with the *same* output
    directory and 5 more emcee steps. The HDF5 backend is picked up
    automatically; the chain grows from 5 → 10 stored iterations.

5.  **Chain growth check** — opens the HDF5 file directly with emcee and
    verifies the stored iteration count grew between runs.

Requires: ``pip install gasfir[retrieval]``
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── make the package importable when running from the repo root ──────────────
_REPO = Path(__file__).resolve().parents[2]  # scratch/scripts/<file> -> repo root
sys.path.insert(0, str(_REPO / "src"))

import logging
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

try:
    import emcee
    import lmfit
except ImportError as exc:
    sys.exit(
        f"\nMissing dependency: {exc}\n"
        "Install the retrieval extras with:  pip install gasfir[retrieval]\n"
    )

from gasfir import get_parameters
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir.retrieval import RetrievalConfig, load_result, retrieve, save_result

# ── paths ────────────────────────────────────────────────────────────────────
_WITHFIT_CSV = _REPO / "Data" / "withFit" / "SiO2_ulmic_P_fit.csv"
_OUTPUT_DIR  = _REPO / "results" / "SiO2_Ulmic"   # explicit; could also omit → ./SiO2_Ulmic/

PASS = "✅"
FAIL = "❌"


def check(condition: bool, message: str) -> None:
    status = PASS if condition else FAIL
    print(f"  {status}  {message}")
    if not condition:
        sys.exit(1)


# ── helpers ──────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and split the SiO2 withFit CSV into train / val DataFrames."""
    if not _WITHFIT_CSV.exists():
        sys.exit(f"\nData file not found: {_WITHFIT_CSV}\n")

    df = pd.read_csv(_WITHFIT_CSV)
    fit_col = next(
        c for c in df.columns if "used" in c.lower() and "fit" in c.lower()
    )
    train = df[df[fit_col] == True].copy().reset_index(drop=True)
    val   = df[df[fit_col] == False].copy().reset_index(drop=True)

    for split in (train, val):
        if "pulses" in split.columns:
            split.drop(columns=["pulses"], inplace=True)

    train["pulses"] = ret_pulse_from_pandas_table(train)
    val["pulses"]   = ret_pulse_from_pandas_table(val)

    print(f"  Data loaded: {len(train)} training / {len(val)} validation points")
    return train, val


def make_config(emcee_nsteps: int = 5) -> RetrievalConfig:
    """Build the RetrievalConfig for SiO2 (crystal, electron density)."""
    ref = get_parameters("SiO2_Ulmic")
    lat = ref["lattice_constant_au"]
    a0  = ref["a0_per_au3"] * lat**3

    return RetrievalConfig(
        medium_name="SiO2_Ulmic",
        output_dir=_OUTPUT_DIR,
        # Override initial params: convert a0_per_au3 → a0 for the kernel
        initial_params={
            "E_g":   ref["E_g"],
            "m_eff": ref["m_eff"],
            "a0":    a0,
            "a1":    ref["a1"],
            "a2":    ref["a2"],
            "a3":    ref["a3"],
        },
        # Crystal: E_g and m_eff are free parameters
        fixed_params=["a4"],           # only a4 is held fixed at 0
        is_crystal=True,
        ret_electron_density=True,     # Y is n_e, not P
        relative_bound=2.0,
        # --- global search ---
        global_method="cma",
        cma_maxiter=500,               # reduced for demo speed
        # --- local polish ---
        ls_method="least_squares",
        # --- emcee ---
        emcee_nsteps=emcee_nsteps,
        emcee_nwalkers=None,           # auto: max(32, 4×ndim)
    )


# ── reference values for comparison ─────────────────────────────────────────

def ref_values() -> dict:
    ref = get_parameters("SiO2_Ulmic")
    lat = ref["lattice_constant_au"]
    return {
        "E_g":   ref["E_g"],
        "m_eff": ref["m_eff"],
        "a0":    ref["a0_per_au3"] * lat**3,
        "a1":    ref["a1"],
        "a2":    ref["a2"],
        "a3":    ref["a3"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — First run (CMA-ES + LS + emcee, 5 steps)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print(" STEP 1 — First run  (CMA-ES → LS → emcee, 5 steps)")
print("═" * 60)

train, val = load_data()
uncertainty_train = 0.05 * np.maximum(train["Y"].to_numpy(), 1e-15)

cfg = make_config(emcee_nsteps=5)
result1 = retrieve(
    data_NA=train,
    uncertainty_NA=uncertainty_train,
    config=cfg,
    run_phases=(True, True, True),
)

print("\n  Least-squares result vs stored reference:")
ref = ref_values()
tols = {"E_g": 0.05, "m_eff": 0.10, "a0": 0.25, "a1": 0.50, "a2": 0.25, "a3": 0.30}

for name, stored in ref.items():
    fitted  = result1.params[name].value
    rel_err = abs(fitted - stored) / max(abs(stored), 1e-10)
    tol     = tols[name]
    ok      = rel_err < tol
    print(
        f"    {name:6s}: fitted={fitted:.4g}  stored={stored:.4g}  "
        f"rel_err={rel_err:.1%}  tol={tol:.0%}  {'OK' if ok else 'EXCEEDS TOL'}"
    )

print(f"\n  redchi (LS) = {result1.redchi:.4f}")

# ── persistence checks ───────────────────────────────────────────────────────
print("\n  Checking output files …")
json_path = _OUTPUT_DIR / "SiO2_Ulmic_retrieval_result.json"
h5_path   = _OUTPUT_DIR / "SiO2_Ulmic_emcee_chain.h5"

check(_OUTPUT_DIR.is_dir(),  f"Output directory created:  {_OUTPUT_DIR}")
check(json_path.exists(),    f"JSON result saved:         {json_path.name}")
check(h5_path.exists(),      f"HDF5 chain saved:          {h5_path.name}")

# Read chain length before resumption
backend1 = emcee.backends.HDFBackend(str(h5_path))
iter1 = backend1.iteration
print(f"\n  Chain stored iterations after run 1: {iter1}")
check(iter1 == 5, f"Chain has exactly 5 stored iterations")

# Reload JSON and verify round-trip
loaded = load_result(json_path)
check(
    all(loaded.params[n].value == result1.params[n].value for n in ref),
    "JSON round-trip: reloaded params match saved params",
)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Resumption run (5 more emcee steps; skip CMA-ES + LS)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print(" STEP 2 — Resumption run  (emcee only, 5 more steps)")
print("═" * 60)

cfg2 = make_config(emcee_nsteps=10)   # total target steps; will resume from 5
result2 = retrieve(
    data_NA=train,
    uncertainty_NA=uncertainty_train,
    config=cfg2,
    run_phases=(False, False, True),   # skip CMA-ES and LS; emcee only
)

backend2 = emcee.backends.HDFBackend(str(h5_path))
iter2 = backend2.iteration
print(f"\n  Chain stored iterations after run 2: {iter2}")
check(iter2 == 10, f"Chain grew from {iter1} → {iter2} (5 more steps added)")

print("\n  Posterior medians vs stored reference (after 10 total MCMC steps):")
if result2.flat_samples is not None and len(result2.flat_samples) > 0:
    var_names = result2.var_names
    for i, name in enumerate(var_names):
        median = float(np.median(result2.flat_samples[:, i]))
        sigma  = float(np.std(result2.flat_samples[:, i]))
        stored = ref.get(name, float("nan"))
        print(f"    {name:6s}: median={median:.4g}  σ={sigma:.3g}  stored={stored:.4g}")
else:
    print("  (flat_samples empty — chain too short to thin)")


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print(" SUMMARY")
print("═" * 60)
print(f"  Output directory : {_OUTPUT_DIR}")
print(f"  JSON result      : {json_path.name}")
print(f"  HDF5 chain       : {h5_path.name}  ({iter2} iterations)")
print(f"  redchi (LS)      : {result1.redchi:.4f}")
print()
print("  To extend the MCMC chain further:")
print("    cfg = make_config(emcee_nsteps=3000)")
print("    result = retrieve(data_NA=train, config=cfg, run_phases=(False, False, True))")
print()
print(f"  All checks passed {PASS}")
