#!/usr/bin/env python3
"""GASFIR retrieval for SiO2 from the SALMON TBmBJ TDDFT excitation data, with the package pipeline
gasfir.retrieval.retrieve (CMA-ES -> least squares -> emcee), as in the README "Cold start - crystal" example.

Data: Data/withFit/SiO2_TBmBJ_P_fit.csv (built by SiO2_TBmBJ/make_sio2_set.py), Y = n_e per 18-atom cell;
      rows with Used_for_fit = training set (0.7 - 1.7 V/A, every other wavelength), the others = validation.
Cold start: package crystal defaults and bounds, with THREE changes made here (2026-10-09, Manoram):
      E_g is bounded to SiO2_Ulmic E_g +/- 4 eV (default; --E-g-window), instead of [E_g/5, 5 E_g].
      a1 upper bound 30 (default; --a1-max) instead of 200, lower bound unchanged (Manoram 2026-10-09).
      a3 lower bound -100 (default; --a3-min) instead of -30, upper bound unchanged (a3 sat at -30; it is nearly
      degenerate with a1, the data constrain a1*a3).
      All three are done by wrapping gasfir.retrieval._cold_start_params; nothing else is touched.
Optional (off by default): --start-from-ulmic starts from all SiO2_Ulmic values (a0 converted to per cell)
      instead of the package's cold-start defaults; the bounds stay the cold-start ones.
      --cma-sigma0 sets the package option RetrievalConfig.cma_sigma0 (default 0.3, the package default).
CMA-ES budget: cma_maxiter = 20000 (default; --cma-maxiter; was 5000), so the package's plateau stop needs
      200 flat generations instead of 50 (Manoram 2026-10-09).
Y is per cell, so the fitted a0 is per cell; a0_per_au3 = a0 / V with V = 1525.2 bohr^3.
--mcmc-only (added 2026-10-13): skip CMA-ES and least squares, start emcee from the least-squares optimum stored
      in SiO2_TBmBJ_retrieval_result.json (its init_value column) with the same bounds; an existing
      SiO2_TBmBJ_emcee_chain.h5 is continued (gasfir with emcee_extend_chain), delete it for a fresh chain.

Usage (from the gasfir repo root):
    python SiO2_TBmBJ/run_retrieval.py [--E-g-window 4] [--start-from-ulmic] [--trial] [--mcmc-only]
    nohup python SiO2_TBmBJ/run_retrieval.py > SiO2_TBmBJ/retrieval.log 2>&1 &
"""
import argparse
import os

import pandas as pd
import gasfir.retrieval as gr
from gasfir import get_parameters, ret_pulse_from_pandas_table
from gasfir.retrieval import RetrievalConfig, retrieve

HERE = os.path.dirname(os.path.abspath(__file__))
HARTREE_EV = 27.211386245988
V = 9.28489985 * 16.08192007 * 10.21426262                  # SALMON SiO2 cell, bohr^3

ap = argparse.ArgumentParser()
ap.add_argument("--E-g-window", type=float, default=4.0, help="E_g bounds: SiO2_Ulmic E_g +/- this (eV)")
ap.add_argument("--a1-max", type=float, default=30.0, help="upper bound of a1 (cold-start default 200)")
ap.add_argument("--a3-min", type=float, default=-100.0, help="lower bound of a3 (cold-start default -30)")
ap.add_argument("--start-from-ulmic", action="store_true", help="start from all SiO2_Ulmic values (a0 per cell)")
ap.add_argument("--cma-sigma0", type=float, default=0.3,
                help="RetrievalConfig.cma_sigma0: CMA-ES initial step as a fraction of each bound width (package "
                     "default 0.3)")
ap.add_argument("--cma-maxiter", type=int, default=20000,
                help="RetrievalConfig.cma_maxiter: CMA-ES evaluation budget (script default 20000, package 10000); the "
                     "package's plateau window is budget/100 generations")
ap.add_argument("--trial", action="store_true", help="minimal iterations, to check the setup")
ap.add_argument("--mcmc-only", action="store_true",
                help="skip CMA-ES and least squares; start emcee from the least-squares optimum in "
                     "SiO2_TBmBJ_retrieval_result.json (continues an existing emcee chain)")
args = ap.parse_args()

ulmic = get_parameters("SiO2_Ulmic")
Eg0 = ulmic["E_g"]
Eg_bounds = (Eg0 - args.E_g_window / HARTREE_EV, Eg0 + args.E_g_window / HARTREE_EV)
_cold = gr._cold_start_params


def _cold_with_Eg_window(E_g, is_crystal):
    initial, bounds = _cold(E_g, is_crystal)
    bounds["E_g"] = Eg_bounds
    bounds["a1"] = (bounds["a1"][0], args.a1_max)       # lower bound unchanged (0.1)
    bounds["a3"] = (args.a3_min, bounds["a3"][1])       # upper bound unchanged (15)
    return initial, bounds


gr._cold_start_params = _cold_with_Eg_window
print(f"a1 bounds: 0.1 - {args.a1_max:g}; a3 lower bound {args.a3_min:g}")
print(f"E_g bounds: {Eg_bounds[0]:.4f} - {Eg_bounds[1]:.4f} a.u. ({Eg_bounds[0]*HARTREE_EV:.2f} - "
      f"{Eg_bounds[1]*HARTREE_EV:.2f} eV), centre SiO2_Ulmic {Eg0} a.u.")

start = {"E_g": Eg0}
if args.start_from_ulmic:
    start.update({k: ulmic[k] for k in ("m_eff", "a1", "a2", "a3")}, a0=ulmic["a0_per_au3"] * V)
phases = (True, True, True)
if args.mcmc_only:
    import json
    rows = json.load(open(os.path.join(HERE, "SiO2_TBmBJ_retrieval_result.json")))["params"]["params"]
    start = {r[0]: float(r[9]) for r in rows}           # lmfit dump: init_value = least-squares optimum
    phases = (False, False, True)

d = pd.read_csv(os.path.join(os.path.dirname(HERE), "Data", "withFit", "SiO2_TBmBJ_P_fit.csv"))
d["pulses"] = ret_pulse_from_pandas_table(d)
train, val = d[d.Used_for_fit].copy(), d[~d.Used_for_fit].copy()
print(f"{len(train)} training points, {len(val)} validation points; start {start}")

cfg = RetrievalConfig(medium_name="SiO2_TBmBJ", output_dir=HERE, initial_params=start,
                      is_crystal=True, ret_electron_density=True, cma_maxiter=args.cma_maxiter, cma_sigma0=args.cma_sigma0,
                      trial_run=args.trial)
result = retrieve(data_NA=train, config=cfg, data_validation=val, run_phases=phases)
