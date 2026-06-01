import os
import json
import numpy as np
import pandas as pd
import emcee
from pathlib import Path
import lmfit
from lmfit.minimizer import MinimizerResult

# Import your existing reporting functions!
from uncertainty_emcee import (
    generate_latex_summary, 
    generate_publication_corner,
    load_result_from_json
)
from gasfir import get_parameters

def get_cleanest_value(mcmc_median, mcmc_err, initial_val=None):
    """
    1. Returns the initial value if it falls within the 1-sigma error bars.
    2. Else (or if derived/no initial value), finds the number with the least 
       significant figures inside the error bars.
    """
    low = mcmc_median - mcmc_err
    high = mcmc_median + mcmc_err
    
    # Rule 1: Prioritize the initial guess if it's statistically valid
    if initial_val is not None and low <= initial_val <= high:
        return initial_val
        
    # Rule 2: If 0 is mathematically viable, use 0
    if low <= 0 <= high:
        return 0.0
        
    # Rule 3: Find the number with the fewest significant figures in the interval
    for sig in range(1, 15):
        fmt = "{:." + str(sig) + "g}"
        
        cand = float(fmt.format(mcmc_median))
        if low <= cand <= high: return cand
            
        cand_low = float(fmt.format(low))
        if low <= cand_low <= high: return cand_low
            
        cand_high = float(fmt.format(high))
        if low <= cand_high <= high: return cand_high
            
    return mcmc_median

def post_process_mcmc(medium_name, output_dir, original_stored_params, drop_vars=None, derived_exprs=None, latex_mapping=None, is_crystal=True):
    """
    Loads an existing MCMC chain, removes specific variables, calculates new derived 
    variables, applies statistical snapping, and generates updated LaTeX tables/plots.
    """
    print(f"\n{'='*60}\nPost-Processing MCMC Chains for {medium_name}\n{'='*60}")
    
    # 1. File Paths
    json_path = Path(output_dir) / f"{medium_name}_emcee_final_result.json"
    h5_path = Path(output_dir) / f"{medium_name}_emcee_chain.h5"
    
    if not json_path.exists() or not h5_path.exists():
        raise FileNotFoundError("Could not find the required .json or .h5 files.")

    # 2. Load the original metadata
    old_res = load_result_from_json(json_path)
    original_var_names = old_res.var_names
    
    # 3. Load the HDF5 Backend & Chains
    backend = emcee.backends.HDFBackend(str(h5_path))
    try:
        tau = backend.get_autocorr_time()
        burnin = int(2 * np.max(tau))
        thin = int(0.5 * np.min(tau))
    except emcee.autocorr.AutocorrError:
        print("Warning: Using conservative burn-in due to chain length.")
        burnin = 500
        thin = 10
        
    total_steps = backend.get_chain().shape[0]
    if burnin >= total_steps: burnin = total_steps // 2
    if thin > (total_steps - burnin): thin = 1

    flat_samples = backend.get_chain(discard=burnin, thin=thin, flat=True)
    df_chain = pd.DataFrame(flat_samples, columns=original_var_names)
    
    # --- APPLY MODIFICATIONS ---
    
    # A. Add Derived Variables
    if derived_exprs:
        for new_var, expr in derived_exprs.items():
            print(f"➕ Computing derived variable: {new_var} = {expr}")
            df_chain[new_var] = df_chain.eval(expr)
            
    # B. Drop Variables
    if drop_vars:
        for drop_var in drop_vars:
            if drop_var in df_chain.columns:
                print(f"➖ Removing variable: {drop_var}")
                df_chain = df_chain.drop(columns=[drop_var])
            else:
                print(f"⚠️ Warning: {drop_var} not found in chains.")

    # --- REBUILD & SNAP PARAMETERS ---
    print("\n📦 Snapping Parameters to Cleanest Viable Values...")
    new_var_names = list(df_chain.columns)
    rebuilt_params = lmfit.Parameters()
    
    for name in new_var_names:
        mcmc_val = np.median(df_chain[name])
        mcmc_err = np.std(df_chain[name])
        
        # Check if this variable existed in the original guess dictionary
        init_val = original_stored_params.get(name, None)
        
        # Get the clean, mathematically justified value
        clean_val = get_cleanest_value(mcmc_val, mcmc_err, init_val)
        
        # Logging to tell you exactly what happened to each variable
        if init_val is not None and clean_val == init_val:
            print(f"  ✅ [STABLE] {name}: Kept Initial Value {init_val:.4g}")
        elif init_val is None:
            print(f"  ✨ [DERIVED] {name}: Snapped to cleanest value: {clean_val}")
        else:
            print(f"  ⚠️ [SNAPPED] {name}: Snapped to cleanest robust value: {clean_val}")

        rebuilt_params.add(name, value=clean_val, vary=True)
        rebuilt_params[name].stderr = mcmc_err

    if 'lattice_constant_au' in original_stored_params:
        lat_val = original_stored_params['lattice_constant_au']
        rebuilt_params.add('lattice_constant_au', value=lat_val, vary=False)
        print(f"  📌 [CONSTANT] lattice_constant_au: Added to reports as Fixed ({lat_val})")
    # if "E_g" in original_stored_params and "E_g" not in rebuilt_params and not is_crystal:
    #     Eg_val = original_stored_params['E_g']*27.2114 if 'E_g_eV' in new_var_names else original_stored_params['E_g']
    #     rebuilt_params.add('E_g', value=Eg_val, vary=False)
    #     print(f"  📌 [CONSTANT] E_g: Added to reports as Fixed ({Eg_val})")

    # --- ASSEMBLE NEW LMFIT OBJECT ---
    res = MinimizerResult()
    res.method = 'emcee_postprocessed'
    res.params = rebuilt_params
    res.var_names = new_var_names
    res.chain = df_chain.values # Assign raw array to trick lmfit
    res.covar = np.cov(df_chain.values, rowvar=False) 
    
    # Carry over old validation stats to preserve LaTeX generation
    res.ndata = old_res.ndata
    res.redchi = old_res.redchi
    res.val_stats = getattr(old_res, 'val_stats', {})
    
    # 5. Generate New Plots and Tables
    post_medium_name = f"{medium_name}_postprocessed"
    
    # Feed the snapped truths to the corner plot
    final_truths = [res.params[name].value for name in new_var_names]
    # --- NEW: Extract fixed constants to pass to the corner plot ---
    fixed_constants = {}
    if 'lattice_constant_au' in original_stored_params:
        fixed_constants['lattice_constant_au'] = original_stored_params['lattice_constant_au']
    if "E_g" in original_stored_params and "E_g" not in rebuilt_params and not is_crystal:
        fixed_constants['E_g_eV'] = original_stored_params['E_g']*27.2114 # if 'E_g_eV' in new_var_names else original_stored_params['E_g']
    generate_publication_corner(df_chain.values, new_var_names, output_dir, post_medium_name, 
                                truths=final_truths, constants=fixed_constants, latex_mapping=latex_mapping)
    generate_latex_summary(res, post_medium_name, output_dir, latex_mapping=latex_mapping)
    
    print(f"\n✅ Post-processing complete! Files saved as {post_medium_name}_*")
    return res

if __name__ == "__main__":
    target_medium = "Diamond_TBmBJ" # Update this to your crystal
    target_medium = "He_Hacc5" # Update this to your crystal
    output_directory = f"/home/manoram/Synchronised/PhDThesis/goodness_of_fit/{target_medium}"
    
    # 1. Fetch the original parameters (Crucial for the snapping function!)
    stored_params = get_parameters(target_medium)
    # lat_const = stored_params['lattice_constant_au']
    E_g_fixed = stored_params['E_g']
    
    # 2. Define modifications
    variables_to_remove = ["E_g"]  # "a0", 
    new_expressions = {
        # Inject the constant directly into the pandas evaluation string
        # "a0_per_au3": f"a0 / ({lat_const}**3)"  ,
        # "E_g_eV": "E_g_fixed * 27.2114"
    }
    my_latex_labels = {
        "lattice_constant_au": r"$a_{\mathrm{lat}} \ [\mathrm{au}]$",
        "a0_per_au3": r"$a_0 \ [\mathrm{au}^{-3}]$",
        "a0": r"$a_0$",
        "a1": r"$a_1$",
        "a2": r"$a_2$",
        "a3": r"$a_3$",
        "a4": r"$a_4$",
        "m_eff": r"$m_{\mathrm{eff}}$",
        "E_g_eV": r"$E_g$ [eV]",
        "E_g": r"$E_g$ [au]",
    }
    
    # 3. Run the engine
    post_process_mcmc(
        target_medium, 
        output_directory, 
        original_stored_params=stored_params,
        drop_vars=variables_to_remove, 
        derived_exprs=new_expressions,
        latex_mapping=my_latex_labels,
        is_crystal=False
    )

    target_medium = "Diamond_TBmBJ" # Update this to your crystal
    output_directory = f"/home/manoram/Synchronised/PhDThesis/goodness_of_fit/{target_medium}"
    
    # 1. Fetch the original parameters (Crucial for the snapping function!)
    stored_params = get_parameters(target_medium)
    lat_const = stored_params['lattice_constant_au']
    
    # 2. Define modifications
    variables_to_remove = ["a0","E_g"]  #  
    new_expressions = {
        # Inject the constant directly into the pandas evaluation string
        "a0_per_au3": f"a0 / ({lat_const}**3)"  ,
        "E_g_eV": "E_g * 27.2114"
    }
    my_latex_labels = {
        "lattice_constant_au": r"$a_{\mathrm{lat}} \ [\mathrm{au}]$",
        "a0_per_au3": r"$a_0 \ [\mathrm{au}^{-3}]$",
        "a0": r"$a_0$",
        "a1": r"$a_1$",
        "a2": r"$a_2$",
        "a3": r"$a_3$",
        "a4": r"$a_4$",
        "m_eff": r"$m_{\mathrm{eff}}$",
        "E_g_eV": r"$E_g$ [eV]",
        "E_g": r"$E_g$ [au]",
    }
    
    # 3. Run the engine
    post_process_mcmc(
        target_medium, 
        output_directory, 
        original_stored_params=stored_params,
        drop_vars=variables_to_remove, 
        derived_exprs=new_expressions,
        latex_mapping=my_latex_labels,
        is_crystal=True
    )