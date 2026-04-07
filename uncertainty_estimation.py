import lmfit
import numpy as np
import pandas as pd
from pathlib import Path
import corner
import matplotlib.pyplot as plt
import os
from tqdm.auto import tqdm

# Import your custom modules
from gasfir import ret_residual_function
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir import get_parameters  # Assuming your internal module is named 'param_store'

import json
import emcee

def save_result_to_json(res, filepath):
    """Extracts essential fit statistics and saves them as a clean JSON file."""
    # Convert numpy covariance matrix to a standard Python list
    covar_list = res.covar.tolist() if res.covar is not None else None

    # Pack everything into a standard dictionary
    result_dict = {
        'params': json.loads(res.params.dumps()), # lmfit's built-in JSON exporter
        'covar': covar_list,
        'var_names': res.var_names,
        'chisqr': res.chisqr,
        'redchi': res.redchi,
        'aic': res.aic,
        'bic': res.bic,
        'ndata': res.ndata
    }

    with open(filepath, 'w') as f:
        json.dump(result_dict, f, indent=4)
    print(f"💾 Fit statistics successfully saved to JSON at: {filepath}")

class DummyResult:
    """A lightweight object to hold loaded JSON data so the rest of your script (like LaTeX generation) still works."""
    pass

def load_result_from_json(filepath):
    """Rebuilds the essential fit statistics from a JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    res = DummyResult()
    # lmfit's built-in JSON importer
    res.params = lmfit.Parameters().loads(json.dumps(data['params']))
    res.covar = np.array(data['covar']) if data['covar'] is not None else None
    res.var_names = data['var_names']
    res.chisqr = data['chisqr']
    res.redchi = data['redchi']
    res.aic = data['aic']
    res.bic = data['bic']
    res.ndata = data['ndata']

    return res


class ProgressTracker:
    """
    A custom callback tracker to provide a tqdm progress bar, monitor drift,
    and save parameter checkpoints periodically.
    """
    def __init__(self, original_params, threshold=0.5, checkpoint_file='checkpoint.json', save_interval=50):
            # dynamic_ncols adjusts to your window size, position=0 forces it to the bottom
            self.pbar = tqdm(
                desc="Running leastsqdifferential_evolution",
                unit=" eval",
                dynamic_ncols=True,
                position=0,
                leave=True,
                smoothing=0.1 # Prevents the speed estimate from jumping around too wildly
            )
            self.current_iter = 0
            self.original_params = original_params
            self.threshold = threshold
            self.drift_warnings_issued = set()
            self.checkpoint_file = checkpoint_file
            self.save_interval = save_interval

    def callback(self, params, iter_num, resid, *args, **kws):
        # 1. Update the progress bar steps
        steps = iter_num - self.current_iter
        if steps > 0:
            self.pbar.update(steps)
            self.current_iter = iter_num

        # 2. Calculate drift every N intervals
        max_drift = 0.0
        if iter_num % self.save_interval == 0:
            for name, orig_val in self.original_params.items():
                if name in params and params[name].vary:
                    current_val = params[name].value
                    if orig_val != 0:
                        drift = abs((current_val - orig_val) / orig_val)
                    else:
                        drift = abs(current_val)

                    max_drift = max(max_drift, drift)

                    # Issue warning if threshold is crossed
                    if drift > self.threshold and name not in self.drift_warnings_issued:
                        tqdm.write(f"⚠️  WARNING: '{name}' drifted by {drift:.2%} at eval {iter_num}. (Old: {orig_val:.4g}, Current: {current_val:.4g})")
                        self.drift_warnings_issued.add(name)

        self.pbar.set_postfix({'Max Drift': f"{max_drift:.2%}"})

        # 3. Save a checkpoint every N intervals
        if iter_num % self.save_interval == 0:
            with open(self.checkpoint_file, 'w') as f:
                json.dump(params.valuesdict(), f)

    def close(self):
        self.pbar.close()

def load_and_filter_data(medium_name, simultaneous=False):
    """
    Loads the pre-processed data file and filters based on the 'used for fit' column.
    If simultaneous=True, also returns dataQS and uncertaintyQS.
    """
    Gas = medium_name#.split('_')[0]
    file_path = f'/home/manoram/Synchronised/gasfir/Data/withFit/{Gas}_P_fit.csv'

    try:
        Gas_data = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Could not find the data file at {file_path}")

    fit_col = "Used_for_fit" if "Used_for_fit" in Gas_data.columns else "used for fit"

    if fit_col not in Gas_data.columns:
        raise ValueError(f"Could not find the fit boolean column in {file_path}")

    # --- Load NA Data ---
    dataNA = Gas_data[Gas_data[fit_col] == True].copy()
    #dataNA = Gas_data.copy() #[Gas_data[fit_col] == True].copy()
    # dataNA = Gas_data[((Gas_data["intens"]==1e14)|(Gas_data["intens"]==8e13)) & (Gas_data["FWHM_OC"]==2)].copy()
    # dataNA = Gas_data[(Gas_data["intens"]==1e14) & (Gas_data["FWHM_OC"]==2)].copy()
    if len(dataNA) == 0:
        raise ValueError(f"No rows found where '{fit_col}' is True in {file_path}")
    dataNA["pulses"] = ret_pulse_from_pandas_table(dataNA)
    uncertaintyNA = 5e-2 * dataNA['Y'].to_numpy()
    print(f"Loaded {len(dataNA)} NA points used for fitting from {file_path}")

    # --- Load QS Data (if simultaneous) ---
    if simultaneous:
        print("Loading QS data for simultaneous fit...")
        ArminRate=pd.read_table(f"Data/Unprocessed/QS_data/{medium_name}.rate", comment='#', sep=" +", engine='python', names=["field", "Y"], usecols=[0,1], skiprows=1)
        ArminRate["Function_to_fit"]="Log_get_rate_quasi_static_limit"
        dataQS=ArminRate[ArminRate.field<=2*(24.587/27.2114)**2/4] #only field 4 times the ABI limit F_b= (I_p)**2 /(4 * Z_c)
        uncertaintyQS=dataQS.Y.to_numpy()*5e-2 #np.linspace(1e-2,0.05, len(dataQS.field))
        print(f"Loaded {len(dataQS)} QS points used for fitting.")

        return dataNA, uncertaintyNA, dataQS, uncertaintyQS

    return dataNA, uncertaintyNA

def setup_bounded_parameters(stored_params, relative_bound=2.0):
    """
    Creates lmfit Parameters from a dictionary and sets bounds to +/- 300%.
    """
    params = lmfit.Parameters()
    for name, val in stored_params.items():
        if name in ['E_g', 'm_eff'] or float(val) == 0.:
            params.add(name, value=val, vary=False)
        else:
            bound_offset = relative_bound * abs(val)
            if bound_offset==0:
                val=1e-6
                bound_offset=0.5
            upper_bound = val + bound_offset
            if name in ['a0', 'a1']:
                lower_bound = max(1e-6, val - bound_offset)
            else:
                lower_bound = val - bound_offset

            params.add(name, value=val, min=lower_bound, max=upper_bound, vary=True)
    print(params.pretty_print())
    return params

def check_parameter_drift(original_params, res_params, threshold=0.5):
    """
    Alerts the user if the new best-fit shifts by more than a given threshold (default 1%).
    """
    print("\n--- Parameter Drift Check ---")
    drift_detected = False
    for name, val in original_params.items():
        if name in res_params and res_params[name].vary:
            new_val = res_params[name].value
            pct_change = abs((new_val - val) / val) if val != 0 else abs(new_val)

            if pct_change > threshold:
                print(f"WARNING: '{name}' drifted by {pct_change:.2%}. (Old: {val:.4g}, New: {new_val:.4g})")
                drift_detected = True
            else:
                print(f"'{name}': {pct_change:.4%} change (Stable)")
    if not drift_detected:
        print(f"All varying parameters remained strictly within the {threshold:.0%} drift threshold.")
    print("-----------------------------\n")

def generate_corner_plot(res, medium_name, method, output_dir, original_params):
    """
    Generates a corner plot using emcee chains or sampling the leastsq/differential_evolution covariance matrix.
    """
    var_names = res.var_names
    truths = [original_params[name] for name in var_names]
    fig = None

    if method == 'emcee':
        fig = corner.corner(
            res.flatchain,
            labels=var_names,
            truths=truths,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True
        )
    elif method in ['leastsq', 'differential_evolution']:
        if res.covar is not None:
            means = [res.params[name].value for name in var_names]
            # Add a small epsilon to the diagonal for numerical stability during sampling
            covar = res.covar + np.eye(len(var_names)) * 1e-10
            samples = np.random.multivariate_normal(means, covar, size=50000)

            fig = corner.corner(
                samples,
                labels=var_names,
                truths=truths,
                quantiles=[0.16, 0.5, 0.84],
                show_titles=True
            )
        else:
            print("Warning: Covariance matrix could not be estimated. Cannot generate leastsq/differential_evolution corner plot.")
            return

    if fig is not None:
        out_path = Path(output_dir) / f"{medium_name}_{method}_corner.png"
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Corner plot saved to: {out_path}")

def generate_latex_summary(res, medium_name, method, output_dir):
    """
    Extracts uncertainties and covariance from lmfit result, writes a .tex file,
    and includes the generated corner plot with captions.
    """
    # Escaped name for LaTeX text rendering
    clean_name = medium_name.replace('_', r'\_')

    latex_str = f"\\section*{{Fit Summary for {clean_name}}}\n\n"

    # 1. Parameter and Uncertainty Table
    latex_str += "\\subsection*{Parameters and Uncertainties}\n"
    latex_str += "\\begin{table}[htbp]\n\\centering\n"
    latex_str += "\\begin{tabular}{l c c c}\n\\hline\n"
    latex_str += "Parameter & Initial Value & Best Fit & Uncertainty ($\\pm$) \\\\\n\\hline\n"

    for name, param in res.params.items():
        if not param.vary:
            latex_str += f"${name}$ & {param.init_value:.4g} & {param.value:.4g} & (Fixed) \\\\\n"
        else:
            err = param.stderr if param.stderr is not None else float('nan')
            latex_str += f"${name}$ & {param.init_value:.4g} & {param.value:.4g} & {err:.4g} \\\\\n"

    latex_str += "\\hline\n\\end{tabular}\n"
    latex_str += f"\\caption{{Best fit parameters and standard errors for {clean_name}.}}\n"
    latex_str += f"\\label{{tab:params_{medium_name}}}\n"
    latex_str += "\\end{table}\n\n"

    # 2. Covariance Matrix Table
    if res.covar is not None:
        latex_str += "\\subsection*{Covariance Matrix}\n"
        var_names = res.var_names
        num_vars = len(var_names)

        latex_str += "\\begin{table}[htbp]\n\\centering\n"
        # Resize box if the matrix gets too wide for the page
        latex_str += "\\resizebox{\\textwidth}{!}{\n"
        col_format = "l" + " c" * num_vars
        latex_str += f"\\begin{{tabular}}{{{col_format}}}\n\\hline\n"

        latex_str += " & " + " & ".join([f"${n}$" for n in var_names]) + " \\\\\n\\hline\n"

        for i, name_row in enumerate(var_names):
            row_str = f"${name_row}$"
            for j in range(num_vars):
                val = res.covar[i, j]
                row_str += f" & {val:.2e}"
            latex_str += row_str + " \\\\\n"

        latex_str += "\\hline\n\\end{tabular}\n}\n"
        latex_str += f"\\caption{{Parameter covariance matrix for {clean_name}.}}\n"
        latex_str += f"\\label{{tab:covar_{medium_name}}}\n"
        latex_str += "\\end{table}\n\n"

    # 3. Insert the Corner Plot Figure
    plot_filename = f"{medium_name}_{method}_corner.png"
    latex_str += "\\subsection*{Parameter Correlations}\n"
    latex_str += "\\begin{figure}[htbp]\n"
    latex_str += "    \\centering\n"
    # Assuming the main .tex file compiles from a path where this image is accessible
    latex_str += f"    \\includegraphics[width=0.9\\textwidth]{{{plot_filename}}}\n"
    latex_str += f"    \\caption{{Corner plot showing the 1D marginal distributions and 2D parameter correlations for {clean_name}. The distributions were estimated utilizing the {method} algorithm.}}\n"
    latex_str += f"    \\label{{fig:corner_{medium_name}_{method}}}\n"
    latex_str += "\\end{figure}\n"

    # Save to file
    out_path = Path(output_dir) / f"{medium_name}_fit_summary.tex"
    with open(out_path, "w") as f:
        f.write(latex_str)
    print(f"LaTeX summary saved to: {out_path}")

def run_fit(medium_name, method='leastsq', output_dir='.', trial_run=False, simultaneous=False, resume=False, rel_bound=2.0, given_params=None):
    """
    Main function to run the optimization, save checkpoints, and generate reports.
    """
    print(f"--- Processing {medium_name} | Method: {method} | Trial Run: {trial_run} | Simultaneous: {simultaneous} ---")

    # 1. Check for an already completed JSON result
    result_file = Path(output_dir) / f"{medium_name}_{method}_final_result.json"
    if os.path.exists(result_file) and resume:
        print(f"✅ Found completed fit result at {result_file}.")
        print("Loading statistics directly for plotting/reporting...")
        res = load_result_from_json(result_file)
        if given_params is not None:
            print("Overriding loaded parameters with provided ones for plotting...")
            stored_params = given_params
        else:
            stored_params = get_parameters(medium_name)
        generate_corner_plot(res, medium_name, method, output_dir, stored_params)
        generate_latex_summary(res, medium_name, method, output_dir)
        return res

    # 2. Load Data and set up the correct residual function
    if simultaneous:
        dataNA, uncertaintyNA, dataQS, uncertaintyQS = load_and_filter_data(medium_name, simultaneous=True)
    else:
        dataNA, uncertaintyNA = load_and_filter_data(medium_name, simultaneous=False)
        dataQS = None
        uncertaintyQS = None
    base_res_func = ret_residual_function(dataNA, uncertaintyNA, dataQS, uncertaintyQS, dt=2, dT=0.5, ret_electron_density=False)
    # --- THE FIX: Safe Residual Wrapper ---
    def safe_res_func(params, *args, **kwargs):
        # Call your original function
        res_array = base_res_func(params, *args, **kwargs)
        res_array = np.asarray(res_array)
        # Check if there are any valid numbers to base our scale on
        valid_mask = np.isfinite(res_array)

        if np.any(valid_mask):
            # Find the maximum absolute valid error and make the penalty slightly worse (e.g., 10x)
            max_valid = np.max(np.abs(res_array[valid_mask]))
            #print(f"total residual function gives NaN, max valid value is {max_valid}")
            penalty = max_valid * 10
        else:
            # Fallback if the entire array is NaN/Inf
            penalty = 10/5e-2 # Keep this much smaller than 1e9!

        return np.nan_to_num(res_array, nan=penalty, posinf=penalty, neginf=-penalty)

    # 3. Retrieve Stored Parameters and Apply Bounds
    if given_params is not None:
            print("Overriding loaded parameters with provided ones for plotting...")
            stored_params = given_params
    else:
        stored_params = get_parameters(medium_name)
    params = setup_bounded_parameters(stored_params, relative_bound=rel_bound)

    # 4. Set up leastsq checkpointing
    checkpoint_path = f"{output_dir}{medium_name}_leastsq_checkpoint.json"

    # If a checkpoint exists, load the saved parameters to resume
    if method in ['leastsq', 'differential_evolution'] and os.path.exists(checkpoint_path) and resume:
        print(f"🔄 Found checkpoint file '{checkpoint_path}'. Resuming from saved state...")
        with open(checkpoint_path, 'r') as f:
            saved_state = json.load(f)
            for name, val in saved_state.items():
                if name in params and params[name].vary:
                    params[name].value = val



    # 5. Set up constraints for trial runs vs full runs
    #leastsq_kws = {'max_nfev': 20} if trial_run else {}
    minimizer_kws = {}
    if trial_run:
        if method == 'leastsq':
            minimizer_kws['max_nfev'] = 20
        elif method == 'differential_evolution':
            minimizer_kws['options'] = {'maxfev': 20}
    emcee_steps = 20 if trial_run else 1000
    emcee_burn = 0 if trial_run else 200

    # 6. Perform the Fit
    if method in ['leastsq', 'differential_evolution']:
        # Initialize Tracker for leastsq
        tracker = ProgressTracker(stored_params, threshold=0.5, checkpoint_file=checkpoint_path, save_interval=25)
        res = lmfit.minimize(safe_res_func, #args=fit_args,
                                method=method, nan_policy='propagate',
                                iter_cb=tracker.callback,
                                params=params,
                                **minimizer_kws)

    elif method == 'emcee':
        # --- EMCEE HDF5 BACKEND SETUP ---
        backend_file = f"{output_dir}{medium_name}_emcee_chain.h5"
        backend = emcee.backends.HDFBackend(backend_file)

        # If a backend file exists, emcee will automatically append to it
        if not trial_run and os.path.exists(backend_file):
            print(f"🔄 Found emcee backend '{backend_file}'. Resuming walkers...")

        res = lmfit.minimize(safe_res_func, #args=fit_args,
                                method='emcee', nan_policy='propagate',
                                burn=emcee_burn, steps=emcee_steps, thin=10,
                                params=params, is_weighted=True, progress=True)#,
                                #backend=backend) # Pass the backend to lmfit!
    else:
        raise ValueError("Method must be 'leastsq' or 'emcee'")

    # Cleanup leastsq checkpoint on successful completion
    if method in ['leastsq', 'differential_evolution'] and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        tracker.close()



    print("\n")
    print(lmfit.fit_report(res))
    #print(res.params.pretty_print())
    print(res.params.valuesdict())

    # 7. Save the final completed result to JSON
    save_result_to_json(res, result_file)

    # 8. Post-processing
    check_parameter_drift(stored_params, res.params)
    generate_corner_plot(res, medium_name, method, output_dir, stored_params)
    generate_latex_summary(res, medium_name, method, output_dir)

    return res
if __name__ == "__main__":
    output_directory = "/home/manoram/Synchronised/PhDThesis/goodness_of_fit/"
    os.makedirs(output_directory, exist_ok=True)

    target_medium = "Ar_SAE"
    result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=False, simultaneous=False, rel_bound=1.5)
    result = run_fit(target_medium, method='leastsq', output_dir=output_directory, trial_run=False, simultaneous=False, rel_bound=1.0, given_params=result.params.valuesdict())
    result = run_fit(target_medium, method='emcee', output_dir=output_directory, trial_run=False, simultaneous=False, rel_bound=0.5, given_params=result.params.valuesdict())

    # # Helium hacc
    # target_medium = "He_Hacc5"
    # result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=False, simultaneous=True, rel_bound=1.5)
    # result = run_fit(target_medium, method='leastsq', output_dir=output_directory, trial_run=False, simultaneous=True, rel_bound=1.0, given_params=result.params.valuesdict())
    # result = run_fit(target_medium, method='emcee', output_dir=output_directory, trial_run=False, simultaneous=True, rel_bound=0.5, given_params=result.params.valuesdict())