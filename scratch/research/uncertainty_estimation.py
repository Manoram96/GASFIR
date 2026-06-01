from calendar import c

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

from dataclasses import dataclass
@dataclass
class DummyResult:
    """A structured mock object to mimic lmfit.MinimizerResult for downstream reporting."""
    var_names: list
    params: lmfit.Parameters
    method: str = "emcee"  # <--- Add this
    covar: np.ndarray = None
    flatchain: pd.DataFrame = None
    chisqr: float = 0.0
    redchi: float = 0.0
    aic: float = 0.0
    bic: float = 0.0
    ndata: int = 0
    nfev: int = 0          # <--- Good to have for reporting

import matplotlib as mpl
import corner

def generate_publication_corner(flat_samples, var_names, output_dir, medium_name):
    # Temporarily override matplotlib settings for this plot
    with mpl.rc_context({'font.size': 14, 'font.family': 'serif'}):
        fig = corner.corner(
            flat_samples,
            labels=[f"${name}$" for name in var_names], # Format labels in LaTeX
            quantiles=[0.16, 0.5, 0.84], # 1-sigma intervals
            show_titles=True,
            title_kwargs={"fontsize": 14},
            label_kwargs={"fontsize": 16},
            # Map contours strictly to 1-sigma, 2-sigma, and 3-sigma limits
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
            plot_datapoints=False, # Hiding points makes the contours cleaner for dense chains
            fill_contours=True,
            smooth=1.0, # Slight smoothing removes pixelation
            color="#005b96", # Use a professional, print-safe blue or black
            truth_color="firebrick"
        )
        
        out_path = Path(output_dir) / f"{medium_name}_publication_corner.pdf"
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Publication corner plot saved to: {out_path}")
def generate_trace_plot(sampler, var_names, output_dir, medium_name):
    ndim = len(var_names)
    fig, axes = plt.subplots(ndim, figsize=(10, 2 * ndim), sharex=True)
    samples = sampler.get_chain()
    
    with mpl.rc_context({'font.size': 12, 'font.family': 'serif'}):
        for i in range(ndim):
            ax = axes[i]
            # Plot the chains with low opacity to see the density
            ax.plot(samples[:, :, i], "k", alpha=0.3)
            ax.set_xlim(0, len(samples))
            ax.set_ylabel(f"${var_names[i]}$", fontsize=14)
            ax.yaxis.set_label_coords(-0.1, 0.5)
            
        axes[-1].set_xlabel("Step Number", fontsize=14)
        
        out_path = Path(output_dir) / f"{medium_name}_trace.pdf"
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Trace plot saved to: {out_path}")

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
    def __init__(self, original_params, threshold=0.5, checkpoint_file='checkpoint.json', save_interval=50, method="leastsq"):
            # dynamic_ncols adjusts to your window size, position=0 forces it to the bottom
            self.pbar = tqdm(
                desc=f"Running {method}",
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
            self.res_ar = [1e10]
            self.argmin_res = 0
            self.params = original_params

    def callback(self, params, iter_num, resid, *args, **kws):
        # 1. Update the progress bar steps
        steps = iter_num - self.current_iter
        if steps > 0:
            self.pbar.update(steps)
            self.current_iter = iter_num
        self.res_ar.append(np.sum((resid)**2)/len(resid))
        # 2. Calculate drift every N intervals
        if iter_num % self.save_interval == 0:
            argmin_res = np.argmin(np.asarray(self.res_ar))
            if argmin_res!=self.argmin_res:
                self.argmin_res = argmin_res
                with open(self.checkpoint_file, 'w') as f:
                    json.dump(params.valuesdict(), f)
                self.params = params.valuesdict()
        param_str = ", ".join([f"{k}:{f'{v:.2f}'.replace("0.", ".", 1)}" for k, v in self.params.items()])

        # Truncate to a safe length (e.g., 60 chars) so it doesn't wrap
        max_len = 62
        if len(param_str) > max_len:
            param_str = param_str[:max_len]

        # Use set_postfix_str to pass the custom string
        postfix = f"Min res: {self.res_ar[self.argmin_res]:.3f} ({self.argmin_res}th) | params: {param_str}"
        self.pbar.set_postfix_str(postfix)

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
    #dataNA = Gas_data[(Gas_data["FWHM_OC"]==2)  & (Gas_data["wavel"]%20==0)].copy()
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

def setup_bounded_parameters_old(stored_params, relative_bound=2.0, is_crystal=False):
    """
    Creates lmfit Parameters from a dictionary and sets bounds to +/- rel_bounds.
    """
    params = lmfit.Parameters()
    for name, val in stored_params.items():
        if name in ['E_g', 'm_eff'] and not is_crystal:
            params.add(name, value=val, vary=False)
        elif name in ['a0_per_au3']:
            params.add(name, value=val, vary=False)
        else:
            bound_offset = relative_bound * abs(val)
            if bound_offset==0:
                val=1e-6
                bound_offset=4
            elif abs(bound_offset)<0.3:
                print(f"Warning: Relative bound of {relative_bound} is very tight for parameter '{name}' with value {val}. Increasing to 2")
                bound_offset = 4 
            if name in ['a0', 'a1', 'a2']:
                upper_bound = min(val + bound_offset, 1e3)
                lower_bound = max(1e-4, val - bound_offset)
                if name in ['a2']: upper_bound = min(10, val+bound_offset)
            elif name in ['a3']:
                lower_bound = max(-15, val-bound_offset)
                upper_bound = min(15, val+bound_offset)
            elif name in ['a4']:
                lower_bound = max(-5, val-bound_offset)
                upper_bound = min(5, val+bound_offset)
                if is_crystal:
                    lower_bound = max(-1., val - bound_offset)
            elif name in ['E_g']:
                lower_bound = val*0.7
                upper_bound = val*1.2
                # params.add(name, value=val, min=val*0.7, max=val*1.3, vary=True)
            elif name in ['m_eff']:
                lower_bound = 0.05
                upper_bound = 3
                # params.add(name, value=val, min=0.05, max=2, vary=True)
            else:
                lower_bound = val - bound_offset
                upper_bound = val + bound_offset

            params.add(name, value=val, min=lower_bound, max=upper_bound, vary=True)
    print(params.pretty_print())
    return params

def setup_bounded_parameters(stored_params, relative_bound=2.0, is_crystal=False):
    """
    Creates lmfit Parameters from a dictionary and sets bounds to +/- rel_bounds.
    """
    params = lmfit.Parameters()
    for name, val in stored_params.items():
        if name in ['E_g', 'm_eff'] and not is_crystal: # keep bandgap and effective mass fixed for gases, but allow them to vary for crystals where DFT errors can be large
            params.add(name, value=val, vary=False) 
        elif name in ['lattice_constant_au']:
            continue
        else:
            bound_offset = relative_bound * abs(val)
            if name in ['a0_per_au3']: # calculate relevant a0
                a0_offset = bound_offset * (stored_params['lattice_constant_au']**3)
                a0 = val*(stored_params['lattice_constant_au']**3)
                params.add('a0', value=a0, vary=True, min=max(1e-8, a0 - a0_offset), max=a0 + a0_offset)
            elif name in ['a4']:
                if float(val)==0.:
                    continue
                else:
                    lower_bound = max(-5, val-bound_offset)
                    upper_bound = min(5, val+bound_offset)
                    if is_crystal:
                        lower_bound = max(-1., val - bound_offset)
                    params.add(name, value=val, vary=True, min=lower_bound, max=upper_bound)
            else:
                if bound_offset==0:
                    val=1e-6
                    bound_offset=4
                if name in ['a0', 'a1']:
                    upper_bound = min(val + bound_offset, 1e3)
                    lower_bound = max(1e-8, val - bound_offset)
                else:
                    lower_bound = val - bound_offset
                    upper_bound = val + bound_offset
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

def run_fit(medium_name, method='leastsq', output_dir='.', trial_run=False, simultaneous=False, resume=False, rel_bound=2.0, given_params=None, is_crystal=False):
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
    base_res_func = ret_residual_function(dataNA, uncertaintyNA, dataQS, uncertaintyQS, dt=4, dT=0.25, ret_electron_density=is_crystal)
    # --- THE FIX: Safe Residual Wrapper ---
    def safe_res_func(params, *args, **kwargs):
        # Call your original function
        res_array = base_res_func(params, *args, **kwargs)
        res_array = np.asarray(res_array)
        # Check if there are any valid numbers to base our scale on
        valid_mask = np.isfinite(res_array)
        SAFE_MAX = 1e100

        if np.any(valid_mask):
            # Find max valid, but forcefully cap it so the penalty doesn't get out of hand
            max_valid = np.max(np.abs(res_array[valid_mask]))
            max_valid = min(max_valid, SAFE_MAX / 10) # Prevent penalty from exceeding safe max
            penalty = max_valid * 10
        else:
            penalty = 200.0 # 10/5e-2
        cleaned_array = np.nan_to_num(res_array, nan=penalty, posinf=penalty, neginf=-penalty)
        clipped_array = np.clip(cleaned_array, -SAFE_MAX, SAFE_MAX)
        return clipped_array

    # 3. Retrieve Stored Parameters and Apply Bounds
    if given_params is not None:
            print("Overriding loaded parameters with provided ones for plotting...")
            stored_params = given_params
    else:
        stored_params = get_parameters(medium_name)
    params = setup_bounded_parameters(stored_params, relative_bound=rel_bound, is_crystal=is_crystal)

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
            minimizer_kws['max_nfev'] = 200
            # 2. Reduce population size. Total evaluations are roughly (maxiter + 1) * popsize * N_params
            minimizer_kws['popsize'] = 1 
            # Optional: Turn off the final polish step which does extra evaluations
            minimizer_kws['polish'] = False
    emcee_steps = 10 if trial_run else 1000
    emcee_burn = 0 if trial_run else 200

    # 6. Perform the Fit
    if method in ['leastsq', 'differential_evolution']:
        # Initialize Tracker for leastsq
        tracker = ProgressTracker(stored_params, threshold=0.5, checkpoint_file=checkpoint_path, save_interval=25, method=method)
        res = lmfit.minimize(safe_res_func, #args=fit_args,
                                method=method, nan_policy='propagate',
                                iter_cb=tracker.callback,
                                params=params,
                                calc_covar=True,
                                **minimizer_kws)

    # elif method == 'emcee':
    #     # --- EMCEE HDF5 BACKEND SETUP ---
    #     backend_file = f"{output_dir}{medium_name}_emcee_chain.h5"
    #     backend = emcee.backends.HDFBackend(backend_file)

    #     # If a backend file exists, emcee will automatically append to it
    #     if not trial_run and os.path.exists(backend_file):
    #         print(f"🔄 Found emcee backend '{backend_file}'. Resuming walkers...")

    #     res = lmfit.minimize(safe_res_func, #args=fit_args,
    #                             method='emcee', nan_policy='propagate',
    #                             burn=emcee_burn, steps=emcee_steps, thin=10,
    #                             params=params, is_weighted=True, progress=True)#,
    #                             #backend=backend) # Pass the backend to lmfit!
    
    elif method == 'emcee':
        # --- THE FIX: Native emcee implementation for true resuming ---
        print("Setting up native emcee sampler for reliable checkpointing...")
        
        # 1. Identify which parameters are actually varying
        var_names = [name for name in params if params[name].vary]
        ndim = len(var_names)
        nwalkers = max(32, ndim * 4) # Standard emcee heuristic for walker count

        # 2. Define the log-probability function natively
        def log_prob(theta):
            # Apply parameters and strictly enforce boundaries
            for i, name in enumerate(var_names):
                if theta[i] < params[name].min or theta[i] > params[name].max:
                    return -np.inf # Hard boundary to prevent unphysical values
                params[name].value = theta[i]

            # Calculate residuals
            resid = safe_res_func(params)
            
            # If the residual array hit your safety penalty plateau, reject the step
            if np.any(np.abs(resid) >= 1e99):
                return -np.inf
                
            # Return log-likelihood: ln(p) ∝ -0.5 * Σ(resid^2)
            return -0.5 * np.sum(resid**2)

        # 3. Safely handle the HDF5 backend file path
        backend_file = Path(output_dir) / f"{medium_name}_emcee_chain.h5"
        backend = emcee.backends.HDFBackend(str(backend_file))

        # 4. Check if we are resuming or starting fresh
        if not trial_run and backend.iteration > 0:
            print(f"🔄 Found existing backend. Resuming cleanly from iteration {backend.iteration}...")
            initial_state = None # Emcee will automatically read the last walker positions from the file
            steps_to_run = max(0, emcee_steps - backend.iteration)
        else:
            print("🚀 Starting fresh emcee run...")
            backend.reset(nwalkers, ndim)
            initial_theta = np.array([params[n].value for n in var_names])
            # Initialize walkers in a tiny Gaussian ball around the best-fit/initial guess
            initial_state = initial_theta + 1e-4 * np.random.randn(nwalkers, ndim)
            steps_to_run = emcee_steps

        # 5. Run the sampler
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, backend=backend)

        if steps_to_run > 0:
            for _ in tqdm(sampler.sample(initial_state, iterations=steps_to_run), 
                          total=steps_to_run, desc="emcee sampling"):
                pass # The backend handles saving state to disk automatically

        
        # Flatten the chain (discarding burn-in) and save as DataFrame
        # Calculate autocorrelation time dynamically
        try:
            tau = sampler.get_autocorr_time()
            burnin = int(2 * np.max(tau))
            thin = int(0.5 * np.min(tau))
            print(f"Convergence achieved! Max tau: {np.max(tau):.1f} steps.")
            print(f"Dynamically setting discard={burnin} and thin={thin}.")
        except emcee.autocorr.AutocorrError:
            print("Warning: Chain is too short to accurately estimate tau. Using conservative estimates.")
            # Fallback if the chain hasn't fully converged
            tau = sampler.get_autocorr_time(tol=0)
            burnin = int(2 * np.max(tau))
            thin = 1  # Don't thin if we are starved for samples
        full_chain = sampler.get_chain()
        flat_samples = sampler.get_chain(discard=burnin, thin=thin, flat=True)
        lnprob = sampler.get_log_prob(discard=burnin, thin=thin, flat=True)

        # 2. Rebuild the Parameters object with MCMC stats
        rebuilt_params = lmfit.Parameters()
        for i, name in enumerate(var_names):
            p = params[name]
            mcmc_val = np.median(flat_samples[:, i])
            mcmc_err = np.std(flat_samples[:, i])
            rebuilt_params.add(name, value=mcmc_val, vary=p.vary, min=p.min, max=p.max)
            rebuilt_params[name].stderr = mcmc_err

        # 3. USE THE ACTUAL LMFIT OBJECT
        # Pass all necessary attributes as kwargs
        res = lmfit.MinimizerResult(
            method='emcee',
            params=rebuilt_params,
            var_names=var_names,
            chain=full_chain,
            flatchain=pd.DataFrame(flat_samples, columns=var_names),
            lnprob=lnprob,
            ndata=len(dataNA),
            nvarys=len(var_names),
            nfev=sampler.iteration * nwalkers,
            success=True,
            errorbars=True
        )

        # 4. Optional: Manually calculate frequentist stats for the report
        # These aren't standard for MCMC, but fit_report() likes them
        best_resid = safe_res_func(rebuilt_params)
        res.chisqr = np.sum(best_resid**2)
        res.redchi = res.chisqr / (res.ndata - res.nvarys)

        generate_publication_corner(flat_samples, var_names, output_dir, medium_name)
        generate_trace_plot(sampler, var_names, output_dir, medium_name)
    
    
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

    target_medium = "Diamond_TBmBJ"
    # target_medium = "Si_TBmBJ"
    simultaneous = False
    trial_run = True
    # result = run_fit(target_medium, method='leastsq', output_dir=output_directory, trial_run=trial_run, simultaneous=simultaneous, rel_bound=1.0, given_params=result.params.valuesdict(), is_crystal=True)
    result = run_fit(target_medium, method='emcee', output_dir=output_directory, trial_run=trial_run, simultaneous=simultaneous, rel_bound=0.5, given_params=get_parameters(target_medium), is_crystal=True)
    
    # # target_medium = "He_Hacc5"
    # # simultaneous=True # because we want to constrain the fit with the QS data as well, since the NA data is very sparse and does not constrain the parameters well on its own. The QS data will help to break degeneracies and provide more reliable parameter estimates, especially for parameters that are not well-constrained by the NA data alone.
    # #result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=False, simultaneous=simultaneous, rel_bound=40, is_crystal=True)
    # result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=trial_run, simultaneous=simultaneous, rel_bound=4, is_crystal=True)
    # a4_value=result.params['a4'].value
    # a4_stderr=result.params['a4'].stderr if result.params['a4'].stderr is not None else 0.0
    # if result.covar is None:
    #     print("diff_evolution failed at computing covar matrix. Using least_sq with optimized params to obtain covariance estimate")
    #     result = run_fit(target_medium, method='leastsq', output_dir=output_directory, trial_run=trial_run, simultaneous=simultaneous, rel_bound=4, given_params=result.params.valuesdict(), is_crystal=True)

    # if result.covar is not None:
    #     if a4_value - a4_stderr < 0 and a4_value + a4_stderr > 0:
    #         # check if there is high correlations with other parameters, if so print a warning about fixing a4 to zero
    #         corr_matrix = result.covar / np.outer(np.sqrt(np.diag(result.covar)), np.sqrt(np.diag(result.covar)))
    #         a4_index = result.var_names.index('a4')
    #         high_corr = False
    #         for i, name in enumerate(result.var_names):
    #             if i != a4_index and abs(corr_matrix[a4_index, i]) > 0.9:
    #                 high_corr = True
    #                 print(f"⚠️  WARNING: 'a4' is highly correlated with '{name}' (Correlation Coefficient: {corr_matrix[a4_index, i]:.2f}). Fixing it to zero")
    #         if not high_corr:
    #             print(f"⚠️  WARNING: 'a4' is consistent with zero within its uncertainty. (Value: {a4_value:.4g}, StdErr: {a4_stderr:.4g}) Consider fixing 'a4' to zero and re-running the fit for more stable results. The correlations are not high so it might be just that the data does not constrain a4 well.")
    #         else:
    #             result.params['a4'].value = 0
    #             result.params['a4'].vary = False
    #             result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=trial_run, simultaneous=simultaneous, rel_bound=4, given_params=result.params.valuesdict(), is_crystal=True)
    #     # check correlations between a1 and a2, if they are highly correlated, print a warning about fixing a2 to closest integer within error bars, since a1 is more physically meaningful and a2 is more of a correction term that might be less constrained by the data
    #     corr_matrix = result.covar / np.outer(np.sqrt(np.diag(result.covar)), np.sqrt(np.diag(result.covar)))
    #     a1_index = result.var_names.index('a1')
    #     a2_index = result.var_names.index('a2')
    #     if abs(corr_matrix[a1_index, a2_index]) > 0.95:
    #         a2_value = result.params['a2'].value
    #         a2_stderr = result.params['a2'].stderr if result.params['a2'].stderr is not None else 0.0
    #         closest_int = int(round(a2_value))
    #         if abs(closest_int - a2_value) < a2_stderr:
    #             print(f"⚠️  WARNING: 'a1' and 'a2' are highly correlated (Correlation Coefficient: {corr_matrix[a1_index, a2_index]:.2f}). Consider fixing 'a2' to {closest_int} for more stable results.")
    #             result.params['a2'].value = closest_int
    #             result.params['a2'].vary = False
    #             result = run_fit(target_medium, method='differential_evolution', output_dir=output_directory, trial_run=False, simultaneous=simultaneous, rel_bound=4, given_params=result.params.valuesdict())

