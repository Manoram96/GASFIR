import os
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import lmfit
import emcee
import corner

# Import your custom modules
from gasfir.fitting import ret_residual_function
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir import get_parameters  # Assuming your internal module is named 'param_store'
from lmfit.minimizer import MinimizerResult

# =============================================================================
# 1. DATA STRUCTURES & I/O
# =============================================================================

@dataclass
class DummyResult:
    """A structured mock object used ONLY when loading previously saved JSON fits."""
    var_names: list
    params: lmfit.Parameters
    method: str = "emcee"
    covar: np.ndarray = None
    flatchain: pd.DataFrame = None
    chisqr: float = 0.0
    redchi: float = 0.0
    aic: float = 0.0
    bic: float = 0.0
    ndata: int = 0
    nvarys: int = 0
    nfev: int = 0
    success: bool = True
    errorbars: bool = True

def save_result_to_json(res, filepath):
    """Extracts essential fit statistics and saves them as a clean JSON file."""
    covar_list = res.covar.tolist() if getattr(res, 'covar', None) is not None else None

    result_dict = {
        'params': json.loads(res.params.dumps()),
        'covar': covar_list,
        'var_names': getattr(res, 'var_names', []),
        'chisqr': getattr(res, 'chisqr', 0.0),
        'redchi': getattr(res, 'redchi', 0.0),
        'aic': getattr(res, 'aic', 0.0),
        'bic': getattr(res, 'bic', 0.0),
        'ndata': getattr(res, 'ndata', 0),
        'method': getattr(res, 'method', 'unknown'),
        'val_stats': getattr(res, 'val_stats', {})
    }

    with open(filepath, 'w') as f:
        json.dump(result_dict, f, indent=4)
    print(f"💾 Fit statistics successfully saved to JSON at: {filepath}")

def load_result_from_json(filepath):
    """Rebuilds the essential fit statistics from a JSON file into a DummyResult."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    res = DummyResult(
        params=lmfit.Parameters().loads(json.dumps(data['params'])),
        var_names=data.get('var_names', []),
        method=data.get('method', 'emcee')
    )
    res.covar = np.array(data['covar']) if data.get('covar') is not None else None
    res.chisqr = data.get('chisqr', 0.0)
    res.redchi = data.get('redchi', 0.0)
    res.aic = data.get('aic', 0.0)
    res.bic = data.get('bic', 0.0)
    res.ndata = data.get('ndata', 0)
    res.val_stats = data.get('val_stats', {})
    return res

# =============================================================================
# 2. DATA LOADING & PREP
# =============================================================================

def load_and_filter_data(medium_name, simultaneous=False):
    """Loads pre-processed data and filters based on 'used for fit'."""
    Gas = medium_name
    file_path = f'/home/manoram/Synchronised/gasfir/Data/withFit/{Gas}_P_fit.csv'

    try:
        Gas_data = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Could not find the data file at {file_path}")

    fit_col = "Used_for_fit" if "Used_for_fit" in Gas_data.columns else "used for fit"
    if fit_col not in Gas_data.columns:
        raise ValueError(f"Could not find fit boolean column in {file_path}")

    dataNA = Gas_data[Gas_data[fit_col] == True].copy()
    if len(dataNA) == 0:
        raise ValueError(f"No rows found where '{fit_col}' is True.")
        
    dataNA["pulses"] = ret_pulse_from_pandas_table(dataNA)
    uncertaintyNA = 5e-2 * dataNA['Y'].to_numpy()
    print(f"Loaded {len(dataNA)} NA points from {file_path}")
    
    # --- Load FULL Validation Data ---
    dataVal_full = Gas_data[Gas_data[fit_col] == False].copy()
    if len(dataVal_full) > 0:
        dataVal_full["pulses"] = ret_pulse_from_pandas_table(dataVal_full)
        print(f"Loaded {len(dataVal_full)} total points for Out-of-Sample Validation.")
    else:
        dataVal_full = None
        print("No validation data found. Skipping out-of-sample metrics.")

    if simultaneous:
        print("Loading QS data for simultaneous fit...")
        ArminRate = pd.read_table(f"Data/Unprocessed/QS_data/{medium_name}.rate", 
                                  comment='#', sep=" +", engine='python', 
                                  names=["field", "Y"], usecols=[0,1], skiprows=1)
        ArminRate["Function_to_fit"] = "Log_get_rate_quasi_static_limit"
        dataQS = ArminRate[ArminRate.field <= 2*(24.587/27.2114)**2/4]
        uncertaintyQS = dataQS.Y.to_numpy() * 5e-2
        print(f"Loaded {len(dataQS)} QS points.")
        return dataNA, uncertaintyNA, dataQS, uncertaintyQS, dataVal_full
    return dataNA, uncertaintyNA, dataVal_full

def setup_bounded_parameters(stored_params, relative_bound=2.0, is_crystal=False):
    """Creates lmfit Parameters from dictionary and sets bounds."""
    params = lmfit.Parameters()
    for name, val in stored_params.items():
        if name in ['E_g', 'm_eff'] and not is_crystal:
            params.add(name, value=val, vary=False) 
        elif name in ['lattice_constant_au']:
            continue
        else:
            bound_offset = relative_bound * abs(val)
            if name in ['a0_per_au3']:
                a0_offset = bound_offset * (stored_params['lattice_constant_au']**3)
                a0 = val * (stored_params['lattice_constant_au']**3)
                params.add('a0', value=a0, vary=True, min=max(1e-8, a0 - a0_offset), max=a0 + a0_offset)
            elif name in ['a4']:
                if float(val) == 0.:
                    continue
                else:
                    lower_bound = max(-5, val - bound_offset)
                    upper_bound = min(5, val + bound_offset)
                    if is_crystal:
                        lower_bound = max(-1., val - bound_offset)
                    params.add(name, value=val, vary=True, min=lower_bound, max=upper_bound)
            else:
                if bound_offset == 0:
                    val = 1e-6
                    bound_offset = 4
                if name in ['a0', 'a1']:
                    upper_bound = min(val + bound_offset, 1e3)
                    lower_bound = max(1e-8, val - bound_offset)
                else:
                    lower_bound = val - bound_offset
                    upper_bound = val + bound_offset
                params.add(name, value=val, min=lower_bound, max=upper_bound, vary=True)
                
    print("\n--- Current Initial Parameters for MCMC Run ---")
    print(params.pretty_print())
    return params

# =============================================================================
# 3. STATISTICAL REGULARIZATION
# =============================================================================
def get_cleanest_value(mcmc_median, mcmc_err, initial_val):
    ''' 1. Returns the initial value if it falls within the 1-sigma error bars.
        2. Else, finds the number with the least significant figures inside the error bars. '''
    low = mcmc_median - mcmc_err
    high = mcmc_median + mcmc_err

    # Rule 1: Prioritize the initial guess if it's statistically valid
    if low <= initial_val <= high:
        return initial_val
        
    # Rule 2: If 0 is mathematically viable, use 0
    if low <= 0 <= high:
        return 0.0
        
    # Rule 3: Find the number with the fewest significant figures in the interval
    for sig in range(1, 15):
        fmt = "{:." + str(sig) + "g}"
        
        cand = float(fmt.format(mcmc_median))
        if low <= cand <= high:
            return cand
            
        cand_low = float(fmt.format(low))
        if low <= cand_low <= high:
            return cand_low
            
        cand_high = float(fmt.format(high))
        if low <= cand_high <= high:
            return cand_high
            
    return mcmc_median # Fallback to exact median if extreme precision is required

# =============================================================================
# 4. THESIS PLOTTING & REPORTING
# =============================================================================

def generate_publication_corner(flat_samples, var_names, output_dir, medium_name, truths=None, latex_mapping=None, constants=None):
    """Generates a high-quality PDF corner plot with embedded true-value and correlation tables."""
    if latex_mapping is None: latex_mapping = {}
    if constants is None: constants = {}
    
    # Map the variable names to their LaTeX equivalents
    display_labels = [latex_mapping.get(name, f"${name.replace('_', (chr(92)+'_'))}$") for name in var_names]

    with mpl.rc_context({'font.size': 14, 'font.family': 'serif'}):
        fig = corner.corner(
            flat_samples,
            labels=display_labels,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            truths=truths,
            truth_color="firebrick",
            title_kwargs={"fontsize": 14},
            label_kwargs={"fontsize": 16},
            levels=(1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)),
            plot_datapoints=False,
            fill_contours=True,
            smooth=1.0,
            color="#005b96"
        )
        
        if truths is not None:
            # ==========================================
            # TABLE 1: ADOPTED VALUES & CONSTANTS
            # ==========================================
            # [left, bottom, width, height]
            ax_params = fig.add_axes([0.60, 0.75, 0.35, 0.25]) 
            ax_params.axis("off") 
            
            table_data = [["Parameter", "Adopted Value"]]
            
            # 1a. Add fitted parameters (color-coded red)
            for i, name in enumerate(var_names):
                val_str = f"{truths[i]:.4g}"
                table_data.append([display_labels[i], val_str])
                
            # 1b. Add fixed constants (left black)
            num_fitted = len(var_names)
            for c_name, c_val in constants.items():
                c_label = latex_mapping.get(c_name, f"${c_name.replace('_', (chr(92)+'_'))}$")
                table_data.append([c_label, f"{c_val:.4g} (Fixed)"])
                
            tbl_params = ax_params.table(
                cellText=table_data, loc='center', cellLoc='center', edges='horizontal'
            )
            tbl_params.auto_set_font_size(False)
            tbl_params.set_fontsize(14)
            tbl_params.scale(1, 1.8) 
            
            # Apply color coding to the params table
            for (row, col), cell in tbl_params.get_celld().items():
                if row == 0:
                    cell.get_text().set_weight('bold')
                    if col == 1: cell.get_text().set_color('firebrick')
                elif 1 <= row <= num_fitted: # Fitted variables
                    if col == 1: 
                        cell.get_text().set_color('firebrick')
                        cell.get_text().set_weight('bold')
                else: # Constants
                    if col == 1: 
                        cell.get_text().set_color('black') # Keep fixed constants black!

            # ==========================================
            # TABLE 2: CORRELATION MATRIX (LATEX STYLE)
            # ==========================================
            # [left, bottom, width, height]
            ax_corr = fig.add_axes([0.53, 0.6, 0.42, 0.15]) 
            ax_corr.axis("off")
            ax_corr.set_title("Correlation Matrix", fontsize=14, fontweight='bold', pad=10)
            
            # Calculate correlation dynamically
            corr_matrix = np.corrcoef(flat_samples, rowvar=False)
            
            corr_data = [[""] + display_labels] # Header row
            for i in range(len(var_names)):
                row = [display_labels[i]] # First column
                for j in range(len(var_names)):
                    if i == j:
                        row.append("1") # Exact match for \mathbf{1}
                    else:
                        row.append(f"{corr_matrix[i, j]:.2g}") # 3 significant figures!
                corr_data.append(row)
                
            # Set edges='open' to start with a blank canvas (no grid)
            tbl_corr = ax_corr.table(
                cellText=corr_data, loc='center', cellLoc='center', edges='open'
            )
            tbl_corr.auto_set_font_size(False)
            tbl_corr.set_fontsize(12)
            tbl_corr.scale(1, 1.8) # Stretch rows slightly to mimic math arrays
            
            # Apply LaTeX-style formatting cell by cell
            for (r, c), cell in tbl_corr.get_celld().items():
                
                # 1. Manage the Grid Lines (mimicking 'c|cccc' and '\hline')
                if r == 0 and c == 0:
                    cell.visible_edges = 'BR' # Bottom and Right
                elif r == 0:
                    cell.visible_edges = 'B'  # Bottom only (the \hline)
                elif c == 0:
                    cell.visible_edges = 'R'  # Right only (the | separator)
                else:
                    cell.visible_edges = ''   # Empty (no grid inside the matrix)

                # Make the divider lines slightly thicker to look like LaTeX
                cell.set_linewidth(1.5)
                
                # 2. Make headers bold
                if r == 0 or c == 0:
                    cell.get_text().set_weight('bold')
                    
                # 3. Make the diagonal '1' bold
                if r > 0 and c > 0 and r == c:
                    cell.get_text().set_weight('bold')

        out_path = Path(output_dir) / f"{medium_name}_publication_corner.pdf"
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"📊 Publication corner plot saved to: {out_path}")

def generate_trace_plot(sampler, var_names, output_dir, medium_name, latex_mapping=None):
    """Generates a trace plot to visually prove MCMC chain convergence."""
    if latex_mapping is None: latex_mapping = {}
    
    ndim = len(var_names)
    fig, axes = plt.subplots(ndim, figsize=(10, 2 * ndim), sharex=True)
    samples = sampler.get_chain()
    
    with mpl.rc_context({'font.size': 12, 'font.family': 'serif'}):
        if ndim == 1: axes = [axes] 
        
        for i in range(ndim):
            ax = axes[i]
            ax.plot(samples[:, :, i], "k", alpha=0.3)
            ax.set_xlim(0, len(samples))
            
            # <--- Apply the mapping to the Y-axis label
            display_label = latex_mapping.get(var_names[i], f"${var_names[i].replace('_', (chr(92)+'_'))}$")
            ax.set_ylabel(display_label, fontsize=14)
            ax.yaxis.set_label_coords(-0.1, 0.5)
            
        axes[-1].set_xlabel("Step Number", fontsize=14)
        out_path = Path(output_dir) / f"{medium_name}_trace.pdf"
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

def generate_latex_summary(res, medium_name, output_dir, latex_mapping=None):
    """Generates a complete LaTeX section using standard booktabs formatting."""
    if latex_mapping is None: latex_mapping = {}
    
    clean_name = medium_name.replace('_', (chr(92)+'_'))
    latex_str = f"\\section*{{Fit Summary for {clean_name}}}\n\n"

    # 1. Parameters Table
    latex_str += "\\subsection*{Parameters and Uncertainties}\n"
    latex_str += "\\begin{table}[htbp]\n\\centering\n"
    latex_str += "\\begin{tabular}{l c c c}\n\\toprule\n"
    latex_str += "Parameter & Initial Value & Best Fit & Uncertainty ($\\pm$) \\\\\n\\midrule\n"

    for name, param in res.params.items():
        # <--- Apply mapping to the Parameter Table Row Names
        display_name = latex_mapping.get(name, f"${name.replace('_', (chr(92)+'_'))}$")
        
        if not param.vary:
            latex_str += f"{display_name} & {param.init_value:.4g} & {param.value:.4g} & (Fixed) \\\\\n"
        else:
            err = param.stderr if param.stderr is not None else float('nan')
            latex_str += f"{display_name} & {param.init_value:.4g} & {param.value:.4g} & {err:.4g} \\\\\n"

    latex_str += "\\bottomrule\n\\end{tabular}\n"
    latex_str += f"\\caption{{Best fit parameters and standard errors for {clean_name}.}}\n"
    latex_str += f"\\label{{tab:params_{medium_name}}}\n\\end{{table}}\n\n"

    # 2. Out-of-Sample Validation Table (UPGRADED WITH AVG ERROR)
    if hasattr(res, 'val_stats') and res.val_stats:
        latex_str += "\\subsection*{Out-of-Sample Validation}\n"
        latex_str += "\\begin{table}[htbp]\n\\centering\n"
        # Added an extra 'c' for the new column
        latex_str += "\\begin{tabular}{l c c c c}\n\\toprule\n"
        latex_str += "Data Subset & $N$ Points & Reduced $\\chi^2$ & RMSE & Avg. Error \\\\\n\\midrule\n"
        
        # Calculate baseline training error (Assuming 5% base uncertainty)
        # We multiply by 5.0 to get the direct percentage value for the table
        train_avg_err = np.sqrt(res.redchi) * 5.0
        
        latex_str += f"Training Data (Baseline) & {res.ndata} & {res.redchi:.3f} & - & {train_avg_err:.1f}\\% \\\\\n\\midrule\n"

        for subset_name, stats in res.val_stats.items():
            clean_subset = subset_name.replace('_', (chr(92)+'_'))
            
            # Calculate validation subset error
            val_avg_err = np.sqrt(stats['redchi']) * 5.0
            
            latex_str += f"{clean_subset} & {stats['N']} & {stats['redchi']:.3f} & {stats['rmse']:.3e} & {val_avg_err:.1f}\\% \\\\\n"

        latex_str += "\\bottomrule\n\\end{tabular}\n"
        latex_str += f"\\caption{{Out-of-sample predictive performance across distinct physical regimes for {clean_name}. The Avg. Error column interprets the reduced $\\chi^2$ as the actual percentage miss relative to the 5\\% assumed experimental uncertainty.}}\n"
        latex_str += f"\\label{{tab:val_{medium_name}}}\n\\end{{table}}\n\n"


    # 2. Out-of-Sample Validation Table (UPGRADED WITH AVG ERROR)
    if hasattr(res, 'val_stats') and res.val_stats:
        latex_str += "\\subsection*{Out-of-Sample Validation}\n"
        latex_str += "\\begin{table}[htbp]\n\\centering\n"
        # Added an extra 'c' for the new column
        latex_str += "\\begin{tabular}{l c c c c}\n\\toprule\n"
        latex_str += "Data Subset & $N$ Points & Reduced $\\chi^2$ & RMSE & Avg. Error \\\\\n\\midrule\n"
        
        # Calculate baseline training error (Assuming 5% base uncertainty)
        # We multiply by 5.0 to get the direct percentage value for the table
        train_avg_err = np.sqrt(res.redchi) * 5.0
        
        latex_str += f"Training Data (Baseline) & {res.ndata} & {res.redchi:.3f} & - & {train_avg_err:.1f}\\% \\\\\n\\midrule\n"

        for subset_name, stats in res.val_stats.items():
            clean_subset = subset_name.replace('_', (chr(92)+'_'))
            
            # Calculate validation subset error
            val_avg_err = np.sqrt(stats['redchi']) * 5.0
            
            latex_str += f"{clean_subset} & {stats['N']} & {stats['redchi']:.3f} & {stats['rmse']:.3e} & {val_avg_err:.1f}\\% \\\\\n"

        latex_str += "\\bottomrule\n\\end{tabular}\n"
        latex_str += f"\\caption{{Out-of-sample predictive performance across distinct physical regimes for {clean_name}. The Avg. Error column interprets the reduced $\\chi^2$ as the actual percentage miss relative to the 5\\% assumed experimental uncertainty.}}\n"
        latex_str += f"\\label{{tab:val_{medium_name}}}\n\\end{{table}}\n\n"

        # 3. Correlation Matrix Array (UPGRADED)
    if getattr(res, 'covar', None) is not None:
        latex_str += "\\subsection*{Parameter Correlation Matrix}\n"
        var_names = res.var_names
        num_vars = len(var_names)

        stdevs = np.sqrt(np.diag(res.covar))
        corr_matrix = res.covar / np.outer(stdevs, stdevs)

        latex_str += "\\begin{equation}\n"
        col_format = "c|" + "c" * num_vars
        latex_str += f"\\begin{{array}}{{{col_format}}}\n"
        
        # <--- Apply mapping to Matrix Header Row
        header_names = [latex_mapping.get(n, f"${n.replace('_', (chr(92)+'_'))}$") for n in var_names]
        latex_str += " & " + " & ".join(header_names) + " \\\\\n\\hline\n"

        for i, name_row in enumerate(var_names):
            # <--- Apply mapping to Matrix First Column
            row_name = latex_mapping.get(name_row, f"${name_row.replace('_', (chr(92)+'_'))}$")
            row_str = f"{row_name}"
            
            for j in range(num_vars):
                if i == j:
                    row_str += " & \\mathbf{1}" 
                else:
                    row_str += f" & {corr_matrix[i, j]:.4f}"
            latex_str += row_str + " \\\\\n"

        latex_str += "\\end{array}\n"
        latex_str += "\\end{equation}\n\n"
        latex_str += "The dimensionless parameter correlation matrix. Values approaching $\\pm 1$ indicate strong linear dependence.\n\n"

    # 4. Figure Linking
    latex_str += "\\subsection*{Parameter Correlations}\n"
    latex_str += "\\begin{figure}[htbp]\n"
    latex_str += "    \\centering\n"
    latex_str += f"    \\includegraphics[width=0.9\\textwidth]{{{medium_name}_publication_corner.pdf}}\n"
    latex_str += f"    \\caption{{Corner plot showing 1D marginal distributions and 2D parameter correlations for {clean_name}. Estimated using MCMC. The true/snapped parameter estimates are marked with solid lines.}}\n"
    latex_str += f"    \\label{{fig:corner_{medium_name}}}\n\\end{{figure}}\n"

    out_path = Path(output_dir) / f"{medium_name}_fit_summary.tex"
    with open(out_path, "w") as f:
        f.write(latex_str)
    print(f"📝 LaTeX summary saved to: {out_path}")
# =============================================================================
# 5. CORE FITTING ENGINE
# =============================================================================

def run_fit(medium_name, method='emcee', output_dir='.', trial_run=False, simultaneous=False, resume=False, rel_bound=2.0, given_params=None, is_crystal=False):
    print(f"\n{'='*60}\nProcessing {medium_name} | Method: {method} | Trial: {trial_run} | Sim: {simultaneous}\n{'='*60}")

    if method != 'emcee':
        raise ValueError("This optimized script only supports 'emcee' natively.")

    result_file = Path(output_dir) / f"{medium_name}_{method}_final_result.json"
    if os.path.exists(result_file) and resume:
        print(f"✅ Found completed JSON fit at {result_file}. Loading for plots...")
        res = load_result_from_json(result_file)
        generate_latex_summary(res, medium_name, output_dir)
        # return res

    # Load Data
    if simultaneous:
        dataNA, uncertaintyNA, dataQS, uncertaintyQS, dataVal_full = load_and_filter_data(medium_name, simultaneous=True)
    else:
        dataNA, uncertaintyNA, dataVal_full = load_and_filter_data(medium_name, simultaneous=False)
        dataQS, uncertaintyQS = None, None

    base_res_func = ret_residual_function(dataNA, uncertaintyNA, dataQS, uncertaintyQS, dt=4, dT=0.25, ret_electron_density=is_crystal)

    def safe_res_func(params, *args, **kwargs):
        res_array = np.asarray(base_res_func(params, *args, **kwargs))
        valid_mask = np.isfinite(res_array)
        SAFE_MAX = 1e100

        if np.any(valid_mask):
            max_valid = min(np.max(np.abs(res_array[valid_mask])), SAFE_MAX / 10)
            penalty = max_valid * 10
        else:
            penalty = 200.0
            
        cleaned_array = np.nan_to_num(res_array, nan=penalty, posinf=penalty, neginf=-penalty)
        return np.clip(cleaned_array, -SAFE_MAX, SAFE_MAX)

    # Base setup
    stored_params = given_params if given_params else get_parameters(medium_name)
    max_auto_loops = 5
    loop_count = 0
    is_first_launch = True

    # --- AUTO-CORRECTION MCMC LOOP ---
    while loop_count < max_auto_loops:
        loop_count += 1
        print(f"\n🌀 --- MCMC Auto-Correction Loop {loop_count}/{max_auto_loops} ---")
        
        params = setup_bounded_parameters(stored_params, relative_bound=rel_bound, is_crystal=is_crystal)
        if is_crystal and 'a0' not in stored_params.keys():
            stored_params['a0'] = stored_params['a0_per_au3'] * (stored_params['lattice_constant_au'] ** 3)
        var_names = sorted([name for name in params if params[name].vary])
        const_var_names = sorted([name for name in params if not params[name].vary])
        ndim = len(var_names)
        nwalkers = max(32, ndim * 4)

        def log_prob(theta):
            for i, name in enumerate(var_names):
                if theta[i] < params[name].min or theta[i] > params[name].max:
                    return -np.inf 
                params[name].value = theta[i]

            resid = safe_res_func(params)
            if np.any(np.abs(resid) >= 1e99):
                return -np.inf
            return -0.5 * np.sum(resid**2)

        backend_file = Path(output_dir) / f"{medium_name}_emcee_chain.h5"
        backend_file.parent.mkdir(parents=True, exist_ok=True)
        backend = emcee.backends.HDFBackend(str(backend_file))
        emcee_steps = 20 if trial_run else 3000

        # Only attempt to resume on the VERY FIRST loop launch
        if is_first_launch and backend_file.exists() and backend.iteration > 0 and backend.shape == (nwalkers, ndim):
            print(f"🔄 Resuming cleanly from iteration {backend.iteration}...")
            initial_state = backend.get_last_sample() # Explicitly load the state
            steps_to_run = max(0, emcee_steps - backend.iteration)
        else:
            if is_first_launch and backend_file.exists() and backend.iteration > 0:
                print(f"⚠️ Found existing backend with {backend.iteration} iterations but cannot resume due to shape mismatch.")
                print(f"⚠️ Old backend shape {backend.shape} does not match new shape {(nwalkers, ndim)}.")
                print("🗑️ Model parameters have changed. Resetting backend")
            print("🚀 Starting fresh emcee run...")
            backend.reset(nwalkers, ndim)
            initial_theta = np.array([params[n].value for n in var_names])
            initial_state = initial_theta + 1e-4 * np.random.randn(nwalkers, ndim)
            steps_to_run = emcee_steps

        is_first_launch = False # Prevent resuming on subsequent automated loops

        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, backend=backend)

        if steps_to_run > 0:
            for _ in tqdm(sampler.sample(initial_state, iterations=steps_to_run), 
                          total=steps_to_run, desc="emcee sampling"):
                pass 

        print("\n🔍 Evaluating MCMC Convergence & Drift...")
        try:
            tau = sampler.get_autocorr_time()
            burnin = int(2 * np.max(tau))
            thin = int(0.5 * np.min(tau))
        except emcee.autocorr.AutocorrError:
            burnin = 10 if trial_run else 500
            thin = 1 if trial_run else 10

        total_stored_steps = sampler.get_chain().shape[0]
        if burnin >= total_stored_steps:
            burnin = total_stored_steps // 2
        if thin > (total_stored_steps - burnin):
            thin = 1

        thinned_3d_chain = sampler.get_chain(discard=burnin, thin=thin)
        flat_samples = sampler.get_chain(discard=burnin, thin=thin, flat=True)
        lnprob = sampler.get_log_prob(discard=burnin, thin=thin, flat=True)

        if len(flat_samples) == 0:
            raise ValueError("flat_samples is empty! MCMC chain did not generate valid steps.")

        # --- EVALUATE BOUNDS & SNAP TO CLEAN VALUES ---
        all_within = True
        next_stored_params = stored_params.copy()
        rebuilt_params = lmfit.Parameters()

        print("\n--- Drift Analysis & Snapping ---")
        for i, name in enumerate(var_names):
            p = params[name]
            mcmc_val = np.median(flat_samples[:, i])
            mcmc_err = np.std(flat_samples[:, i])
            init_val = stored_params[name]
            
            clean_val = get_cleanest_value(mcmc_val, mcmc_err, init_val)
            
            if clean_val == init_val:
                print(f"  ✅ [STABLE] {name}: Kept Initial Value {init_val:.4g}")
            else:
                print(f"  ⚠️ [DRIFT]  {name}: {init_val:.4g} drifted. Snapping to cleanest robust value: {clean_val}")
                all_within = False
            
            # Prepare the next loop's starting parameters
            next_stored_params[name] = clean_val
            
            # Package the results with the SNAPPED/CLEAN values as the reported truth
            rebuilt_params.add(name, value=clean_val, vary=p.vary, min=p.min, max=p.max)
            rebuilt_params[name].stderr = mcmc_err
        for name in const_var_names:
            val = stored_params[name]
            print(f"  🔒 [CONSTANT] {name}: Fixed at {val:.4g}")
            rebuilt_params.add(name, value=val, vary=False)

        if all_within or loop_count == max_auto_loops:
            if loop_count == max_auto_loops and not all_within:
                print("\n🛑 Max auto-correction loops reached. Proceeding with current best values.")
            else:
                print("\n🎉 Convergence achieved. All initial values are mathematically justified by the posterior.")
            break # Exit the loop and report!
        else:
            print("\n🔄 Re-centering boundaries around new clean parameters and restarting...")
            stored_params = next_stored_params
            #rel_bound = 0.5 # Force the next run to sweep a 50% window around the new clean values

    # =========================================================================
    # PACKAGING & REPORTING (Runs after loop exits)
    # =========================================================================
    print("📦 Packaging final results...")
    res = MinimizerResult()
    res.method = 'emcee'
    res.params = rebuilt_params
    res.var_names = var_names
    res.chain = thinned_3d_chain 
    res.lnprob = lnprob
    res.ndata = len(dataNA)
    res.nvarys = len(var_names)
    res.nfev = sampler.iteration * nwalkers
    res.success = True
    res.errorbars = True

    best_resid = safe_res_func(rebuilt_params)
    res.chisqr = np.sum(best_resid**2)
    res.redchi = res.chisqr / (res.ndata - res.nvarys)
    res.covar = np.cov(flat_samples, rowvar=False)

    res.val_stats = {}
    if dataVal_full is not None:
        validation_sets = {
            "All_Validation": dataVal_full,
            "High_Intensity": dataVal_full[dataVal_full['intens'] >= 1e14],
            "Low_Intensity": dataVal_full[dataVal_full['intens'] < 1e14],
        }
        # For an electron-density (crystal) fit, split the out-of-sample set by
        # the FINAL electron density rather than by wavelength: when the band
        # gap / Ip is very low (e.g. Si) the wavelength split is uninformative.
        # Y is stored as electrons PER UNIT CELL, so convert to per nm^3 by
        # dividing by the unit-cell volume (lattice_constant_au in nm)^3.
        _stored = get_parameters(medium_name)
        _lat_au = _stored.get('lattice_constant_au') if isinstance(_stored, dict) else None
        if is_crystal and _lat_au:
            _NM_PER_AU = 0.0529177210903                       # Bohr radius in nm
            _V_cell_nm3 = (_lat_au * _NM_PER_AU) ** 3           # unit-cell volume, nm^3
            _ne_nm3 = dataVal_full['Y'] / _V_cell_nm3           # final n_e per nm^3
            validation_sets.update({
                "n_e_geq_10_per_nm3":      dataVal_full[_ne_nm3 > 10],
                "n_e_1e-5_to_10_per_nm3":  dataVal_full[(_ne_nm3 >= 1e-5) & (_ne_nm3 <= 10)],
                "n_e_l_1e-5_per_nm3":      dataVal_full[_ne_nm3 < 1e-5],
            })
        else:
            validation_sets.update({
                "Wavelength_leq800nm": dataVal_full[dataVal_full['wavel'] <= 800],
                "Wavelength_g800nm": dataVal_full[dataVal_full['wavel'] > 800],
            })

        print(f"\n📊 Validation Subset Results:")
        for subset_name, df_subset in validation_sets.items():
            if len(df_subset) == 0: continue
            
            uncert_subset = 5e-2 * df_subset['Y'].to_numpy()
            val_res_func = ret_residual_function(
                df_subset, uncert_subset, None, None, 
                dt=4, dT=0.25, ret_electron_density=is_crystal
            )
            
            val_resid = np.asarray(val_res_func(rebuilt_params))
            v_chisqr = np.sum(val_resid**2)
            v_redchi = v_chisqr / len(df_subset)
            v_rmse = np.sqrt(np.mean((val_resid * uncert_subset)**2))
            
            res.val_stats[subset_name] = {
                "N": len(df_subset), "chisqr": float(v_chisqr), 
                "redchi": float(v_redchi), "rmse": float(v_rmse)
            }
            print(f"   [{subset_name}] N: {len(df_subset)} | Red-Chi: {v_redchi:.3f} | RMSE: {v_rmse:.3e}")

    # Pass the final clean values to the corner plot as "Truths"
    final_truths = [res.params[name].value for name in var_names]
    generate_publication_corner(flat_samples, var_names, output_dir, medium_name, truths=final_truths)
    generate_trace_plot(sampler, var_names, output_dir, medium_name)

    print("\n" + lmfit.fit_report(res))
    
    save_result_to_json(res, result_file)
    generate_latex_summary(res, medium_name, output_dir)

    return res

if __name__ == "__main__":
    target_medium = "SiO2_ulmic"
    target_medium = "Si_TBmBJ"
    output_directory = f"/home/manoram/Synchronised/PhDThesis/goodness_of_fit/{target_medium}"
    os.makedirs(output_directory, exist_ok=True)
    simultaneous = False
    trial_run = False 
    
    result = run_fit(
        target_medium, 
        method='emcee', 
        output_dir=output_directory, 
        trial_run=trial_run, 
        simultaneous=simultaneous, 
        rel_bound=0.8, 
        given_params=get_parameters(target_medium), 
        is_crystal=True if "si" in target_medium.lower() or "diamond" in target_medium.lower() or "sio2" in target_medium.lower() else False
    )