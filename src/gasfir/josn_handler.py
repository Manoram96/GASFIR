import json
from datetime import datetime

import numpy as np
import pandas as pd

try:
    import lmfit
    _HAS_LMFIT = True
except ImportError:
    lmfit = None  # type: ignore[assignment]
    _HAS_LMFIT = False

def save_fit_results(out_result, fit_dataframe, json_filename, pulse_config=None):
    """
    Saves fit results alongside a fully embedded slice of the Pandas DataFrame 
    used for the fit, ensuring 100% standalone reproducibility.
    """
    # 1. Parameter extraction
    best_values = {name: param.value for name, param in out_result.params.items()}
    uncertainties = {name: param.stderr for name, param in out_result.params.items()}
    params_verbose = json.loads(out_result.params.dumps())
    covar = out_result.covar.tolist() if getattr(out_result, 'covar', None) is not None else None

    # 2. Safely serialize the Pandas DataFrame
    # orient='list' creates a highly efficient dictionary: {"wavel": [800, 800...], "intens": [...]}
    # We dump it to a JSON string using pandas, then load it to a dict so it nests cleanly.
    df_dict = json.loads(fit_dataframe.to_json(orient='list'))

    # 3. Handle default pulse config
    if pulse_config is None:
        pulse_config = {"pulse_type": "CosN", "N": 8, "ellip_frac": 0}

    # 4. Compile the Master Archive
    master_data = {
        "metadata": {
            "date_run": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "optimization_method": getattr(out_result, 'method', 'unknown'),
            "data_points": len(fit_dataframe)
        },
        "pulse_reconstruction": pulse_config,
        "fit_data_slice": df_dict,             # <--- Embedded Pandas Data!
        "best_values": best_values,         
        "uncertainties": uncertainties,     
        "parameters_verbose": params_verbose, 
        "covariance_matrix": covar,
        "fit_statistics": {
            "success": getattr(out_result, 'success', False),
            "chisqr": getattr(out_result, 'chisqr', None),
            "redchi": getattr(out_result, 'redchi', None),
            "aic": getattr(out_result, 'aic', None),
            "bic": getattr(out_result, 'bic', None)
        }
    }

    # 5. Save to disk
    with open(json_filename, 'w') as f:
        json.dump(master_data, f, indent=4)
        
    print(f"Archival fit saved to {json_filename}. Includes {len(fit_dataframe)} embedded data points.")


def load_fit_results(json_filename):
    """
    Loads a self-contained fit JSON, perfectly reconstructing the lmfit.Parameters 
    object and the original Pandas DataFrame.
    """
    with open(json_filename, 'r') as f:
        data = json.load(f)

    # 1. Reconstruct the lmfit.Parameters object
    if not _HAS_LMFIT:
        raise ImportError(
            "lmfit is required to reconstruct fit results. "
            "Install it with:  pip install gasfir[retrieval]"
        )
    loaded_params = lmfit.Parameters()
    loaded_params.loads(json.dumps(data["parameters_verbose"]))

    # 2. Reconstruct the Pandas DataFrame
    # Because we saved it with orient='list', Pandas can build it instantly
    reconstructed_df = pd.DataFrame(data["fit_data_slice"])

    # 3. Reconstruct Covariance Matrix
    covar = data.get("covariance_matrix")
    if covar is not None:
        covar = np.array(covar)

    # Return everything neatly packaged
    return {
        "metadata": data.get("metadata"),
        "pulse_config": data.get("pulse_reconstruction"),
        "dataframe": reconstructed_df,            # <--- Ready for your pulse function
        "params": loaded_params,                  # <--- Ready for plotting
        "best_values": data.get("best_values"),
        "uncertainties": data.get("uncertainties"),
        "fit_statistics": data.get("fit_statistics"),
        "covariance_matrix": covar
    }