"""Internal module for managing persistent parameter storage.

This module handles loading and saving of parameter data. Not for end-user use.
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional, Union, List

# Get the package's data directory
_PACKAGE_DIR = Path(__file__).parent
_PARAMS_FILE = _PACKAGE_DIR / 'data' / 'parameters.json'

# Default parameters that are always available
_DEFAULT_PARAMETERS = {
    'hydrogen_SFA': {
    'E_g': 0.5,
    'αPol': 0,
    'a1': 3.4538586435213667,
    'a2': 2.021418071036015,
    'a3': 0.6307711596454734,
    'a0': 6,
    'a5': 0.5,
    'a6': 1.6256603186480567,
    'a4': 0,
    't4': 1,
    't5': 1,
    },
    'Hydrogen': {
        'E_g': 0.5,      # Ionization potential (a.u.)
        'a1': 26.40017944003932,      # Time constant for Gaussian smearing
        'a0': 73933.95485604955,       # Normalization factor
        'a5': 0.5,       # xi1 term multiplier
        'a6': -0.297048163524384,       # xi2 term multiplier
        'a4': 1.4011554367453924,       # Denominator power
        't4': 1.0,       # xi1 power
        't5': 1.0,       # xi2 power
        'αPol': 0.0,     # Polarizability
        'a2': 0.32292202282452787,       # Exponential decay for term1
        'a3': 0.544449985337883        # Exponential decay for term2
    },
    "SiO2_ulmic": {
        'E_g': 0.3191603593942995, 
        'αPol': 0.0, 
        'a1': 10.070953688792564, 
        'a2': 2.6941272580154525, 
        'a3': -0.6037314166858246, 
        'a0': 0.10371111901502238, 
        'a5': 1.1716903563252634, 
        'a6': -0.8498225526500995, 
        'a4': 1, 
        't4': 1.0, 
        't5': 1.0},
    "Si_ulmic": { # params_init_guess = {'E_g': 0.10753011308705679, 'αPol': 0.0, 'a1': 24.618478143815036, 'a2': 6.55016297876636, 'a3': 29.0, 'a0': 8.687395598217297, 'a5': 0.1185554779760751, 'a6': -5.0, 'a4': -0.017011532269928038, 't4': 2.941820343702289, 't5': 1.0}
        #redchi=2.6420520347562593, aic=22.891262328275356, bic=31.794979907237003
        'E_g': 0.10753011308705679, 
        'αPol': 0.0, 
        'a1': 24.618478143815036, 
        'a2': 6.55016297876636, 
        'a3': 29.0, 
        'a0': 8.687395598217297, 
        'a5': 0.1185554779760751, 
        'a6': -5.0, 
        'a4': -0.017011532269928038, 
        't4': 2.941820343702289, 
        't5': 1.0},
    "diamond_xc_PZ": {# {'E_g': 0.1921518739701816, 'αPol': 0.0, 'a1': 5.126917145318491, 'a2': 24.8640788141368, 'a3': 0, 'a0': 5.453261343993209, 'a5': 0.10000000000000006, 'a6': -20.18995468447647, 'a4': -0.5, 't4': 1.0, 't5': 1.2783772318634108}
                        # redchi=2.6505441237573866, aic=18.959089873119705, bic=23.207391079732965
        'E_g': 0.1921518739701816, 
        'αPol': 0.0, 
        'a1': 5.126917145318491, 
        'a2': 24.8640788141368, 
        'a3': 0, 
        'a0': 5.453261343993209, 
        'a5': 0.10000000000000006, 
        'a6': -20.18995468447647, 
        'a4': -0.5, 
        't4': 1.0, 
        't5': 1.2783772318634108
    },
    "diamond_xc_TBmBJ": { #{'E_g': 0.23642951324525252, 'αPol': 0.0, 'a1': 16.163326120134894, 'a2': 5.352571862708347, 'a3': 18.276840240698995, 'a0': 2.343439279521035, 'a5': 0.69124732275246, 'a6': 2.0, 'a4': -1.0557617141772226, 't4': 1.0, 't5': 1.0}
                          #redchi=8.725034554306196, aic=54.08227331638167, bic=63.901655396606515
        'E_g': 0.23642951324525252,
        'αPol': 0.0,
        'a1': 16.163326120134894,
        'a2': 5.352571862708347,
        'a3': 18.276840240698995,
        'a0': 2.343439279521035,
        'a5': 0.69124732275246,
        'a6': 2.0,
        'a4': -1.0557617141772226,
        't4': 1.0,
        't5': 1.0
    },
    'Helium' : {
                'E_g':   0.9039338,
                'αPol':  6.42600020,
                'a1':   4.25264081,
                'a2':    3.06822992,
                'a3':    0.77670133,
                'a0':    1.42987728,
                'a5':   -0.10872279 ,
                'a6':    0.46614097,
                'a4':   -0.52350800 ,
                't4':    1,
                't5':    1.
    }
}

def _ensure_data_dir():
    """Ensure the data directory exists."""
    data_dir = _PACKAGE_DIR / 'data'
    data_dir.mkdir(exist_ok=True)
    return data_dir

def _load_parameters() -> Dict[str, Dict[str, float]]:
    """Load parameters from file, falling back to defaults if file doesn't exist."""
    try:
        with open(_PARAMS_FILE, 'r') as f:
            stored_params = json.load(f)
        # Merge with defaults, stored params take precedence
        params = _DEFAULT_PARAMETERS.copy()
        params.update(stored_params)
        return params
    except (FileNotFoundError, json.JSONDecodeError):
        return _DEFAULT_PARAMETERS.copy()

def _save_parameters_to_file(parameters: Dict[str, Dict[str, float]]) -> None:
    """Save parameters to file.
    
    Only saves parameters that differ from defaults to keep the file clean.
    """
    _ensure_data_dir()
    
    # Only store parameters that differ from defaults
    custom_params = {}
    for medium, params in parameters.items():
        if medium not in _DEFAULT_PARAMETERS or params != _DEFAULT_PARAMETERS[medium]:
            custom_params[medium] = params
    
    with open(_PARAMS_FILE, 'w') as f:
        json.dump(custom_params, f, indent=4)

def _save_parameters(medium_name: str, parameters: Dict[str, float]) -> None:
    param_as_dict = {medium_name: parameters}
    _write_parameters(param_as_dict)

# Global parameters dictionary, initialized on module import
_PARAMETERS = _load_parameters()

def get_parameters(medium_name: Optional[str] = None) -> Union[Dict[str, float], List[str]]:
    """Get parameters for a specific medium or list available media."""
    if medium_name is None:
        return list(_PARAMETERS.keys())
    
    # Make key lookup case-insensitive
    for key in _PARAMETERS:
        if key.lower() == medium_name.lower():
            return _PARAMETERS[key].copy()
    available = list(_PARAMETERS.keys())
    raise ValueError(f"Unknown medium: {medium_name.lower()}. Available media are: {available}")

def _write_parameters(new_parameters: Dict[str, Dict[str, float]]) -> None:
    """Add new parameters to the store and save them to disk.
    
    This is an internal function not meant for end-user use.
    """
    required_params = {'E_g', 'a1', 'a0', 'a5', 'a6', 'a4', 't4', 't5', 'αPol', 'a2', 'a3'}
    
    for medium, params in new_parameters.items():
        # Check if all required parameters are present
        missing_params = required_params - set(params.keys())
        if missing_params:
            raise ValueError(
                f"Parameter dictionary for {medium} is missing required parameters: {missing_params}"
            )
        
        # Add or update parameters
        _PARAMETERS[medium] = params.copy()
    
    # Save to disk
    _save_parameters_to_file(_PARAMETERS) 