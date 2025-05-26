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
    'tau': 3.4538586435213667,
    'e1': 2.021418071036015,
    'e2': 0.6307711596454734,
    't0': 6,
    't1': 0.5,
    't2': 1.6256603186480567,
    't3': 0,
    't4': 1,
    't5': 1,
    },
    'Hydrogen': {
        'E_g': 0.5,      # Ionization potential (a.u.)
        'tau': 1.0,      # Time constant for Gaussian smearing
        't0': 1.0,       # Normalization factor
        't1': 0.1,       # xi1 term multiplier
        't2': 0.1,       # xi2 term multiplier
        't3': 0.5,       # Denominator power
        't4': 1.0,       # xi1 power
        't5': 1.0,       # xi2 power
        'αPol': 0.0,     # Polarizability
        'e1': 1.0,       # Exponential decay for term1
        'e2': 1.0        # Exponential decay for term2
    },
    'Helium': {
        'E_g': 0.904,    # 24.59 eV
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 1.383,   # Static polarizability
        'e1': 1.0,
        'e2': 1.0
    },
    'Neon': {
        'E_g': 0.793,    # 21.56 eV
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 2.67,    # Static polarizability
        'e1': 1.0,
        'e2': 1.0
    },
    'Argon': {
        'E_g': 0.579,    # 15.76 eV
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 11.08,   # Static polarizability
        'e1': 1.0,
        'e2': 1.0
    },
    'Krypton': {
        'E_g': 0.515,    # 14.00 eV
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 16.74,   # Static polarizability
        'e1': 1.0,
        'e2': 1.0
    },
    'Xenon': {
        'E_g': 0.446,    # 12.13 eV
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 27.32,   # Static polarizability
        'e1': 1.0,
        'e2': 1.0
    },
    'Silicon': {
        'E_g': 0.165,    # 4.5 eV (indirect band gap)
        'tau': 1.0,
        't0': 1.0,
        't1': 0.1,
        't2': 0.1,
        't3': 0.5,
        't4': 1.0,
        't5': 1.0,
        'αPol': 37.3,    # Static polarizability
        'e1': 1.0,
        'e2': 1.0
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

def _save_parameters(parameters: Dict[str, Dict[str, float]]) -> None:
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
    required_params = {'E_g', 'tau', 't0', 't1', 't2', 't3', 't4', 't5', 'αPol', 'e1', 'e2'}
    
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
    _save_parameters(_PARAMETERS) 