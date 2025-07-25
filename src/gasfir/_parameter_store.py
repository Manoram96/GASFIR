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