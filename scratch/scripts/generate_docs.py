#!/usr/bin/env python3
"""
Script to automatically generate API documentation for GASFIR.

This script scans the source code and generates RST files for Sphinx documentation.
"""

import os
import sys
import inspect
import importlib
from pathlib import Path
from typing import List, Dict, Any

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

def get_module_info(module_name: str) -> Dict[str, Any]:
    """Extract information about a module."""
    try:
        module = importlib.import_module(module_name)
        info = {
            'name': module_name,
            'doc': module.__doc__ or '',
            'functions': [],
            'classes': [],
            'constants': [],
            'imports': []
        }
        
        for name, obj in inspect.getmembers(module):
            if inspect.isfunction(obj) and obj.__module__ == module_name:
                info['functions'].append({
                    'name': name,
                    'doc': obj.__doc__ or '',
                    'signature': str(inspect.signature(obj))
                })
            elif inspect.isclass(obj) and obj.__module__ == module_name:
                info['classes'].append({
                    'name': name,
                    'doc': obj.__doc__ or '',
                    'methods': []
                })
                # Get methods
                for method_name, method_obj in inspect.getmembers(obj):
                    if inspect.isfunction(method_obj) and method_obj.__module__ == module_name:
                        info['classes'][-1]['methods'].append({
                            'name': method_name,
                            'doc': method_obj.__doc__ or '',
                            'signature': str(inspect.signature(method_obj))
                        })
            elif not name.startswith('_'):
                # Constants or other attributes
                info['constants'].append({
                    'name': name,
                    'value': str(obj)[:100] + '...' if len(str(obj)) > 100 else str(obj)
                })
        
        return info
    except ImportError as e:
        print(f"Warning: Could not import {module_name}: {e}")
        return None

def generate_rst_content(module_info: Dict[str, Any]) -> str:
    """Generate RST content for a module."""
    if not module_info:
        return ""
    
    content = f"{module_info['name'].replace('.', ' ').title()}\n"
    content += "=" * len(module_info['name'].replace('.', ' ').title()) + "\n\n"
    
    if module_info['doc']:
        content += f"{module_info['doc']}\n\n"
    
    # Functions
    if module_info['functions']:
        content += "Functions\n"
        content += "---------\n\n"
        for func in module_info['functions']:
            content += f".. autofunction:: {module_info['name']}.{func['name']}\n\n"
    
    # Classes
    if module_info['classes']:
        content += "Classes\n"
        content += "-------\n\n"
        for cls in module_info['classes']:
            content += f".. autoclass:: {module_info['name']}.{cls['name']}\n"
            content += "   :members:\n"
            content += "   :undoc-members:\n"
            content += "   :show-inheritance:\n\n"
    
    # Constants
    if module_info['constants']:
        content += "Constants\n"
        content += "---------\n\n"
        for const in module_info['constants']:
            content += f".. data:: {module_info['name']}.{const['name']}\n\n"
            content += f"   {const['value']}\n\n"
    
    return content

def generate_api_docs():
    """Generate API documentation for all modules."""
    # Define the modules to document
    modules = [
        'gasfir',
        'gasfir.pulse',
        'gasfir.kernels',
        'gasfir.utils',
        'gasfir.fitting',
        'gasfir._parameter_store'
    ]
    
    # Create docs/api directory if it doesn't exist
    api_dir = Path(__file__).resolve().parents[2] / "docs" / "api"
    api_dir.mkdir(exist_ok=True)
    
    # Generate documentation for each module
    for module_name in modules:
        print(f"Generating documentation for {module_name}...")
        
        module_info = get_module_info(module_name)
        if module_info:
            # Generate RST content
            rst_content = generate_rst_content(module_info)
            
            # Write to file
            filename = module_name.replace('.', '_') + '.rst'
            filepath = api_dir / filename
            
            with open(filepath, 'w') as f:
                f.write(rst_content)
            
            print(f"Generated {filepath}")
        else:
            print(f"Failed to generate documentation for {module_name}")
    
    # Generate index file
    generate_api_index(api_dir, modules)

def generate_api_index(api_dir: Path, modules: List[str]):
    """Generate an index file for the API documentation."""
    content = "API Reference\n"
    content += "=============\n\n"
    content += "This section contains the complete API reference for GASFIR.\n\n"
    
    content += ".. toctree::\n"
    content += "   :maxdepth: 2\n"
    content += "   :caption: API Modules\n\n"
    
    for module_name in modules:
        filename = module_name.replace('.', '_') + '.rst'
        title = module_name.replace('.', ' ').title()
        content += f"   {module_name.replace('.', '_')} <{filename}>\n"
    
    content += "\n"
    
    # Write index file
    index_file = api_dir / "index.rst"
    with open(index_file, 'w') as f:
        f.write(content)
    
    print(f"Generated {index_file}")

def generate_examples():
    """Generate example documentation."""
    examples_dir = Path(__file__).resolve().parents[2] / "docs" / "examples"
    examples_dir.mkdir(exist_ok=True)
    
    # Basic usage example
    basic_content = """Basic Usage
==========

This section provides basic examples of how to use GASFIR.

Creating Laser Pulses
--------------------

.. code-block:: python

   from gasfir import create_pulse, CosNPulse, fwhmOC_to_fwhmAU
   
   # Create a simple pulse (FWHM in optical cycles)
   pulse = create_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30 optical cycles
   
   # Create CosNPulse directly (requires FWHM in atomic units)
   fwhm_oc = 30  # optical cycles
   fwhm_au = fwhmOC_to_fwhmAU(fwhm_oc, 800)  # Convert to atomic units
   cosn_pulse = CosNPulse(800, 1e14, 0, fwhm_au, N=8)

Calculating Ionization Probabilities
-----------------------------------

.. code-block:: python

   from gasfir import get_diabatic_ionization_probability, get_parameters
   
   # Get parameters for hydrogen
   params = get_parameters("Hydrogen_SFA")
   
   # Calculate ionization probability
   prob = get_diabatic_ionization_probability(laser_field=pulse, param_dict=params)
   print(f"Ionization probability: {prob:.6f}")

Rate Calculations
-----------------

.. code-block:: python

   from gasfir import get_diabatic_ionization_rate
   
   # Calculate ionization rate over time
   t_grid = pulse.get_tGrid_dt(dt=0.1)
   rates = get_diabatic_ionization_rate(t_grid=t_grid, laser_field=pulse, param_dict=params)
   
   # Plot results
   import matplotlib.pyplot as plt
   plt.plot(t_grid, rates)
   plt.xlabel('Time (a.u.)')
   plt.ylabel('Ionization Rate (a.u.)')
   plt.title('Ionization Rate vs Time')
   plt.show()
"""
    
    with open(examples_dir / "basic_usage.rst", 'w') as f:
        f.write(basic_content)
    
    print("Generated basic usage example")

def main():
    """Main function."""
    print("Generating GASFIR API documentation...")
    
    # Generate API documentation
    generate_api_docs()
    
    # Generate examples
    generate_examples()
    
    print("Documentation generation complete!")
    print("\nTo build the documentation:")
    print("cd docs")
    print("make html")

if __name__ == "__main__":
    main() 