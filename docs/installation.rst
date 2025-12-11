Installation
============

GASFIR can be installed using pip, conda, or from source. The package requires Python 3.8 or higher.

System Requirements
------------------

* **Python**: 3.8, 3.9, 3.10, 3.11, or 3.12
* **Operating System**: Linux, macOS, or Windows
* **Memory**: At least 4 GB RAM recommended for large calculations
* **Disk Space**: ~100 MB for the package and dependencies

Dependencies
-----------

GASFIR has the following core dependencies:

* **NumPy** (>=1.26.4): Numerical computing
* **SciPy** (>=1.15.3): Scientific computing
* **Numba** (>=0.61.2): Just-in-time compilation for performance
* **lmfit** (>=1.3.3): Parameter fitting
* **uncertainties** (>=3.2.3): Error propagation
* **asteval** (>=1.0.6): Safe evaluation of mathematical expressions

Installation Methods
-------------------

Using pip (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~

The easiest way to install GASFIR is using pip:

.. code-block:: bash

   pip install gasfir

For development installation with all optional dependencies:

.. code-block:: bash

   pip install gasfir[dev,docs]

Installing Development Versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To install the latest development version from TestPyPI (for testing new features):

.. code-block:: bash

   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ gasfir

Or use the provided script:

.. code-block:: bash

   python scripts/install_dev_version.py

Using conda
~~~~~~~~~~~

If you prefer using conda, you can install from conda-forge:

.. code-block:: bash

   conda install -c conda-forge gasfir

Or create a new environment:

.. code-block:: bash

   conda create -n gasfir python=3.11
   conda activate gasfir
   conda install -c conda-forge gasfir

From Source
~~~~~~~~~~~

To install from the latest development version:

.. code-block:: bash

   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir
   pip install -e .

For development with all dependencies:

.. code-block:: bash

   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir
   pip install -e ".[dev,docs]"

Verification
-----------

After installation, verify that GASFIR is working correctly:

.. code-block:: python

   import gasfir
   print(f"GASFIR version: {gasfir.__version__}")
   
   # Test basic functionality
   from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability
   
   laser = create_pulse(800, 1e14, 0, 30)
   params = get_parameters("Hydrogen_SFA")
   prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
   print(f"Test calculation successful: {prob:.6f}")

Troubleshooting
--------------

Common Issues
~~~~~~~~~~~~~

**Import Error: No module named 'numba'**
   This usually means Numba wasn't installed correctly. Try:
   
   .. code-block:: bash
   
      pip install --upgrade numba
      pip install --upgrade llvmlite

**Performance Issues**
   If calculations are slow, ensure Numba is working:
   
   .. code-block:: python
   
      import numba
      print(f"Numba version: {numba.__version__}")
      
      # Test Numba compilation
      from numba import jit
      @jit(nopython=True)
      def test_func(x):
          return x * 2
      
      result = test_func(5.0)
      print(f"Numba test: {result}")

**Memory Issues**
   For large calculations, you might need to increase memory limits:
   
   .. code-block:: python
   
      import numpy as np
      np.set_printoptions(threshold=10000)  # Increase print threshold

**Windows Issues**
   On Windows, you might need to install Visual C++ build tools:
   
   .. code-block:: bash
   
      # Install Visual Studio Build Tools
      # Then install the package
      pip install gasfir

**macOS Issues**
   On macOS, you might need to install Xcode command line tools:
   
   .. code-block:: bash
   
      xcode-select --install
      pip install gasfir

Getting Help
-----------

If you encounter issues during installation:

1. **Check the FAQ**: Common issues and solutions
2. **Search Issues**: Look for similar problems in the issue tracker
3. **Create an Issue**: Report new problems with detailed information
4. **Contact Support**: Email the maintainer for direct support

For development setup, see the :doc:`development/contributing` guide.

Environment Variables
--------------------

You can set the following environment variables to customize GASFIR behavior:

* **GASFIR_CACHE_DIR**: Directory for caching calculations (default: ~/.gasfir/cache)
* **GASFIR_NUM_THREADS**: Number of threads for parallel calculations (default: auto)
* **GASFIR_DEBUG**: Enable debug mode (default: False)

.. code-block:: bash

   export GASFIR_CACHE_DIR="/path/to/cache"
   export GASFIR_NUM_THREADS=4
   export GASFIR_DEBUG=True

Uninstallation
-------------

To uninstall GASFIR:

.. code-block:: bash

   pip uninstall gasfir

To remove all related files:

.. code-block:: bash

   pip uninstall gasfir
   rm -rf ~/.gasfir  # Remove cache directory 