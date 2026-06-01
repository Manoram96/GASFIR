.. GASFIR documentation master file, created by
   sphinx-quickstart on Mon Jan 01 00:00:00 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to GASFIR's documentation!
==================================

**General Approximator for Strong-Field Ionization Rates**

GASFIR is the Python implementation of the ionization-rate retrieval framework
introduced in:

   | Agarwal, Scrinzi & Yakovlev,
   | *General approximator for strong-field ionization rates*,
   | **Physical Review A 113**, L021101 (2026).
   | DOI: `10.1103/vxgm-kdtt <https://doi.org/10.1103/vxgm-kdtt>`_

It addresses the long-standing problem of determining accurate, time-resolved
ionization rates for atoms in strong laser fields — a quantity fundamental to
attosecond science.  By fitting a five-parameter kernel to ionization
probabilities of few-cycle laser pulses it retrieves sub-optical-cycle
ionization dynamics within and beyond the strong-field approximation.

Three calculation methods are provided:

1. **GASFIR** — semi-analytic kernel (Eqs. 2, 3, 7 of the paper)
2. **Exact SFA** — full numerical saddle-point integration of the SFA kernel
3. **QS** — quasistatic (tunneling) limit; connects to ADK/PPT theory

.. image:: _static/logo.png
   :alt: GASFIR Logo
   :width: 200px
   :align: center

Quick Start
-----------

Install GASFIR:

.. code-block:: bash

   pip install gasfir

Basic usage:

.. code-block:: python

   from gasfir import create_pulse, get_diabatic_ionization_probability, get_parameters
   
   # Create a laser pulse
   laser = create_pulse(800, 1e14, 0, 6)  # 800 nm, 1e14 W/cm², CEP=0, 6 optical cycles
   
   # Get parameters for hydrogen
   params = get_parameters("Hydrogen_SFA")
   
   # Calculate ionization probability
   prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
   print(f"Ionization probability: {prob:.6f}")

Features
--------

* **Multiple Ionization Methods**: Support for GASFIR, exact SFA, and quasi-static calculations
* **Flexible Laser Field Modeling**: Create single or multiple laser pulses with various parameters
* **Pre-built Parameter Sets**: Ready-to-use parameters for common atoms and molecules
* **High Performance**: Optimized with Numba for fast calculations
* **Comprehensive Documentation**: Detailed API documentation and examples
* **Extensive Testing**: Thorough test suite with high coverage

Installation
------------

.. toctree::
   :maxdepth: 2
   :caption: Installation

   installation

User Guide
----------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   user_guide/getting_started
   user_guide/laser_fields
   user_guide/ionization_calculations
   user_guide/parameters
   user_guide/examples

API Reference
-------------

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/gasfir
   api/pulse
   api/kernels
   api/utils
   api/fitting
   api/parameter_store

Examples
--------

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/basic_usage
   examples/advanced_usage
   examples/parameter_fitting
   examples/performance_optimization

Development
-----------

.. toctree::
   :maxdepth: 2
   :caption: Development

   development/contributing
   development/testing
   development/releasing

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. toctree::
   :hidden:

   installation
   user_guide/getting_started
   user_guide/laser_fields
   user_guide/ionization_calculations
   user_guide/parameters
   user_guide/examples
   api/gasfir
   api/pulse
   api/kernels
   api/utils
   api/fitting
   api/parameter_store
   examples/basic_usage
   examples/advanced_usage
   examples/parameter_fitting
   examples/performance_optimization
   development/contributing
   development/testing
   development/releasing 