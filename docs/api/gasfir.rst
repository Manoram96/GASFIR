GASFIR Package
==============

.. automodule:: gasfir
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

.. autofunction:: gasfir.get_diabatic_ionization_probability

.. autofunction:: gasfir.get_diabatic_ionization_rate

.. autofunction:: gasfir.get_probability_quasi_static_limit

.. autofunction:: gasfir.get_rate_quasi_static_limit

.. autofunction:: gasfir.get_quasi_static_rate_for_field

Pulse Creation
--------------

.. autofunction:: gasfir.create_pulse

.. autofunction:: gasfir.fwhmOC_to_fwhmAU

Parameter Management
-------------------

.. autofunction:: gasfir.get_parameters

Fitting Functions
-----------------

.. autofunction:: gasfir.residual_P

.. autofunction:: gasfir.residual_QS

.. autofunction:: gasfir.get_residuals_concat_QS_NA

Classes
-------

.. autoclass:: gasfir.Pulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.CosNPulse
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: gasfir.AtomicUnits
   :members:
   :undoc-members:
   :show-inheritance:

Constants
---------

.. data:: gasfir.__version__

   The version string of the GASFIR package.

Examples
--------

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability
   
   # Create a laser pulse (FWHM specified in optical cycles)
   laser = create_pulse(800, 1e14, 0, 30)  # 800nm, 1e14 W/cm2, CEP=0, 30 optical cycles
   
   # Get parameters for hydrogen
   params = get_parameters("Hydrogen_SFA")
   
   # Calculate ionization probability
   prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
   print(f"Ionization probability: {prob:.6f}")

Creating CosNPulse Directly
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from gasfir import CosNPulse, fwhmOC_to_fwhmAU, get_parameters, get_diabatic_ionization_probability
   
   # Convert optical cycles to atomic units for CosNPulse constructor
   fwhm_oc = 30  # optical cycles
   fwhm_au = fwhmOC_to_fwhmAU(fwhm_oc, 800)  # Convert to atomic units
   
   # Create CosNPulse directly (requires FWHM in atomic units)
   laser = CosNPulse(800, 1e14, 0, fwhm_au, N=8)
   
   # Calculate ionization probability
   params = get_parameters("Hydrogen_SFA")
   prob = get_diabatic_ionization_probability(laser_field=laser, param_dict=params)
   print(f"Ionization probability: {prob:.6f}")

Multiple Pulses
~~~~~~~~~~~~~~~

.. code-block:: python

   from gasfir import create_pulse, get_parameters, get_diabatic_ionization_probability
   
   # Create multiple laser pulses
   laser1 = create_pulse(800, 1e14, 0, 30)      # Main pulse
   laser2 = create_pulse(400, 5e13, np.pi/2, 20) # Second harmonic
   
   # Calculate ionization probability for each pulse
   params = get_parameters("Hydrogen_SFA")
   prob1 = get_diabatic_ionization_probability(laser_field=laser1, param_dict=params)
   prob2 = get_diabatic_ionization_probability(laser_field=laser2, param_dict=params)
   print(f"Main pulse ionization probability: {prob1:.6f}")
   print(f"Second harmonic ionization probability: {prob2:.6f}")

Rate Calculations
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from gasfir import create_pulse, get_parameters, get_diabatic_ionization_rate
   
   # Create laser pulse
   laser = create_pulse(800, 1e14, 0, 30)
   params = get_parameters("Hydrogen_SFA")
   
   # Calculate ionization rate over time
   t_grid = laser.get_tGrid_dt(dt=0.1)
   rates = get_diabatic_ionization_rate(t_grid=t_grid, laser_field=laser, param_dict=params)
   
   # Plot the results
   import matplotlib.pyplot as plt
   plt.plot(t_grid, rates)
   plt.xlabel('Time (a.u.)')
   plt.ylabel('Ionization Rate (a.u.)')
   plt.title('Ionization Rate vs Time')
   plt.show()

Quasi-Static Calculations
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from gasfir import create_pulse, get_parameters, get_probability_quasi_static_limit
   
   # Create laser pulse
   laser = create_pulse(800, 1e14, 0, 30)
   params = get_parameters("Hydrogen_SFA")
   
   # Calculate quasi-static probability
   qs_prob = get_probability_quasi_static_limit(laser_field=laser, param_dict=params)
   print(f"Quasi-static ionization probability: {qs_prob:.6f}")

Parameter Fitting
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from gasfir import create_pulse, get_parameters, residual_P
   from lmfit import minimize, Parameters
   
   # Create laser pulse
   laser = create_pulse(800, 1e14, 0, 30)
   
   # Experimental data (example)
   experimental_data = np.array([0.1, 0.2, 0.3, 0.4])
   weights = np.array([1.0, 1.0, 1.0, 1.0])
   
   # Initial parameters
   params = get_parameters("Hydrogen_SFA")
   
   # Fit parameters
   def objective(params_dict):
       return residual_P(params_dict, laser, experimental_data, weights)
   
   # Use lmfit to minimize residuals
   result = minimize(objective, params)
   print(f"Fitted parameters: {result.params}") 