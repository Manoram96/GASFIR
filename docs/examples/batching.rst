Batching many pulses at once
============================

You can pass a list of arbitrary pulse objects (even mixing different pulse shapes)
directly to :func:`~gasfir.observables.ionization_rate_batch` and
:func:`~gasfir.observables.ionization_probability_batch`.  If you do not supply a
:class:`~gasfir.grids.Grid`, a shared grid covering all pulses in the list (with
``dT="auto"``, set by the shortest spectral wavelength in the batch and capped
at :data:`~gasfir.grids.DT_MAX`) is
created automatically:

.. code-block:: python

   from gasfir import (
       SincPulse,
       create_flattop_pulse,
       create_pulse,
       get_parameters,
       ionization_probability_batch,
       ionization_rate_batch,
       prepare_batch,
   )

   pulses = [
       create_pulse(800.0, 1e14, 0.0, 2.0),
       create_flattop_pulse(800.0, 5e13, 0.0, 1.0, 2.0),
       SincPulse(1e14, bandwidth_au=0.057, time_window_au=400.0),
   ]

   # Direct evaluation (shared grid built automatically):
   t, rates = ionization_rate_batch(pulses, "H_diabatic", return_time=True)
   P        = ionization_probability_batch(pulses, "H_diabatic")

When evaluating the same pulse list across many parameter sets (e.g. during an
optimisation or parameter sweep), precompute and stack the fields once with
:func:`~gasfir.observables.prepare_batch` (optionally passing an explicit ``grid``):

.. code-block:: python

   params = get_parameters("H_diabatic")
   fields_batch, grid = prepare_batch(pulses, dt=2.0, dT="auto")
   rates = ionization_rate_batch(fields_batch, grid, params, chunk_size="auto")
   P     = ionization_probability_batch(fields_batch, grid, params, chunk_size="auto")

For tabular measurement or TDSE datasets, :func:`~gasfir.datasets.build_dataset`
also accepts either a DataFrame (with columns ``wavel``, ``intens``, ``cep``,
``FWHM_OC``, ``Y``) or a list of arbitrary pulse objects:

.. code-block:: python

   from gasfir.datasets import build_dataset

   ds = build_dataset(table, dt=2.0, dT="auto")
   P  = ionization_probability_batch(ds.fields, ds.grid, params, chunk_size="auto")

``dT="auto"`` picks the excursion step from the pulses' own power spectrum, but
never coarser than :data:`~gasfir.grids.DT_MAX` (0.0625 a.u.), which keeps a small
``a1`` resolved.  At the default accuracy target the cap is the binding limit
for any wavelength above about 150 nm, so for optical and infrared pulses
``"auto"`` gives 0.0625.  ``chunk_size="auto"`` sizes the ``vmap`` batch from
the machine's available memory.  See
:doc:`../user_guide/retrieval` for full details.
