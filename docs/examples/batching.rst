Batching many pulses at once
============================

:func:`~gasfir.observables.ionization_rate_batch` and
:func:`~gasfir.observables.ionization_probability_batch` take a list of pulses,
which may mix pulse shapes.  Without a :class:`~gasfir.grids.Grid` they build
one shared grid that covers every pulse, with ``dT="auto"``
(:ref:`choosing-dt-and-dT`):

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

To evaluate the same pulses for many parameter sets, as in a fit or a
parameter scan, compute and stack the fields once with
:func:`~gasfir.observables.prepare_batch` (optionally passing your own
``grid``):

.. code-block:: python

   params = get_parameters("H_diabatic")
   fields_batch, grid = prepare_batch(pulses, dt=2.0, dT="auto")
   rates = ionization_rate_batch(fields_batch, grid, params, chunk_size="auto")
   P     = ionization_probability_batch(fields_batch, grid, params, chunk_size="auto")

``chunk_size="auto"`` sizes each ``vmap`` batch from the available memory.

A shared grid covers the longest pulse in the list, so a short pulse batched
with a long one is evaluated on the longer grid.  On a CPU, batching saves
little over calling the functions once per pulse; on a GPU, it is what keeps
the device busy (see the performance figures on :doc:`../index`).  For a table
of measured or simulated yields, :func:`~gasfir.datasets.load_yields`
reads the pulses from the table, and :func:`~gasfir.retrieval.fit` groups
them by duration and batches each group (:doc:`../user_guide/retrieval`).
