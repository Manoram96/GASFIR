Fitting
=======

:mod:`gasfir.retrieval` fits a parameter set to measured or simulated
ionization yields.  The quick start below is a complete fit; the sections after
it explain how the fit works and which settings matter.  :doc:`validation`
tests a fitted set on held-out data.

Quick start
-----------

The input
~~~~~~~~~

A fit needs two things:

* ``pulses``: one pulse object per data point.  Any pulse class works:
  :func:`~gasfir.pulses.create_pulse`, flat-top and sinc pulses, sums of
  pulses, elliptical pulses, or a :class:`~gasfir.pulses.DataPulse` for a
  measured or simulated waveform (:doc:`pulses`).
* ``Y``: the yield of each pulse.  For an atom it is the ionization
  probability.  For a solid it is the excited electron density per atom,
  :math:`n_e = \int \Gamma\,\mathrm{d}t`, not per cell or per volume.

Optionally, ``sigma`` gives the absolute uncertainty of each yield.  Without
it, every yield gets 1 % of its value (``relative_sigma``).

For pulses described by a table, :func:`~gasfir.datasets.load_yields` builds
``pulses`` and ``Y`` from a DataFrame or CSV file with one row per pulse:

==============  ==============================================================
column          meaning
==============  ==============================================================
``wavel``       central wavelength (nm)
``intens``      peak intensity (W/cm²)
``cep``         carrier-envelope phase (rad)
``FWHM_OC``     intensity FWHM in optical cycles (or ``fwhmau``, in a.u.)
``shape``       optional envelope of the vector potential: ``cos8`` (default),
                ``cos4``, ... (``cosN`` is read as :math:`\cos^N`)
``Y``           the yield; rows without one are skipped
==============  ==============================================================

Three steps
~~~~~~~~~~~

.. code-block:: python

   from gasfir.datasets import load_yields
   from gasfir.retrieval import fit

   pulses, Y = load_yields("yields.csv")    # 1. the data
   result = fit(pulses, Y, "H_diabatic")    # 2. the fit

Step 1, :func:`~gasfir.datasets.load_yields`, reads the table described above.
Step 2, :func:`~gasfir.retrieval.fit`, takes the pulses, their yields and the
name of the medium.  The name is what lets ``fit`` run without further input,
because the fit needs three things about the medium that the yields alone do
not give:

* **starting values** for the kernel parameters;
* **the ionization potential or band gap** ``E_g``, which is held fixed for an
  atom and only adjusted near its starting value for a solid;
* **whether the medium is an atom or a solid.**  A solid has a
  :class:`~gasfir.normalization.Cell`, and its yields are fitted as the
  electron density :math:`n_e` per atom instead of the probability.

``fit`` looks the name up in this order:

1. **A published set** (:ref:`published-parameter-sets`), such as
   ``"H_diabatic"`` here: the fit starts from its values and takes its
   ``E_g`` and cell.  Use this to refit a known medium to new data.
2. **An element** in the NIST table, such as ``"Kr"``: ``E_g`` is its first
   ionization potential, and the starting values are generic ones
   (:func:`~gasfir.retrieval.cold_start_params`).
3. **Any other name**, such as ``"Si_new"``: a new medium, for which you pass
   ``E_g=`` and, for a solid, ``cell=``.  The name then only labels the output
   files.

Every argument is listed in the API reference of
:func:`~gasfir.retrieval.fit`.

The third step is reading the result:

.. code-block:: python

   print(result.chisqr, result.redchi)
   for k in result.var_names:
       p = result.params[k]
       print(f"{k:10s} {p.value:12.6g} +/- {p.stderr:.4g}")

   # the correlations matter more than the widths
   import numpy as np
   sd = np.sqrt(np.diag(result.covar))
   print(result.covar / np.outer(sd, sd))

.. warning::

   A narrow error bar on a strongly correlated parameter describes a *valley*, not
   a point.  Check the correlation matrix before quoting any single value, and
   prefer the corner plot: it shows the degenerate directions directly, which a
   1-D scan holding the others fixed cannot.

Besides what the medium name gives, :func:`~gasfir.retrieval.fit`:

* splits the pulses into groups of similar duration, each with its own grid,
  so short pulses are not evaluated on the grid of the longest;
* searches each parameter within :data:`~gasfir.retrieval.FIT_BOUNDS`: ``a0``
  per atom in (0.1, 10⁴), ``a1`` in (10⁻⁶, 100), ``a2`` and ``a3`` in
  (−5, 20), ``a4`` in (−1.5, 5);
* holds ``E_g`` and ``a4`` fixed for an atom.  For a solid it holds ``a4``
  fixed, fits ``E_g`` within 3 eV of the starting gap, and fits the
  electron density instead of the probability;
* runs the three phases described below: a global search, a least-squares
  fit, and sampling for the error bars.

Changing the defaults
~~~~~~~~~~~~~~~~~~~~~

The defaults are made for refitting a published medium to data like the data
it was fitted to.  For anything else, check four of them:

* **Starting values.**  A published set starts from its own values.  A new
  medium starts from generic ones: ``a0 = 10`` per atom for an atom and 3 for
  a solid, ``a1 = 4``, ``a2 = 2``, ``a3 = a4 = 0``, and ``m_eff = 1``,
  ``alpha_pol = 0``.  For a solid, ``m_eff = 1`` is rarely right: give the
  medium's reduced effective mass in ``start``, or a box in ``bounds`` to fit
  it.  The global search starts from several points across the boxes, so the
  other starting values matter less, but a start close to the answer still
  saves restarts.
* **Boxes.**  :data:`~gasfir.retrieval.FIT_BOUNDS` is wide enough for most
  published sets, but not all: the quasi-static alkali sets have
  ``a4 ≈ −2.8`` and ``SiO2_Ulmic`` has ``a3 = −5.68``, both below the default
  floors.  A starting value outside its box is moved inside, with a warning.
  Narrow a box when the physics limits a parameter, and widen it when the fit
  ends on an edge, since a value on an edge is set by the box and not by the
  data.  The floors of ``a1``, ``a3`` and ``a4`` are numerical limits of the
  kernel (:doc:`fit_global`); go below them only with care.
* **Fixed parameters.**  For an atom ``E_g`` is the ionization potential,
  known from experiment, so it is fixed.  ``a4`` is fixed because it is
  nearly degenerate with ``a0``: on a narrow range of pulses both change the
  yield in almost the same way.  Free it when the data span a wide range of
  intensities and durations.  ``fixed=`` replaces the default list, so
  repeat the defaults you want to keep.
* **Uncertainties.**  Without ``sigma`` every yield counts with a 1 %
  uncertainty, so all yields weigh equally on a relative scale, from 10⁻⁸
  to 10⁻¹.  If your data have known errors, pass them: they set the weights
  and the error bars.

The settings of the three phases (restarts, chain length, checkpoints) are in
:class:`~gasfir.retrieval.RetrievalConfig`, passed as ``config=``.

A new medium
^^^^^^^^^^^^

A new solid, ``new_material``, has none of these defaults: no published set,
no NIST entry.  Everything ``fit`` would look up has to be given:

.. code-block:: python

   import numpy as np
   from gasfir import create_pulse, probability_from_pulse
   from gasfir.datasets import load_yields
   from gasfir.normalization import Cell
   from gasfir.parameter_sets import ParameterSet
   from gasfir.retrieval import RetrievalConfig, fit
   from gasfir.units import AtomicUnits

   # TDDFT results: electron density per atom for each pulse
   pulses, Y = load_yields("new_material.csv")

   # what the name cannot supply
   cell = Cell.cubic(10.3, 8, name="new_material")   # edge (bohr), atoms per cell
   E_g = AtomicUnits.eV_to_au(9.4)                   # band gap at Gamma

   result = fit(
       pulses, Y, "new_material",
       E_g=E_g,
       cell=cell,                     # makes it a solid: Y is n_e per atom
       start={"a0": 2.0,              # per atom
              "m_eff": 0.24},         # reduced effective mass
       fixed=["a4"],                  # E_g is fitted, in a 3 eV window
       bounds={"a0": (0.01, 100.0),   # narrower than the default box
               "a3": (-10.0, 20.0)},  # lower floor than the default
       sigma=0.02 * Y,                # 2 % TDDFT convergence error
       config=RetrievalConfig(cma_restarts=8,
                              output_dir="fit_new_material",
                              verbose=True),
   )

``output_dir`` keeps the least-squares optimum and the chain on disk, so a
long run can be resumed (:doc:`fit_sampling`).  The name ``"new_material"``
only labels these files.

To use the result like a published set, wrap its values in a
:class:`~gasfir.parameter_sets.ParameterSet` with the cell.  The functions that
take a set name take this object too:

.. code-block:: python

   values = {k: p.value for k, p in result.params.items()}
   new_material = ParameterSet(values, cell=cell, note="fit to my TDDFT data")

   n_e = probability_from_pulse(create_pulse(800.0, 1e14, 0.0, 2.0), new_material)

Other changes
^^^^^^^^^^^^^

.. code-block:: python

   # A new atom: E_g from the NIST table
   result = fit(pulses, Y, "Kr")

   # Refit a published set with a4 free as well: fixed= replaces the
   # default list ["E_g", "a4"]
   result = fit(pulses, Y, "H_diabatic", fixed=["E_g"])

   # ... or only run the global search and the least-squares fit, without
   # sampling: faster, with error bars from the curvature at the optimum
   result = fit(pulses, Y, "H_diabatic", phases="global,local")

.. note::

   ``a0`` is searched on a linear scale in its box.  ``log_a0=True`` searches
   :math:`\log_{10} a_0` instead, which treats every decade of the box alike
   and gives a log-uniform prior in the sampling; the result still reports
   ``a0``.  Which of the two converges better has not been benchmarked.

How the fit works
-----------------

:func:`~gasfir.retrieval.fit` builds a residual, (model − Y)/σ for every pulse,
and a :class:`~gasfir.retrieval.Parameters` object from the defaults, and passes
them to :func:`~gasfir.retrieval.retrieve`.  ``retrieve`` minimizes
:math:`\chi^2`, the sum of the squared residuals, in up to three phases,
chosen with ``phases=``:

1. :doc:`fit_global`: CMA-ES, a derivative-free search over the boxes,
   restarted from several starting points.  It finds the basin of the best
   minimum, not a precise value.
2. :doc:`fit_local`: Levenberg--Marquardt from the best point of the global
   search.  It finds the minimum of that basin, and its curvature gives first
   error bars.
3. :doc:`fit_sampling`: Markov-chain Monte Carlo around the minimum.  It gives
   the error bars and correlations; after it, the reported values are
   posterior medians.

.. toctree::
   :maxdepth: 1

   fit_global
   fit_local
   fit_sampling

The result is a :class:`~gasfir.retrieval.RetrievalResult`.  Its main fields:

==========================  ===================================================
field                       content
==========================  ===================================================
``params``                  every parameter, with ``value`` and ``stderr``
``var_names``               the names of the fitted parameters
``chisqr``, ``redchi``      :math:`\chi^2` and :math:`\chi^2` per degree of
                            freedom at the reported values
``covar``                   covariance of the fitted parameters
``flat_samples``            the posterior samples (after sampling)
``timings``                 seconds spent in each phase
==========================  ===================================================

:func:`~gasfir.retrieval.save_result` and :func:`~gasfir.retrieval.load_result`
write it to JSON and read it back.

Fitting your own model
~~~~~~~~~~~~~~~~~~~~~~

:func:`~gasfir.retrieval.fit` fits yields.  To fit something else, such as a
TIPTOE or NPS signal or a modified model, call
:func:`~gasfir.retrieval.retrieve` with your own residual function and
parameters.  The residual takes a dict of parameter values and returns
(model − data)/σ:

.. code-block:: python

   import jax
   from gasfir import KernelParams
   from gasfir.retrieval import Parameters, RetrievalConfig, retrieve

   @jax.jit
   def residual(values):
       model = my_model(KernelParams(**values))       # your observable
       return (model - data) / sigma

   params = Parameters()
   params.add("E_g", 0.5, vary=False)
   params.add("a0", 6.5, min=0.1, max=1e4)
   params.add("a1", 3.5, min=1e-6, max=100.0)
   params.add("a2", 3.4, min=-5.0, max=20.0)

   result = retrieve(residual, params, RetrievalConfig(verbose=True))

Memory
~~~~~~

The fit evaluates as many pulses, CMA-ES candidates and walkers at once as fit
in the memory it detects.  On a cluster, check what it detects, and calibrate
the estimate before a long run: see :doc:`../examples/performance`.

The fit driver in the source repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``benchmarks/scan_retrieval.py``, in the source repository, runs the whole
pipeline on the bundled TDSE data and writes everything to
``benchmarks/validation_H/``: the corner plot, the walker traces, the chain,
the cross-tables in text and LaTeX, and a compilable report:

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H \
       --calibrate --cma-evals 600 \
       --phases global,local,mcmc --mcmc-steps 400 --val-buckets 32

   # re-score a stored fit against a changed held-out set, without refitting
   python benchmarks/scan_retrieval.py --medium H --validate-only
