Validation
==========

A fit reports :math:`\chi^2` on the pulses it was fitted to.  That number does
not say how well the parameters predict other pulses: other durations,
intensities, carrier-envelope phases (CEPs) or wavelengths.  To find out, fit a
small part of the data, predict the rest with the result, and compare.

Fit a part, predict the rest
----------------------------

Split the table into the pulses to fit and the pulses to hold out, and pass
the held-out ones to :func:`~gasfir.retrieval.fit` as ``validation``.  For the
hydrogen TDSE table:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from gasfir.datasets import load_yields
   from gasfir.retrieval import fit
   from gasfir.units import AtomicUnits

   table = pd.read_csv("H_TDSE.csv").dropna(subset=["Y"])

   # leave out pulses that need two photons or fewer (E_g / omega <= 2)
   omega = AtomicUnits.wavelength_nm_to_omega_au(table.wavel.to_numpy())
   table = table[0.5 / omega > 2]

   # fit 51 pulses: 200-1200 nm in 20 nm steps, 2 cycles, 8e13 W/cm^2, CEP 0
   in_fit = (np.isclose(table.wavel % 20, 0) & np.isclose(table.intens, 8e13)
             & (table.FWHM_OC == 2) & np.isclose(table.cep, 0))

   pulses, Y = load_yields(table[in_fit])
   held_out = load_yields(table[~in_fit])      # the other 2230 pulses

   result = fit(pulses, Y, "H_diabatic", validation=held_out)

``fit`` predicts every held-out pulse with the fitted parameters and prints the
error by group, the training pulses first as a baseline:

.. code-block:: text

     out-of-sample validation
       data subset                                     N  rel. RMSE
       Training data (baseline)                       51      21.0%
       All validation                               2230      24.5%
       gamma < 1 (I > 1.1e14 W/cm^2 at 800 nm)       692      23.3%
       gamma >= 1 (I <= 1.1e14 W/cm^2 at 800 nm)    1538      25.0%
       photon order < 4                              376      36.5%
       photon order >= 4                            1854      21.2%
       FWHM = 1 cycles                               880      21.7%
       FWHM = 2 cycles                               751      25.6%
       FWHM = 3 cycles                               599      26.7%

These numbers are for the published hydrogen set, computed from the
predictions stored with the thesis fit (``Data/withFit/tRecX_data_with_fit.csv``
in the source repository).  ``phases=""`` validates a published set this way
without refitting it.

``rel. RMSE`` is the root-mean-square relative error of the predictions,
:math:`|P - Y|/Y`.  Here 51 pulses at one intensity and duration predict the
other 2230 to within 24.5 %, close to the 21.0 % on the fitted pulses.

The groups split the held-out pulses by regime, which works for any medium:

* the Keldysh parameter :math:`\gamma = \omega\sqrt{2E_g}/E_0`, below 1
  (tunnelling) and above (multiphoton).  The bracket gives the intensity at
  which :math:`\gamma = 1` for 800 nm; at other wavelengths it scales as
  :math:`\lambda^{-2}`;
* the photon order :math:`E_g/\omega`, the number of photons needed to
  ionize, below and above 4;
* the pulse duration, when the pulses have several;
* for a solid, also the excited electron density (below :math:`10^{-3}`, from
  :math:`10^{-3}` to 10, and above 10 per nm³), which shows when the valence
  band is depleted.

For hydrogen the error hardly depends on :math:`\gamma` or the duration; it is
largest for pulses that need fewer than four photons (36.5 %).

The relative error of every pulse
---------------------------------

The fit also draws the relative error :math:`|P - Y|/Y` of every pulse, fitted
and held out, against wavelength and intensity, one panel per duration
(:func:`~gasfir.retrieval.generate_error_map`).  For the hydrogen fit above:

.. image:: ../_static/val_H_error_map.png
   :alt: Relative error of the hydrogen fit for 1-, 2- and 3-cycle pulses against wavelength and intensity; the 51 fitted pulses are marked at 0.8e14 W/cm2 in the 2-cycle panel
   :align: center

Each line is one intensity, coloured by the relative error and interpolated
between the pulses.  The black ticks are the fitted pulses.  The error stays
low far from them, at other durations and intensities; it is largest at the
shortest wavelengths, where only two to four photons are needed.

Other groups
------------

``result.val_predictions`` holds the held-out pulses, their data ``Y``, the
predictions ``P`` and the uncertainties ``sigma``.
:func:`~gasfir.retrieval.residual_metrics` gives the error of any subset, so
any other grouping is a short loop:

.. code-block:: python

   from gasfir.retrieval import pulse_table, residual_metrics

   v = result.val_predictions
   t = pulse_table(v["pulses"])          # wavelength, intensity, FWHM, CEP
   r = (v["P"] - v["Y"]) / v["sigma"]

   for name, mask in [
       ("CEP = 0", np.isclose(t.cep, 0)),
       ("CEP != 0", ~np.isclose(t.cep, 0)),
       ("< 400 nm", t.wavel < 400),
   ]:
       m = residual_metrics(r[mask], v["sigma"][mask], v["Y"][mask])
       print(f"{name:10s} N={m['N']:5d}  RMS {m['rms_rel_pct']:.1f} %  "
             f"bias {m['bias_rel']:+.1f} %")

``residual_metrics`` also returns the median, the 90th percentile and the
largest relative error, the RMS of the worst 10 and 20 % of the pulses, and the
mean signed error (``bias_rel``), which is positive when the model predicts too
much.

Is the posterior well determined?
---------------------------------

The validation table says how well the fitted parameters predict new pulses.
The sampling phase of the fit (:doc:`fit_sampling`) answers a different
question: how well the data pin down each parameter, and which parameters
trade off against each other.  Two plots show this, and ``fit`` writes both.
The examples are from the argon (SAE) fit in the GASFIR thesis, with
:math:`E_g` fixed and :math:`a_0`–:math:`a_3` sampled.

The trace plot
~~~~~~~~~~~~~~

:func:`~gasfir.retrieval.generate_trace_plot` draws every walker against step
number, one panel per parameter:

.. image:: ../_static/val_Ar_trace.png
   :alt: Trace plot of the argon fit: the walkers for a0 to a3 over 3000 steps, starting in a tight bundle and spreading into a stationary band within about 200 steps
   :align: center

Check two things:

* **Burn-in.**  The walkers start in a tight bundle around the
  Levenberg–Marquardt optimum and spread out.  After that the band should stay
  at the same height and width.  Here that takes about 200 steps; the sampler
  discards the start before computing the posterior.
* **Mixing.**  Each walker should cross the whole band many times.  In
  :math:`a_3` they do, step after step.  In :math:`a_0`, :math:`a_1` and
  :math:`a_2` the walkers drift slowly, over hundreds of steps: these
  parameters are correlated (see the corner plot), so the sampler needs a
  longer chain to cover them.  The sampler estimates this from the
  autocorrelation time and extends the chain until it is 50 times longer.  A
  band that still drifts up or down at the end, or walkers stuck apart from
  the rest, means the chain has not converged: resume it
  (:ref:`resuming-a-chain`).

The corner plot
~~~~~~~~~~~~~~~

:func:`~gasfir.retrieval.generate_publication_corner` draws the posterior of
each parameter (the diagonal) and of each pair (below the diagonal), with the
adopted values and the correlation matrix beside it:

.. image:: ../_static/val_Ar_corner.png
   :alt: Corner plot of the argon fit for a0 to a3, with the adopted values and the correlation matrix; a0, a1 and a2 are strongly correlated, a3 is independent
   :align: center

How to read it:

* **The diagonal.**  Each histogram is the posterior of one parameter; the
  title gives the median and the 16th and 84th percentiles, and the dashed
  lines mark them.  A single peak well inside its box means the data determine
  the parameter.  A histogram cut off at one side means the parameter sits on
  its bound and the box, not the data, sets its value.  Two peaks mean two
  solutions fit equally well.
* **The pairs.**  The contours enclose 39, 86 and 99 % of the samples.  Round
  contours, as for :math:`a_3` with any other parameter, mean the two are
  determined independently.  A narrow tilted ellipse, as for :math:`a_0`,
  :math:`a_1` and :math:`a_2`, means the data fix a combination of them but
  not each one: raise one and the others compensate.  The error bar of each
  alone is then much larger than the error on the combination, and the
  parameters should be quoted together, with their correlations.  A curved
  ridge (a banana) means the error bars from the local fit
  (:doc:`fit_local`), which assume an ellipse, are wrong; use the posterior
  percentiles instead.
* **The red lines.**  They mark the adopted values.  They should sit inside
  the darkest contour.  If they do not, the best fit and the bulk of the
  posterior disagree, usually because the posterior is skewed or has more
  than one peak.
* **The correlation matrix.**  Values near :math:`\pm 1` are the tilted
  ellipses in numbers.  For argon, :math:`a_1` and :math:`a_2` have
  :math:`-0.99`: the data constrain a combination of the two.

For argon the fit is good: every parameter has a single peak inside its box,
the chain has converged, and the one strongly correlated group
(:math:`a_0`, :math:`a_1`, :math:`a_2`) is reported with its correlations in
the fit summary.  The published values (``Ar_SAE``: 16.4, 4.4, 2.8, 2.6) lie inside the
68 % intervals.

.. _fit-outputs:

What the fit writes
-------------------

At the end of a fit, :func:`~gasfir.retrieval.fit` writes to ``output_dir``
(by default a folder named after the medium) what GASFIR 1.x wrote, and what
Appendix C of the GASFIR thesis shows for each medium
(:func:`~gasfir.retrieval.write_fit_report`):

========================================  =====================================
file                                      content
========================================  =====================================
``<medium>_fit_summary.tex``              a LaTeX section: the parameters with
                                          their starting values and
                                          uncertainties, the validation table
                                          above, the correlation matrix, and
                                          the figures
``<medium>_publication_corner.pdf``       the posterior of every fitted
                                          parameter and pair, with the adopted
                                          values and the correlation matrix
                                          (after sampling)
``<medium>_trace.pdf``                    the walkers against step (after
                                          sampling)
``<medium>_error_map.pdf``                the figure above
``<medium>_result.json``                  the result, for
                                          :func:`~gasfir.retrieval.load_result`
``chain_<medium>.h5``                     the chain, for resuming
                                          (:doc:`fit_sampling`)
========================================  =====================================

``\input`` the summary into a document that loads ``booktabs``, ``graphicx``
and ``siunitx``.  ``report=False`` writes nothing.

In the fit driver
-----------------

``benchmarks/scan_retrieval.py``, in the source repository, runs the same
split for the bundled media.  ``load_scan()`` selects the fit slice (one
intensity, 2 cycles, CEP 0, a 20 nm wavelength grid) and returns everything
else as the held-out set, after dropping pulses with
:math:`E_g/\omega \le 2` (``MIN_PHOTON_ORDER``).  ``strata()`` lists the
groups it reports, as ``(name, mask)`` pairs, and each is scored with
``residual_metrics`` as in the loop above.  To validate the published set
without refitting:

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H --validate-published H_diabatic
