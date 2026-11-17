Validation
==========

When a parameter set is fitted on a limited slice of laser conditions, a single
in-sample :math:`\chi^2` does not indicate how well the parameters transfer to
other pulse durations, intensities, carrier-envelope phases (CEPs), or
wavelengths.  :mod:`gasfir.retrieval` provides stratified out-of-sample
validation tools (:func:`~gasfir.retrieval.residual_metrics`,
:func:`~gasfir.retrieval.cross_tabulate`,
:func:`~gasfir.retrieval.format_cross_table`,
:func:`~gasfir.retrieval.format_validation_report`,
:func:`~gasfir.retrieval.generate_validation_heatmap`,
:func:`~gasfir.retrieval.generate_validation_latex`, and
:func:`~gasfir.retrieval.anova_oneway`) to break down prediction accuracy across
physical regimes.

Fit slice vs. held-out validation set
-------------------------------------

The validation workflow is illustrated below using the published hydrogen
parameter set ``H_diabatic`` evaluated against the full 3-D TDSE benchmark
table (``H_TDSE.csv``):

.. code-block:: bash

   python benchmarks/scan_retrieval.py --medium H --validate-published H_diabatic

This command partitions the physical multiphoton subset of the reference table
into:

1. **In-sample fit slice (51 pulses):** wavelengths from 200 to 1200 nm in
   20 nm steps (``200, 220, ..., 1200 nm``) at a fixed 2-cycle FWHM duration,
   peak intensity :math:`I = 8 \times 10^{13}\,\mathrm{W/cm^2}`, and
   :math:`\varphi = 0` (in-sample :math:`\chi^2_\nu = 492.93`, RMS relative
   error: **22.2%**).
2. **Held-out validation set (2,230 pulses):** all remaining multiphoton pulses
   in the TDSE dataset (:math:`E_g/\omega > 2`), spanning 1-, 2-, and 3-cycle
   durations, 36 peak intensities (:math:`3.1\times 10^{13}\text{--}1.6\times 10^{14}\,\mathrm{W/cm^2}`),
   wavelengths from 184 to 1200 nm, and 5 CEPs (overall held-out
   :math:`\chi^2_\nu = 614.34`, ratio :math:`1.25\times` relative to in-sample).

.. note::

   **Sub-two-photon threshold cutoff (** :math:`E_g/\omega > 2` **):** The raw
   hydrogen TDSE table extends down to 50 nm (:math:`E_g/\omega \approx 0.55`).
   Because GASFIR describes strong-field barrier and multiphoton ionization
   rather than direct single-photon or near-threshold sub-two-photon
   absorption, evaluating it on :math:`E_g/\omega \le 2` pulses is unphysical.
   All 73 pulses with :math:`E_g/\omega \le 2` (:math:`50\text{--}178\,\mathrm{nm}`
   in hydrogen) are therefore excluded upfront (``MIN_PHOTON_ORDER = 2.0``),
   restricting the benchmark to the physical multiphoton and tunneling regime
   (:math:`E_g/\omega \in [2.02, 13.17]`).

Error metrics
-------------

For each pulse :math:`i` with predicted ionization probability :math:`P_i` and
reference target :math:`Y_i`, :func:`~gasfir.retrieval.residual_metrics`
computes the signed percentage relative error

.. math::

   \varepsilon_i = 100\% \times \frac{P_i - Y_i}{Y_i},

and summarizes its distribution over any boolean subset (*stratum*) of pulses:

===============  =======================  ======================================================================
column           key in metric dict       definition
===============  =======================  ======================================================================
``N``            ``N``                    Number of held-out pulses in the stratum.
``RMS %``        ``rms_rel_pct``          Root-mean-square relative error
                                          :math:`\sqrt{\frac{1}{N}\sum_{i=1}^N \varepsilon_i^2}`.
``worst20%``     ``rms_rel_pct_worst20``  RMS relative error over the worst 20% of pulses in the stratum
                                          (measures tail outliers masked by the overall RMS).
``worst10%``     ``rms_rel_pct_worst10``  RMS relative error over the worst 10% of pulses in the stratum.
``med %``        ``median_abs_rel``       Median absolute relative error
                                          :math:`\mathrm{median}(|\varepsilon_i|)`.
``p90 %``        ``p90_abs_rel``          90th percentile of :math:`|\varepsilon_i|`.
``bias %``       ``bias_rel``             Mean signed relative error
                                          :math:`\frac{1}{N}\sum_{i=1}^N \varepsilon_i`
                                          (:math:`> 0` indicates systematic over-prediction,
                                          :math:`< 0` systematic under-prediction).
===============  =======================  ======================================================================

One-dimensional stratified summary
----------------------------------

Each row below slices the 2,230 held-out pulses along a single physical axis
(rows across different groups overlap because every grouping partitions the same
held-out pool):

======================================  ======  =========  ============  ============  =========  =========  ==========
stratum                                 ``N``   ``RMS %``  ``worst20%``  ``worst10%``  ``med %``  ``p90 %``  ``bias %``
======================================  ======  =========  ============  ============  =========  =========  ==========
**ALL held out**                        2230    24.8       44.9          53.4          16.9       38.6       +9.1
**Interleaved 10 nm (fit slice)**       50      18.6       33.3          39.3          10.6       27.8       -5.1
*By pulse duration*
1-cycle                                 880     22.3       40.1          47.5          15.3       36.4       +12.4
2-cycle                                 751     25.9       45.5          53.9          19.3       38.6       +9.4
3-cycle                                 599     26.8       49.8          59.9          16.2       39.9       +3.9
*By Keldysh parameter*
:math:`\gamma < 1` (tunneling)          692     23.7       39.2          43.3          18.9       37.2       +19.4
:math:`\gamma \ge 1` (multiphoton)      1538    25.3       47.3          57.2          16.0       39.5       +4.5
*By peak intensity*
:math:`I = I_{\mathrm{fit}}`            252     19.7       37.9          46.4          10.5       32.8       -3.7
:math:`I < 10^{14}\,\mathrm{W/cm^2}`    804     21.5       40.5          48.7          13.0       37.3       -4.0
:math:`I \ge 10^{14}\,\mathrm{W/cm^2}`  1426    26.5       46.8          55.7          19.4       38.8       +16.5
*By carrier-envelope phase*
:math:`\varphi = 0`                     2118    24.7       44.7          53.1          16.8       38.4       +8.8
:math:`\varphi \neq 0`                  112     26.8       48.7          56.1          19.0       46.8       +15.0
*By photon order* (:math:`E_g/\omega`)
2--4 photons                            376     37.1       67.4          80.9          25.2       57.2       +9.6
4--6 photons                            462     21.5       38.5          44.5          14.6       36.8       -4.9
:math:`> 6` photons                     1392    21.4       36.6          41.4          16.2       34.9       +13.7
*By wavelength*
:math:`< 400\,\mathrm{nm}`              439     36.2       65.0          78.0          25.6       54.5       +7.8
:math:`400\text{--}800\,\mathrm{nm}`    1013    21.3       37.7          43.4          15.1       35.9       +4.1
:math:`\ge 800\,\mathrm{nm}`            778     20.8       34.9          39.0          16.4       33.2       +16.4
======================================  ======  =========  ============  ============  =========  =========  ==========

Key takeaways from the marginal table:

* **Overall generalization (24.8% RMS):** Across all 2,230 held-out pulses,
  the held-out error stays close to the 51-pulse in-sample RMS (22.2%), with
  median error **16.9%** and no runaway outlier tail (``worst10%`` = **53.4%**).
* **In-slice wavelength interpolation:** The 50 intermediate wavelengths
  (``210, 230, ..., 1190 nm`` at the training intensity, duration, and CEP)
  achieve **18.6% RMS error**, confirming smooth interpolation between training
  points.
* **Uniform performance across durations and CEPs:** 1-, 2-, and 3-cycle pulses
  all hold **22.3--26.8% RMS** (with 1-cycle slightly outperforming longer
  pulses), and non-zero CEPs match zero-CEP accuracy (**26.8%** vs. **24.7%**).
* **Regime boundaries:** At photon orders :math:`> 4` (or wavelengths
  :math:`\ge 400\,\mathrm{nm}`), the RMS error stabilizes at **~21%**; error
  rises modestly to **37.1% RMS** in the lowest-order :math:`2\text{--}4`-photon
  UV band.

2-D cross-tabulation: duration vs. Keldysh regime
-------------------------------------------------

:func:`~gasfir.retrieval.cross_tabulate` breaks down each metric simultaneously
by pulse duration (rows) and Keldysh parameter :math:`\gamma = \omega\sqrt{2E_g}/E_0`
(columns), using edges ``(1.0, 2.0, 5.0)`` to resolve tunneling (:math:`\gamma < 1`),
intermediate non-adiabatic tunneling (:math:`1 \le \gamma < 2`), multiphoton
(:math:`2 \le \gamma < 5`), and deep multiphoton (:math:`\gamma \ge 5`):

============  ======================  ========================  ========================  =====================  ==========
duration      :math:`\gamma < 1`      :math:`1 \le \gamma < 2`  :math:`2 \le \gamma < 5`  :math:`\gamma \ge 5`   **all**
============  ======================  ========================  ========================  =====================  ==========
**1-cycle**   20.9% (*N* = 242)       17.6% (*N* = 400)         29.4% (*N* = 233)         31.1% (*N* = 5)        **22.3%**
**2-cycle**   27.1% (*N* = 246)       19.0% (*N* = 340)         34.9% (*N* = 165)         -- (*N* = 0)           **25.9%**
**3-cycle**   22.4% (*N* = 204)       20.1% (*N* = 270)         41.9% (*N* = 125)         -- (*N* = 0)           **26.8%**
**all**       **23.7%** (*N* = 692)   **18.8%** (*N* = 1010)    **34.5%** (*N* = 523)     **31.1%** (*N* = 5)    **24.8%**
============  ======================  ========================  ========================  =====================  ==========

Cells marked ``--`` contain no pulses in the reference dataset.  Notice that
every populated regime sits in the **17.6--41.9%** range, with peak accuracy in
the intermediate :math:`1 \le \gamma < 2` transition (**18.8% RMS**) and a
gradual negative bias (:math:`-12.2\%`) emerging only for multi-cycle pulses in
the :math:`2 \le \gamma < 5` multiphoton band.

.. image:: ../_static/val_H_rms_heatmap.png
   :alt: RMS relative error in percent, duration against Keldysh gamma, for the published hydrogen set on the held-out TDSE table
   :align: center

.. image:: ../_static/val_H_rms_worst10_heatmap.png
   :alt: RMS relative error of the worst 10 percent of pulses per cell
   :align: center

Testing for systematic bias across axes (one-way ANOVA)
-------------------------------------------------------

While ``RMS %`` measures overall error magnitude, ``bias %`` (mean signed
relative error) measures whether the model systematically over- or
under-predicts in a given regime.  :func:`~gasfir.retrieval.anova_oneway` runs a
one-way analysis of variance on the signed relative error :math:`\varepsilon_i`
across the non-overlapping bins of each physical coordinate, testing whether the
mean signed bias varies significantly across bins compared to the within-bin
scatter:

.. list-table::
   :header-rows: 1

   * - axis
     - per-bin mean signed bias (``bias %``)
     - :math:`F`-statistic
     - :math:`p`-value
   * - **Photon order**
     - 2--4: +9.6%, 4--6: -4.9%, :math:`>6`: +13.7%
     - :math:`F(2, 2227) = 125.8`
     - :math:`1.75 \times 10^{-52}`
   * - **Keldysh** :math:`\gamma`
     - :math:`<1`: +19.4%, :math:`1\text{--}2`: +5.7%, :math:`2\text{--}5`: +1.9%, :math:`\ge 5`: +28.4%
     - :math:`F(3, 2226) = 79.2`
     - :math:`1.06 \times 10^{-48}`
   * - **Wavelength**
     - :math:`<400\,\mathrm{nm}`: +7.8%, :math:`400\text{--}800\,\mathrm{nm}`: +4.1%, :math:`\ge 800\,\mathrm{nm}`: +16.4%
     - :math:`F(2, 2227) = 66.7`
     - :math:`7.68 \times 10^{-29}`
   * - **Duration**
     - 1-cycle: +12.4%, 2-cycle: +9.4%, 3-cycle: +3.9%
     - :math:`F(2, 2227) = 24.8`
     - :math:`2.14 \times 10^{-11}`

Because within-bin variances differ across regimes, the :math:`F`-statistic is
used as a relative ranking of which physical coordinates drive systematic bias
rather than an exact parametric test.  Photon order :math:`E_g/\omega` and
Keldysh :math:`\gamma` show the strongest systematic trend, reflecting the
positive :math:`+19.4\%` bias in deep tunneling (:math:`\gamma < 1`, long
wavelengths) vs. near-zero average bias in the intermediate multiphoton regime.

Programmatic usage and generated files
--------------------------------------

You can run the same stratified analysis on any custom residual vector in Python:

.. code-block:: python

   from gasfir.retrieval import (
       anova_oneway,
       cross_tabulate,
       format_anova,
       format_cross_table,
       generate_validation_heatmap,
       generate_validation_latex,
       residual_metrics,
   )

   # r = (model - target) / sigma on the held-out set
   overall = residual_metrics(r, sigma, target)

   xtab = cross_tabulate(
       r, sigma, target,
       row_groups=[("1-cycle", mask_1c), ("2-cycle", mask_2c)],
       col_groups=[("<1", gamma < 1.0), (">=1", gamma >= 1.0)],
       row_label="duration",
       col_label="Keldysh gamma",
   )
   print(format_cross_table(xtab, metric="rms_rel_pct"))
   generate_validation_heatmap(xtab, "val_rms_heatmap.png", metric="rms_rel_pct")
   generate_validation_latex(xtab, "val_rms_table.tex", metric="rms_rel_pct")

When run via ``benchmarks/scan_retrieval.py``, ``benchmarks/validation_<medium>/``
receives, for each metric (``N``, ``rms_rel_pct``, ``rms_rel_pct_worst20``,
``rms_rel_pct_worst10``, ``redchi``, ``median_abs_rel``, ``bias_rel``):

* an aligned text cross-table, a standalone LaTeX ``tabular`` (``cross_<metric>.tex``),
  and a heatmap (``cross_<metric>.png``);
* after a full fit with MCMC sampling, ``corner.png``, ``trace.png``, the
  checkpointed HDF5 chain ``chain_<medium>.h5``, and ``report_<medium>.tex`` (a
  standalone compilable LaTeX report combining the fitted parameters, covariance
  matrix, plots, and validation cross-tables).
