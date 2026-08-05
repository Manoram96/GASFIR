Validation
==========

Fit one slice, test on everything else
--------------------------------------

A held-out :math:`\chi^2` answers "does this generalise" with one number, which is
rarely the question worth asking.  When a kernel is fitted on a single slice of a
dataset, what matters is *which direction* it fails in.

The scan fits one slice -- a 20 nm wavelength grid at one intensity, duration and
CEP -- and holds out **every other usable row**, which for hydrogen is 2257
pulses covering four independent extrapolation directions at once:

* wavelength: the interleaved 10 nm offsets
* duration: 1-cycle and 3-cycle pulses, never fitted
* intensity: ~60 other intensities
* CEP: the non-zero CEPs

Reading the result
------------------

Reduced :math:`\chi^2` is not a number anyone can act on.  Since ``sigma`` is a
fixed fraction of the target, the residual *is* the relative error, and

.. math::   \text{RMS relative error (\%)} = \sqrt{\chi^2_\nu}

which is reported directly.  For the hydrogen fit:

===========================  =============
stratum                      RMS error
===========================  =============
fit slice (in-sample)        **14.3 %**
interleaved 10 nm            13.5 %
at the fit intensity         17.7 %
all held out                 **33.7 %**
1-cycle                      39.7 %
3-cycle                      26.3 %
< 400 nm                     49.3 %
===========================  =============

Interpolation in wavelength is genuinely fine -- *better* than in-sample, at
13.5%.  Extrapolation is not, and every extrapolated stratum carries a
**positive** bias while the fit slice sits at :math:`-0.000`: the kernel
systematically over-predicts away from where it was fitted.  A consistent sign is
a systematic error, not scatter, which is why the reports show signed bias
alongside the magnitudes.

Duration and Keldysh regime, crossed
------------------------------------

A flat list of strata cannot show an interaction, so the report cross-tabulates:

.. code-block:: text

   RMS relative error (%)
     duration │    <1   1-5  5-10    >10 │   all
     ─────────┼──────────────────────────┼──────
     1-cycle  │  30.3  36.1  44.1  152.5 │  39.7
     2-cycle  │  35.6  28.4    --     -- │  30.9
     3-cycle  │  28.5  25.2    --     -- │  26.3
     ─────────┼──────────────────────────┼──────
     all      │  31.8  31.1  44.1  152.5 │  33.7

Empty cells stay ``--`` rather than becoming ``0``: the dataset never probed that
corner, and a zero printed there invites a conclusion the data cannot support.

Exclude what the model is not for
---------------------------------

.. important::

   The hydrogen table runs down to **50 nm**, where :math:`\omega` reaches 0.91
   a.u. against :math:`I_p = 0.5` -- one photon is more than enough to ionize.
   GASFIR describes an electron tunnelling through a field-suppressed barrier and
   recolliding.  Scoring it against direct single-photon absorption tests nothing.

``MIN_PHOTON_ORDER`` drops pulses needing :math:`I_p/\omega \leq 1` photons.  For
hydrogen that is 46 rows, and they were the entire ``gamma > 10`` band, reading
153% RMS error.  Removing them takes the held-out figure from 39.8% to 33.7%.

The photon-order stratum then makes the remaining near-threshold pulses visible
rather than buried in a Keldysh band:

=================  =====  ==========  ==========
photon order       N      RMS error   bias
=================  =====  ==========  ==========
1-2 photons          27    115.9 %     +0.90
2-4 photons         376     42.6 %     +0.21
> 4 photons        1854     28.6 %     +0.18
=================  =====  ==========  ==========

What comes out
--------------

``benchmarks/validation_<medium>/`` gets, per metric, a text table, a LaTeX
``tabular`` and a heatmap; plus ``corner.png``, ``trace.png``, the chain, and
``report_<medium>.tex``, which compiles to a standalone PDF carrying the parameter
table, the correlation matrix, both figures, the cross-tables and the caveats.

.. tip::

   Read the corner plot before the numbers.  On the hydrogen fit it overturned
   three separate conclusions I had drawn from 1-D scans: the degenerate direction
   involves ``a0``, ``a1``, ``a2`` and ``a4`` moving *together*, and a scan holding
   the others fixed cuts across the ridge rather than along it.
