Pulses
======

The common case
---------------

:func:`~gasfir_jax.create_pulse` takes the four numbers an experiment quotes:

.. code-block:: python

   from gasfir_jax import create_pulse

   pulse = create_pulse(
       wavelength_nm=800.0,
       intensity_Wcm2=1e14,
       cep=0.0,              # radians
       fwhm_cycles=2.0,      # intensity FWHM, in optical cycles
   )
   t_min, t_max = pulse.time_interval()

The envelope is ``cos^N``, with ``N`` chosen so the intensity FWHM matches what
was asked for.  ``time_interval()`` returns the window outside which the field
has decayed, which is what a :class:`~gasfir_jax.Grid` needs.

Polarization
------------

``n_pol`` selects the geometry, and it is *static*: ``n_pol=1`` compiles to scalar
code with no vector machinery at all.

===========  ==================================================================
``n_pol=1``  linear.  One field component.
``n_pol=2``  in-plane.  Elliptical and circular polarization.
``n_pol=3``  full 3-D.
===========  ==================================================================

.. code-block:: python

   circular = create_pulse(800.0, 1e14, 0.0, 2.0, n_pol=2, ellipticity=1.0)

Legacy kept linear and circular in two separate source files, which had drifted:
they disagreed about where ``a5``/``a6`` apply on the off-diagonal terms, and
about the Stark term's scaling in ``T``.  Both are one code path here, and both
disagreements are adjudicated in :doc:`../divergences`.

Two-colour and arbitrary fields
-------------------------------

:class:`~gasfir_jax.SumOfPulses` adds pulses coherently, with a delay:

.. code-block:: python

   from gasfir_jax import SumOfPulses, create_pulse

   fundamental = create_pulse(800.0, 1e14, 0.0, 4.0)
   second      = create_pulse(400.0, 1e13, 0.0, 4.0)
   two_colour  = SumOfPulses([fundamental, second], delays=[0.0, 10.0])

``DataPulse`` takes a measured or externally computed field instead, sampled on
an arbitrary time grid, and interpolates it with cubic Hermite splines so the
field and its integrals stay differentiable.

.. note::

   A two-colour field needs a finer ``dT`` than its fundamental alone, and the
   spectral selection handles this correctly where a carrier-wavelength rule
   would not: ``dT_for_pulses`` looks at the p90 point of the cumulative power
   spectrum, so the 400 nm component pulls the step down as it must.

Choosing dt and dT
------------------

``dt`` spaces the ionization moments; ``dT`` spaces the excursion times, and
**``dt`` must be an integer multiple of ``dT``**.  That is not a convenience: the
kernel gathers field samples by integer offset from each ionization moment, so a
non-integer ratio has no meaning.

Let the spectrum choose ``dT``:

.. code-block:: python

   from gasfir_jax.grids import dT_for_pulses

   dT = dT_for_pulses([pulse], dt=2.0, target=1e-3)

The required step scales as :math:`\lambda^{0.409}` over 200-1200 nm -- measured,
not assumed -- so a single value pinned for a wavelength scan is either wasteful
at the red end or inaccurate at the blue end.

.. warning::

   ``dT`` also has to resolve ``a1``.  The ``term0`` factor peaks at ``T = 0``
   with half-width ``a1``, so once ``a1 < dT`` the peak falls between grid points
   and :math:`\chi^2` becomes a property of the grid rather than of ``a1``:
   measured, an identical 2.36e9 for every ``a1`` from 0.125 down to 1e-12,
   against 3.4e4 at ``a1 = 3.5``.  Refining to ``dT = 0.03125`` brings
   ``a1 = 0.125`` back to 3.53e4.  If a fit puts ``a1`` below about ``4 dT``, the
   result is an artefact -- check it with a finer grid.
