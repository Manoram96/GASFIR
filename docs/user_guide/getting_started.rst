Getting started
===============

A probability in five lines
---------------------------

.. code-block:: python

   from gasfir_jax import Grid, KernelParams, create_pulse, ionization_probability
   from gasfir_jax.observables import prepare

   pulse = create_pulse(800.0, 1e14, 0.0, 2.0)     # nm, W/cm^2, CEP, cycles FWHM
   t_min, t_max = pulse.time_interval()
   grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
   fields = prepare(pulse, grid)

   params = KernelParams(E_g=0.5, a0=6.5146, a1=3.5,
                         a2=3.4130, a3=3.1902, a4=-0.5)
   P = ionization_probability(fields, grid, params)   # 1.064564e-02

Those parameters are legacy's ``H_diabatic`` set, which is the one fitted to
hydrogen TDSE data.  (``H_TDSE`` and ``H_diabatic`` name the same medium; the
separate ``H_SFA`` entry was fitted to SFA data and gives 95% error on TDSE
targets, so the two are not interchangeable.)

The four objects
----------------

**Pulse** -- what the field does in time.  :func:`~gasfir_jax.create_pulse` builds
a ``cos^N`` envelope from the four numbers an experiment quotes.  See
:doc:`pulses`.

**Grid** -- the ``(T, t)`` lattice the kernel is evaluated on: ``t`` is the
ionization moment, ``T`` the excursion half-time.  ``dt`` must be an integer
multiple of ``dT`` because the kernel gathers field samples by *integer offset*
from each ionization moment.

**Fields** -- :func:`~gasfir_jax.observables.prepare` precomputes the field
integrals on the dense grid.  This is the expensive once-only step; an optimiser
step afterwards touches only the kernel.

**KernelParams** -- the medium.  ``E_g`` is the ionization potential in atomic
units; ``a0``-``a6`` are the fitted shape parameters.  See :doc:`parameters`.

Derivatives are the point
-------------------------

Everything above is differentiable, including with respect to the *pulse*:

.. code-block:: python

   import jax

   def P_of_intensity(I):
       p = create_pulse(800.0, I, 0.0, 2.0)
       return ionization_probability(prepare(p, grid), grid, params)

   jax.grad(P_of_intensity)(1e14)      # 5.168876e-16 per W/cm^2

That derivative is what pulse characterisation and TIPTOE inversion need, and it
is the thing legacy cannot express at all.  The same applies to CEP, FWHM and
delay.

Many pulses at once
-------------------

A fit evaluates hundreds of pulses per step, so batch them.  Pulses in a batch
share one grid -- ``vmap`` requires identical shapes -- which means the grid has
to cover the longest of them:

.. code-block:: python

   from gasfir_jax import ionization_probability_batch
   from gasfir_jax.datasets import build_dataset

   ds = build_dataset(table, dt=2.0, dT="auto")     # table has wavel/intens/cep/FWHM_OC/Y
   P = ionization_probability_batch(ds.fields, ds.grid, params, chunk_size="auto")

``dT="auto"`` picks the excursion step from the pulses' own spectrum, which was
measured at 40% less work for *better* accuracy than a uniform value -- a uniform
``dT`` has to satisfy the bluest pulse present.  ``chunk_size="auto"`` sizes the
batch from the machine's memory.  Both are explained in :doc:`retrieval`.

Group pulses of similar duration together.  A 200 nm and a 1200 nm pulse in one
batch force a grid sized for the 1200 nm one, and the short pulse then pays for
excursion times it never uses.
