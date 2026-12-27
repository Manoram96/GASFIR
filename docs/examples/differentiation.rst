Automatic differentiation
=========================

Because the entire calculation runs inside JAX, both the sub-cycle rate and the
total probability are differentiable with respect to any pulse or medium
parameter (intensity, CEP, FWHM, delay, or :math:`a_0 \ldots a_6`):

.. code-block:: python

   import jax
   from gasfir import create_pulse, get_parameters, probability_from_pulse

   params = get_parameters("H_diabatic")

   dP_dI = jax.grad(
       lambda I: probability_from_pulse(create_pulse(800.0, I, 0.0, 2.0), params)
   )(1e14)   # 5.173704e-16 per W/cm^2

Differentiation does not stop at named parameters: the **sampled waveform
itself** is a differentiable input.  Hand the field samples to
:class:`~gasfir.pulses.DataPulse` inside the differentiated function and ``jax.grad``
returns the sensitivity of any output -- the total probability, or the rate at
one ionization moment -- to the field at every sample time, finite everywhere
(no NaNs to mask):

.. code-block:: python

   import jax.numpy as jnp
   from gasfir import DataPulse, Grid, ionization_probability, ionization_rate, prepare

   base   = create_pulse(800.0, 1e14, 0.0, 2.0)
   t0, t1 = base.time_interval()
   t_s    = jnp.linspace(t0, t1, 1185)            # sample times (static)
   E_s    = base.electric_field(t_s)              # field samples (differentiable)
   grid   = Grid(t_min=float(t0), t_max=float(t1), dt=2.0, dT=0.25)

   def probability_of(E_samples):
       fields = prepare(DataPulse(t_s, E=E_samples), grid)
       return ionization_probability(fields, grid, params)

   def rate_at_maximum(E_samples):
       fields = prepare(DataPulse(t_s, E=E_samples), grid)
       return ionization_rate(fields, grid, params)[len(grid.t_grid) // 2]

   dP_dE = jax.grad(probability_of)(E_s)          # one reverse pass each,
   dG_dE = jax.grad(rate_at_maximum)(E_s)           # ~2 s on a laptop CPU

.. image:: ../_static/gs_drate_dfield.png
   :alt: Sensitivity of the total ionization probability and of the rate at the field maximum to the electric field at every sample time
   :align: center

The probability is sensitive to the field around the field maxima, with
sign-alternating lobes on the neighbouring half-cycles; the rate at the
field maximum only
responds to the field within the short tunnelling window around its own
ionization moment.  (The raw per-sample gradient carries a sample-scale comb
from the quadrature and interpolation stencils; the figure shows the physical,
smooth part -- the response to a narrow Gaussian field perturbation,
:math:`\sigma = 5` a.u. -- which is one ``np.convolve`` away.)
