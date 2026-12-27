Automatic differentiation
=========================

The whole calculation runs in JAX, so ``jax.grad`` differentiates the rate and
the probability with respect to any pulse or medium parameter (intensity, CEP,
FWHM, delay, or :math:`a_0 \ldots a_6`).  The derivative of the probability
with respect to the peak intensity:

.. code-block:: python

   import jax
   from gasfir import create_pulse, get_parameters, probability_from_pulse

   params = get_parameters("H_diabatic")

   dP_dI = jax.grad(
       lambda I: probability_from_pulse(create_pulse(800.0, I, 0.0, 2.0), params)
   )(1e14)   # 5.173704e-16 per W/cm^2

The sampled field is also a differentiable input.  Build a
:class:`~gasfir.pulses.DataPulse` from the field samples inside the
differentiated function, and ``jax.grad`` returns the sensitivity of an output,
such as the total probability or the rate at one ionization moment, to the
field at every sample time.  The gradient is finite everywhere:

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

   dP_dE = jax.grad(probability_of)(E_s)    # one reverse pass each,
   dG_dE = jax.grad(rate_at_maximum)(E_s)   # about 2 s on a laptop CPU

The raw gradient per sample has a comb at the sample scale, which comes from
the quadrature and interpolation stencils.  The figure shows its smooth part:
the response to a narrow Gaussian perturbation of the field
(:math:`\sigma = 5` a.u., unit area), obtained by convolving the gradient with
that Gaussian:

.. code-block:: python

   import numpy as np

   dt_s  = float(t_s[1] - t_s[0])
   sigma = 5.0                                    # a.u.
   half  = int(6 * sigma / dt_s)
   tau   = np.arange(-half, half + 1) * dt_s     # symmetric, out to 6 sigma
   kern  = np.exp(-0.5 * (tau / sigma) ** 2)
   kern /= kern.sum() * dt_s                      # unit area in time
   dP_dE_smooth = np.convolve(np.ravel(dP_dE), kern, mode="same")
   dG_dE_smooth = np.convolve(np.ravel(dG_dE), kern, mode="same")

.. image:: ../_static/gs_drate_dfield.png
   :alt: Sensitivity of the total ionization probability and of the rate at the field maximum to the electric field at every sample time
   :align: center

The probability responds to the field around the field maxima, with lobes of
alternating sign on the neighbouring half-cycles.  The rate at the field
maximum responds only to the field in a short window around its own ionization
moment.
