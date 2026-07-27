# GASFIR-JAX

Differentiable strong-field ionization rates — a JAX rewrite of
[GASFIR](https://gitlab.mpcdf.mpg.de/gaf/gasfir) (Agarwal, Scrinzi & Yakovlev,
*Phys. Rev. A* **113**, L021101, 2026).

**Status: early. The GASFIR kernel path works and is validated against legacy;
exact-SFA, quasi-static/ADK, `DataPulse` and the inference layer are not ported
yet.** See [PORTING_PLAN.md](PORTING_PLAN.md) for the roadmap and
[DIVERGENCES.md](DIVERGENCES.md) for every deliberate difference from legacy.

## Why

Legacy GASFIR fits with derivative-free methods (CMA-ES → Levenberg–Marquardt
with a *numerical* Jacobian → `emcee`). This rewrite makes the whole model
differentiable, which buys:

- **Exact Jacobians** for least-squares, at the same cost as the finite-
  difference Jacobian LM already pays (measured: 759 ms vs 726 ms for
  8 parameters × 16 pulses) — but exact, so LM converges instead of stalling on
  FD noise.
- **Gradient-based MCMC** (NUTS) in place of `emcee`, worth 1–2 orders of
  magnitude in effective samples per model evaluation for a correlated
  5–10-dimensional posterior.
- **Gradients with respect to the pulse** — `∂P/∂(intensity, CEP, FWHM, delay)`
  — which legacy cannot express at all. This opens pulse characterisation and
  TIPTOE inversion.
- **2-D/3-D polarization** as one model with the scalar case, and a route to
  anisotropic crystals.

## Install

```bash
conda env create -f environment.yml && conda activate gasfir_jax
```

On an Apple-silicon laptop this is CPU-only. Do **not** install `jax-metal`: it
cannot do float64, which this code requires. For a CUDA node, swap `jax` for
`jax[cuda12]` in `environment.yml`.

## Use

```python
from gasfir_jax import Grid, KernelParams, create_pulse
from gasfir_jax.observables import ionization_probability, prepare

pulse = create_pulse(wavelength_nm=800, intensity_Wcm2=1e14, cep=0.0,
                     fwhm_cycles=1.0)
grid = Grid(*pulse.time_interval(), dt=2.0, dT=0.25)

fields = prepare(pulse, grid)                    # Layer 1+2 -- ONCE
params = KernelParams(a0=3.3766, a1=3.5, a2=2.0358, E_g=0.5, a3=0.2757)

P = ionization_probability(fields, grid, params)
```

Gradients:

```python
import jax
g = jax.grad(lambda p: ionization_probability(fields, grid, p))(params)
print(g.a1)          # exact dP/da1
```

Circular polarization is a keyword, not a different code path:

```python
pulse = create_pulse(800, 1e14, 0.0, 1.0, n_pol=2, ellipticity=1.0)
grid  = Grid(*pulse.time_interval(), dt=2.0, dT=0.25, n_pol=2)
```

## The layered design

The point of the architecture is that **an optimiser step recomputes as little
as possible**:

| Layer | What | Cost | Reruns when |
|---|---|---|---|
| 0 `PulseSpec` | pulse parameters (differentiable leaves) | — | — |
| 1 `PulseFields` | dense-grid `A`, `E`, `∫A`, `∫AᵢAⱼ`, `∫EᵢEⱼ` | 11.7 ms | pulse changes |
| 2 `ContractedFields` | mass / polarisability tensors folded in | 0.12 ms | `m_eff`, `α` change |
| 3 kernel | the `(n_T × n_t)` hot loop | 4.1 ms | every parameter update |

Fitting `a0…a6` therefore pays only Layer 3. The integrals are stored as
**tensors** rather than pre-contracted scalars specifically so that fitting an
anisotropic mass does not invalidate Layer 1.

A pulse is defined by **one** function, `A(t)`. `E = −dA/dt` comes from
`jacfwd` (machine-precision agreement with legacy's hand-derived expression);
the quadratic integrals come from cumulative Simpson, which is *more* accurate
than legacy's closed forms (see DIVERGENCES.md §2) and has none of their poles.

## Polarization costs nothing in 1-D

`n_pol` is a static axis, so XLA specialises the scalar case. The bilinear form
is contracted as dot products rather than through an `(n_pol, n_pol)` tensor:

| `n_pol` | probability, 0.35 M-element kernel |
|---|---|
| 1 | 4.1 ms |
| 2 | 6.9 ms |
| 3 | 8.9 ms |

## Tests

```bash
pytest
```

176 tests. Beyond value checks they pin the things that fail *silently*:

- float64 actually enabled; no float32 anywhere
- gradients finite across the `1/dphi²` branch in the oscillatory integral, at
  `T = 0`, and at zero field — the places a naive `jnp.where` returns `NaN`
- the finite-difference step sweep traces a V (a flat curve means the AD
  gradient is wrong, which a single-step check would miss)
- `n_pol = 1` vs 2 vs 3 agree to 1e-12 for a linear pulse
- the quadrature beats legacy's closed form against `scipy.quad`

Equivalence tolerances are derived from the measured cancellation factor of
each case, not hand-tuned. Regenerate the golden data with
`tests/golden/generate.py` in a legacy-GASFIR environment.
