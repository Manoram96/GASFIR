# GASFIR-JAX

Differentiable strong-field ionization rates — a JAX rewrite of
[GASFIR](https://gitlab.mpcdf.mpg.de/gaf/gasfir) (Agarwal, Scrinzi & Yakovlev,
*Phys. Rev. A* **113**, L021101, 2026).

**Documentation:** build with `sphinx-build -b html docs docs/_build/html`, or see
[`docs/`](docs/). Start at [`docs/user_guide/getting_started.rst`](docs/user_guide/getting_started.rst).

## Status

The kernel path and the full retrieval pipeline work. Validated against legacy:
on the hydrogen TDSE set, legacy's own numba implementation and this port agree
in χ² to 3–4 significant figures across a 4× difference in grid resolution.

**2.87× faster than legacy** per evaluation (556 ms vs 1593 ms, 51 pulses).

Not everything is ported. [`DIVERGENCES.md`](DIVERGENCES.md) records every
deliberate difference, including three places where legacy contradicted itself and
this port had to pick a side. [`CHANGELOG.md`](CHANGELOG.md) has the rest.

## Why

Two things legacy cannot do:

- **Derivatives with respect to the pulse.** `∂P/∂(intensity, CEP, FWHM, delay)`
  by autodiff — what pulse characterisation and TIPTOE inversion need. Legacy has
  no way to express it.
- **One model for every polarization.** Linear, in-plane and 3-D are the same code
  path with `n_pol` set differently, rather than two source files that had drifted
  apart.

Note that the *fitting* is deliberately derivative-free apart from the
least-squares step, which uses finite differences: measured, FD is 3.34× faster
per Jacobian than forward-mode AD and uses a fifth of the memory. Autodiff is
available but is not the default.

## Install

```bash
conda env create -f environment.yml && conda activate gasfir_jax
pip install -e ".[dev]"
```

Float64 is required — the kernel integrates an oscillatory phase that cancels over
many orders of magnitude. **Do not install `jax-metal`**: it cannot do float64, so
the model silently computes noise. Apple-silicon laptops run CPU-only, which is
fine. For a CUDA node, swap `jax` for `jax[cuda12]`.

## Use

```python
from gasfir_jax import Grid, KernelParams, create_pulse, ionization_probability
from gasfir_jax.observables import prepare

pulse = create_pulse(800.0, 1e14, 0.0, 2.0)      # nm, W/cm², CEP, cycles FWHM
t_min, t_max = pulse.time_interval()
grid = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
fields = prepare(pulse, grid)                     # the once-only precomputation

params = KernelParams(E_g=0.5, a0=6.5146, a1=3.5,
                      a2=3.4130, a3=3.1902, a4=-0.5)   # legacy H_diabatic
P = ionization_probability(fields, grid, params)        # 1.064564e-02
```

Gradients, including with respect to the pulse:

```python
import jax

def P_of_intensity(I):
    return ionization_probability(prepare(create_pulse(800.0, I, 0.0, 2.0), grid),
                                  grid, params)

jax.grad(P_of_intensity)(1e14)        # 5.168876e-16 per W/cm²
```

Fitting, end to end:

```bash
python benchmarks/scan_retrieval.py --medium H --calibrate \
    --phases global,local,mcmc --mcmc-steps 400
```

That writes a corner plot, walker traces, the chain, stratified validation tables
and a compilable LaTeX report to `benchmarks/validation_H/`.

## GPU vs CPU (Raven)

One batch of 100 pulses (2-cycle, 400–1200 nm, 1e14 W/cm², Argon, float64,
4 M kernel elements each), timed as a fit evaluation, on MPCDF Raven shared
nodes:

| device | host cores | time (s) | pulses/s | vs 1 CPU core |
|---|--:|--:|--:|--:|
| Xeon Platinum 8360Y (Icelake) | 1 | 49.2 | 2.0 | 1× |
| Xeon Platinum 8360Y (Icelake) | 2 | 24.7 | 4.0 | 2.0× |
| **NVIDIA A100 40 GB** | 1 | **0.111** | **904** | **444×** |

- **One A100 replaces ~440 CPU cores** for this kernel; CPU scaling is linear
  (2 cores = 2.0×) in the range measured.
- **The GPU needs one host core.** 1 and 18 host cores give the same time.
- **The host is idle while the GPU computes** (0.01 cores busy), and CPU work
  issued during a GPU evaluation is fully hidden (overlap 0.51, where 0.5 =
  perfect).  A fit can use the remaining cores of a GPU slot for other work.
- Float64 throughput decides this: on a consumer card with 1/32-rate float64
  (a Quadro P400) the same batch took 17.7 s, *slower* than a 6-core desktop CPU.

Raw rows and caveats: [`benchmarks/RESULTS_raven.md`](benchmarks/RESULTS_raven.md).
Reproduce with `sbatch benchmarks/raven_cpu.sbatch` and
`sbatch benchmarks/raven_gpu.sbatch` (setup in the `.sbatch` headers).

## The layered design

An optimiser step should recompute as little as possible:

| Layer | What | Reruns when |
|---|---|---|
| 0 `PulseSpec` | pulse parameters (differentiable leaves) | — |
| 1 `PulseFields` | dense-grid `A`, `E`, `∫A`, `∫AᵢAⱼ`, `∫EᵢEⱼ` | pulse changes |
| 2 `ContractedFields` | mass / polarisability tensors folded in | `m_eff`, `α` change |
| 3 kernel | the `(n_T × n_t)` hot loop | every parameter update |

Fitting `a0…a6` pays only Layer 3. The integrals are stored as *tensors* rather
than pre-contracted scalars so that fitting an anisotropic mass does not
invalidate Layer 1.

A pulse is defined by **one** function, `A(t)`. `E = −dA/dt` comes from `jacfwd`;
the quadratic integrals come from cumulative Simpson, which is *more* accurate
than legacy's closed forms and has none of their poles.

## Development

```bash
black --check src tests benchmarks && isort --check-only src tests benchmarks
flake8 src tests benchmarks
mypy
pytest tests/ -q                       # 363 tests, ~35 s, 74% branch coverage
sphinx-build -b html -W docs docs/_build/html
```

`pre-commit install --hook-type pre-commit --hook-type pre-push` runs the
formatters on commit.

The suite is property-based: published constants, analytic limits, round trips and
invariants, with no frozen reference data. The equivalence suite against legacy was
retired once it had done its job — see [`CHANGELOG.md`](CHANGELOG.md).

See [`docs/development/contributing.rst`](docs/development/contributing.rst) for
house style, and [`PERFORMANCE.md`](PERFORMANCE.md) for what is on by default and
what it was measured to be worth.
