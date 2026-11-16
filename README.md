# GASFIR (v2.0)

**General Approximator for Strong Field Ionization Rates** — JAX-native differentiable
strong-field ionization rates in gases and solids (Agarwal, Scrinzi & Yakovlev,
*Phys. Rev. A* **113**, L021101, 2026).

**Documentation:** build with `sphinx-build -b html docs docs/_build/html`, or see
[`docs/`](docs/). Start at [`docs/user_guide/getting_started.rst`](docs/user_guide/getting_started.rst).

## Overview

GASFIR computes sub-cycle ionization rates and total ionization probabilities for
arbitrary laser pulses by integrating an oscillatory kernel over a two-dimensional
grid of ionization moment `t` and excursion half-time `T`. Version 2.0 is built on
JAX so that the entire computation is end-to-end differentiable, vectorised across
pulses and pump–probe delays, and runs unchanged on CPUs and GPUs:

- **Derivatives with respect to pulse and medium parameters.**
  `∂P/∂(intensity, CEP, FWHM, delay)` and `∂P/∂(a0..a6, m_eff, alpha_pol)` are
  available via automatic differentiation — enabling gradient-based pulse
  characterisation, TIPTOE, and NPS waveform retrieval.
- **Unified arbitrary-polarization tensor kernel.** Linear (`n_pol=1`), in-plane
  elliptical/circular (`n_pol=2`), and full 3-D (`n_pol=3`) fields share a single
  bilinear-form code path, with support for anisotropic inverse effective-mass and
  Stark polarizability tensors.
- **Precomputed pump–probe, TIPTOE, and NPS setups.** `PumpProbe`, `TIPTOE`, and
  `NPS` precompute the shared grid and field integrals across an entire delay scan
  with bandgap-aware Nyquist delay sampling (`return_delay_array`), evaluating
  differential ionization yields or orthogonal residual drift currents in one
  vectorised pass.
- **2.87× faster on CPU, 444× faster on GPU** than GASFIR v1.x per 51-pulse
  evaluation (556 ms vs 1593 ms on CPU; 904 pulses/s on an NVIDIA A100).

Note that *parameter fitting* (`gasfir.retrieval`) is derivative-free by default
apart from the Levenberg–Marquardt polish step, which uses calibrated finite
differences (`lm_fd_step=1e-6`): measured, FD is 3.34× faster per Jacobian than
forward-mode AD and uses a fifth of the memory. Forward-mode AD (`"columnwise"` or
`"batched"`) remains selectable via `RetrievalConfig(lm_jacobian_mode=...)`.

[`DIVERGENCES.md`](DIVERGENCES.md) records every mathematical and numerical
refinement relative to GASFIR v1.x, and [`CHANGELOG.md`](CHANGELOG.md) tracks the
release history.

## Install

### From PyPI

```bash
# Core package (ionization kernel, pulses, pump-probe/TIPTOE/NPS, parameter sets)
pip install gasfir

# With parameter retrieval and diagnostic plots
pip install "gasfir[retrieval]"

# With CUDA 12 GPU support
pip install "gasfir[retrieval]" "jax[cuda12]"
```

### From the Git repository (source / development)

```bash
git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
cd gasfir
pip install -e ".[dev,docs]"
```

Or using Conda:

```bash
git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
cd gasfir
conda env create -f environment.yml && conda activate gasfir
pip install -e ".[dev,docs]"
```

Float64 is required — the kernel integrates an oscillatory phase that cancels over
many orders of magnitude. **Do not install `jax-metal`**: it cannot do float64, so
the model silently computes noise. Apple-silicon laptops run CPU-only, which is
fine. For a CUDA node, install `jax[cuda12]`.

## Quick Start

A probability in three lines (`probability_from_pulse` builds the grid and field
integrals automatically):

```python
from gasfir import create_pulse, get_parameters, probability_from_pulse

pulse  = create_pulse(800.0, 1e14, 0.0, 2.0)   # nm, W/cm², CEP, cycles FWHM
params = get_parameters("H_diabatic")
P      = probability_from_pulse(pulse, params) # 1.064564e-02
```

Gradients with respect to pulse parameters:

```python
import jax

jax.grad(lambda I: probability_from_pulse(create_pulse(800.0, I, 0.0, 2.0), params))(1e14)
# 5.168876e-16 per W/cm²
```

When the pulse is fixed and evaluated across many medium parameter sets (e.g.
during parameter fitting), precompute the grid and field integrals once with
`prepare`:

```python
from gasfir import Grid, ionization_probability
from gasfir.observables import prepare

t_min, t_max = pulse.time_interval()
grid   = Grid(t_min=t_min, t_max=t_max, dt=2.0, dT=0.25)
fields = prepare(pulse, grid)                            # once-only precomputation
P      = ionization_probability(fields, grid, params.to_kernel_params())
```

Pump–probe (TIPTOE and NPS):

```python
from gasfir import NPS, TIPTOE, create_pulse, get_parameters

pump = create_pulse(800.0, 1e14, 0.0, 2.0)
probe = create_pulse(800.0, 1e11, 0.0, 4.0)

tiptoe = TIPTOE(pump, probe)
delays = tiptoe.return_delay_array(params="H_diabatic", oversample=8.0)
diff_yield = tiptoe.signal("H_diabatic", delays)

nps = NPS(pump, probe)
j_probe = nps.signal("SiO2_Ulmic", delays, gate_only=True)
```

Fitting parameters end to end:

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
  perfect). A fit can use the remaining cores of a GPU slot for other work.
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
the quadratic integrals come from cumulative Simpson, which is more accurate than
closed-form `cos^8` antiderivatives and has none of their half-integer-cycle poles.

## Development

```bash
black --check src tests benchmarks && isort --check-only src tests benchmarks
flake8 src tests benchmarks
mypy src/gasfir
pytest tests/ -m "not slow"
sphinx-build -b html -W docs docs/_build/html
```

`pre-commit install --hook-type pre-commit --hook-type pre-push` runs the
formatters on commit.

The test suite is property-based: published constants, analytic limits, round trips
and invariants. See [`docs/development/contributing.rst`](docs/development/contributing.rst)
for house style, and [`PERFORMANCE.md`](PERFORMANCE.md) for what is on by default
and what it was measured to be worth.
