# GASFIR (v2.0)

[![PyPI version](https://badge.fury.io/py/gasfir.svg)](https://pypi.org/project/gasfir/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/gasfir/badge/?version=latest)](https://gasfir.readthedocs.io/en/latest/?badge=latest)
[![Pipeline](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/pipeline.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)
[![Coverage](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/coverage.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)
[![DOI](https://img.shields.io/badge/DOI-10.1103%2Fvxgm--kdtt-blue)](https://doi.org/10.1103/vxgm-kdtt)

**General Approximator for Strong Field Ionization Rates** — JAX-native differentiable
strong-field ionization rates in gases and solids (Agarwal, Scrinzi & Yakovlev,
*Phys. Rev. A* **113**, L021101, 2026).

**Documentation:** <https://gasfir.readthedocs.io> (start with
[Getting started](https://gasfir.readthedocs.io/en/latest/user_guide/getting_started.html)). To build it
locally: `pip install -e ".[docs]"`, then
`sphinx-build -b html -W docs docs/_build/html`.

## Overview

GASFIR computes sub-cycle ionization rates and total ionization probabilities for
a laser pulse in gases and solids by integrating an oscillatory kernel over a
two-dimensional grid of ionization moment `t` and excursion half-time `T`.
Version 2.0 is written in JAX, so results can be differentiated with respect to
the pulse (intensity, CEP, and, on a fixed grid, FWHM and delay) and to the
medium parameters (`a0` to `a6`, `m_eff`, `alpha_pol`), and the same code runs
on CPUs and GPUs.

Linear, elliptical and three-dimensional polarization share one code path,
which also handles anisotropic effective-mass and polarizability tensors.
`TIPTOE` and `NPS` compute pump–probe delay scans.

On a CPU and on the same grid, an evaluation of the 51-pulse benchmark takes
1093 ms against 1652 ms in GASFIR 1.x. The default `dT` is half that of 1.x,
so with default settings it takes 2254 ms
([`benchmarks/RESULTS_v1_speedup.md`](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/blob/main/benchmarks/RESULTS_v1_speedup.md)).
An NVIDIA A100 GPU evaluates a 100-pulse batch 444 times faster than one CPU
core.

Parameter fitting (`gasfir.retrieval`) runs a three-phase pipeline (CMA-ES
global search, Levenberg–Marquardt local polish, and Goodman–Weare ensemble
MCMC). The local polish defaults to finite differences (`lm_fd_step=1e-6`),
which need no more memory than the residual itself; forward-mode AD
(`"columnwise"` or `"batched"`) remains selectable via
`RetrievalConfig(lm_jacobian_mode=...)`.

[`CHANGELOG.md`](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/blob/main/CHANGELOG.md) tracks the release history.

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

Float64 precision is required (`jax_enable_x64` is enabled on import) because
the kernel integrates an oscillatory phase across many orders of magnitude.
**Do not install `jax-metal`** on Apple silicon: it lacks float64 support and
will silently lose precision. Use the default CPU backend on macOS, or
`jax[cuda12]` on CUDA GPUs.

## Quick Start

A probability in three lines (`probability_from_pulse` builds the grid and field
integrals automatically):

```python
from gasfir import create_pulse, get_parameters, probability_from_pulse

pulse  = create_pulse(800.0, 1e14, 0.0, 2.0)   # nm, W/cm², CEP, cycles FWHM
params = get_parameters("H_diabatic")
P      = probability_from_pulse(pulse, params) # 1.065502e-02
```

Gradients with respect to pulse parameters:

```python
import jax

jax.grad(lambda I: probability_from_pulse(create_pulse(800.0, I, 0.0, 2.0), params))(1e14)
# 5.173704e-16 per W/cm²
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
from gasfir import NPS, TIPTOE, create_pulse

pump = create_pulse(800.0, 1e14, 0.0, 2.0)
probe = create_pulse(800.0, 1e11, 0.0, 4.0)

tiptoe = TIPTOE(pump, probe)
delays = tiptoe.return_delay_array(oversample=8)
diff_yield = tiptoe.signal("H_diabatic", delays)

nps = NPS(pump, probe)
delays_sio2 = nps.return_delay_array(oversample=8)
j_probe = nps.signal("SiO2_Ulmic", delays_sio2, gate_only=True)
```

Fitting parameters with the retrieval pipeline (`pip install "gasfir[retrieval]"`):

```python
from gasfir import KernelParams, ionization_probability_batch
from gasfir.retrieval import Parameters, RetrievalConfig, retrieve

params = Parameters()
params.add("a0", 6.5, vary=True, min=1e-6, max=100.0)
params.add("a1", 3.5, vary=False)
params.add("a2", 3.4, vary=True, min=-5.0, max=20.0)
params.add("a3", 3.2, vary=True, min=-5.0, max=20.0)
params.add("a4", -0.5, vary=False)

result = retrieve(residual_fn, params, RetrievalConfig(verbose=True),
                  phases="global,local,mcmc")
```

From a source checkout with the benchmark datasets, a full end-to-end validation
and fitting run (writing corner plots, walker traces, HDF5 chains, and a
compilable LaTeX report to `benchmarks/validation_H/`) can also be launched via:

```bash
python benchmarks/scan_retrieval.py --medium H --calibrate \
    --phases global,local,mcmc --mcmc-steps 400
```

## GPU vs CPU Performance

One batch of 100 pulses (2-cycle, 400–1200 nm, 1e14 W/cm², Argon, float64,
4 M kernel elements each), timed as a fit evaluation:

| device | host cores | time (s) | pulses/s | vs 1 CPU core |
|---|--:|--:|--:|--:|
| Xeon Platinum 8360Y (Icelake) | 1 | 49.2 | 2.0 | 1× |
| Xeon Platinum 8360Y (Icelake) | 2 | 24.7 | 4.0 | 2.0× |
| **NVIDIA A100 40 GB** | 1 | **0.111** | **904** | **444×** |

- **One A100 matches ~440 CPU cores** for this kernel; CPU scaling is linear
  (2 cores = 2.0×) in the measured range.
- **The GPU needs one host core.** 1 and 18 host cores yield the same runtime,
  with minimal host CPU utilization while the GPU computes.
- **Full-rate float64 throughput is critical:** consumer GPUs with 1/32-rate
  float64 (e.g., Quadro P400, 17.7 s on the same batch) are slower than CPU.

Full benchmark details and caveats: [`benchmarks/RESULTS_raven.md`](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/blob/main/benchmarks/RESULTS_raven.md).

## The layered design

An optimizer step should recompute as little as possible:

| Layer | What | Reruns when |
|---|---|---|
| 0 `Pulse` | pulse parameters (differentiable leaves) | — |
| 1 `PulseFields` | dense-grid `A`, `E`, `∫A`, `∫AᵢAⱼ`, `∫EᵢEⱼ` | pulse changes |
| 2 `ContractedFields` | mass / polarizability tensors folded in | `m_eff`, `α` change |
| 3 kernel | the `(n_T × n_t)` hot loop | every parameter update |

Fitting `a0…a6` pays only Layer 3. The integrals are stored as *tensors* rather
than pre-contracted scalars so that fitting an anisotropic mass does not
invalidate Layer 1.

A pulse is defined by a single vector potential function `A(t)`. The electric
field `E(t) = −dA/dt` is computed via `jax.jacfwd`, and the quadratic field
moments are integrated via mean-detrended cumulative Simpson quadrature.

## Development

```bash
black --check src tests benchmarks docs && isort --check-only src tests benchmarks docs
flake8 src tests benchmarks
mypy src/gasfir
pytest tests/ -m "not slow"
sphinx-build -b html -W docs docs/_build/html
```

`pre-commit install --hook-type pre-commit --hook-type pre-push` runs the
formatters on commit.

The test suite is property-based: published constants, analytic limits, round trips
and invariants. See [`docs/development/contributing.rst`](https://gasfir.readthedocs.io/en/latest/development/contributing.html)
for contributor guidelines, and [`docs/examples/performance.rst`](https://gasfir.readthedocs.io/en/latest/examples/performance.html)
for default optimizations and memory tuning.
