# GASFIR

[![PyPI version](https://badge.fury.io/py/gasfir.svg)](https://pypi.org/project/gasfir/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/gasfir/badge/?version=latest)](https://gasfir.readthedocs.io/en/latest/?badge=latest)
[![Pipeline](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/pipeline.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)
[![Coverage](https://gitlab.mpcdf.mpg.de/gaf/gasfir/badges/main/coverage.svg)](https://gitlab.mpcdf.mpg.de/gaf/gasfir/-/pipelines)
[![Paper DOI](https://img.shields.io/badge/DOI-10.1103%2Fvxgm--kdtt-blue)](https://doi.org/10.1103/vxgm-kdtt)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25691991.svg)](https://doi.org/10.5281/zenodo.25691991)

GASFIR (General Approximator for Strong Field Ionization Rates) is a Python
library for strong-field ionization in gases and solids (Agarwal, Scrinzi & Yakovlev,
*Phys. Rev. A* **113**, L021101, 2026).

**Documentation:** <https://gasfir.readthedocs.io> (start with
[Getting started](https://gasfir.readthedocs.io/en/latest/user_guide/getting_started.html)). To build it
locally: `pip install -e ".[docs]"`, then
`sphinx-build -b html -W docs docs/_build/html`.

**Source:** developed at <https://gitlab.mpcdf.mpg.de/gaf/gasfir>. A copy
elsewhere, such as on GitHub, is a read-only mirror: please open issues and
merge requests on GitLab.

## Citing GASFIR

If you use GASFIR, please cite the paper:

> M. Agarwal, A. Scrinzi and V. S. Yakovlev, General approximator for
> strong-field ionization rates, *Phys. Rev. A* **113**, L021101 (2026),
> [doi:10.1103/vxgm-kdtt](https://doi.org/10.1103/vxgm-kdtt).

To cite the software, or the exact version you used, use its Zenodo DOI:
[doi:10.5281/zenodo.25691991](https://doi.org/10.5281/zenodo.25691991) always points to
the latest version, and each version has its own DOI on that page. The same
details are in `CITATION.cff`.

## Overview

GASFIR computes the sub-cycle ionization rate and the total ionization
probability of a laser pulse in a gas or a solid, by integrating a kernel over
the ionization moment `t` and the excursion half-time `T`. Published parameter
sets cover hydrogen, the noble gases, the alkali atoms and several solids.

It is written in JAX, so results can be differentiated with respect to the
pulse (intensity, CEP, and, on a fixed grid, FWHM and delay) and to the medium
parameters (`a0` to `a6`, `m_eff`, `alpha_pol`), and the same code runs on CPUs
and GPUs. Linear, elliptical and three-dimensional polarization, and
anisotropic effective-mass and polarizability tensors, go through one code
path. `TIPTOE` and `NPS` compute pump–probe delay scans.

`gasfir.retrieval.fit` fits the parameters of a medium to measured or simulated
yields. It runs a global search (CMA-ES), a local fit (Levenberg–Marquardt) and
MCMC sampling, checks the result on held-out pulses, and writes a corner plot,
a trace plot, an error map and a LaTeX summary.

The [changelog](https://gasfir.readthedocs.io/en/latest/changelog.html) tracks the release history.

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
Do not install `jax-metal` on Apple silicon: it has no float64 support and
loses precision without warning. Use the default CPU backend on macOS, or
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

Fitting parameters (`pip install "gasfir[retrieval]"`):

```python
from gasfir.datasets import load_yields
from gasfir.retrieval import fit

# one row per pulse: wavel (nm), intens (W/cm^2), cep, FWHM_OC, optional shape, Y
pulses, Y = load_yields("yields.csv")
result = fit(pulses, Y, "H_diabatic")   # starts from the published set
for k in result.var_names:
    print(k, result.params[k].value, "+/-", result.params[k].stderr)
```

The fit writes its plots and LaTeX summary to a folder named after the medium;
`fit(..., validation=load_yields("held_out.csv"))` also reports the error on
pulses left out of the fit. See
[Fitting](https://gasfir.readthedocs.io/en/latest/user_guide/retrieval.html) and
[Validation](https://gasfir.readthedocs.io/en/latest/user_guide/validation.html).

## Performance

On a CPU and on the same grid, an evaluation of the 51-pulse argon benchmark
takes 1093 ms, against 1652 ms in GASFIR 1.x. The default `dT` of GASFIR 2 is
half that of 1.x, so with default settings it takes 2254 ms
([Performance tuning](https://gasfir.readthedocs.io/en/latest/examples/performance.html#speed-against-gasfir-1-x)
in the docs; the raw timings are in `benchmarks/RESULTS_v1_speedup.md` in the
repository).

On a GPU, one batch of 100 pulses (2 cycles, 400–1200 nm, 1e14 W/cm², argon,
float64), timed as a fit evaluation on the MPCDF Raven cluster:

| device | host cores | time (s) | pulses/s | vs 1 CPU core |
|---|--:|--:|--:|--:|
| Xeon Platinum 8360Y (Icelake) | 1 | 49.2 | 2.0 | 1× |
| Xeon Platinum 8360Y (Icelake) | 2 | 24.7 | 4.0 | 2.0× |
| NVIDIA A100 40 GB | 1 | 0.111 | 904 | 444× |

The GPU run takes the same time with 1 or 18 host cores. On the shared CPU node,
throughput stopped growing at about 5 cores (10.1 s), so against that node the
A100 was about 90 times faster. The GPU needs full-rate float64; most
consumer GPUs compute float64 at a small fraction of their float32 rate. The
full timings and caveats are in `benchmarks/RESULTS_raven.md` in the repository.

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
