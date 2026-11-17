# GASFIR v2 against v1: per-evaluation speed on matched grids

Measured 2026-11-17 on an Apple-silicon laptop (macOS 27.2, arm64, 10 cores),
CPU only. The script also writes the raw timings to `results_v1_speedup.json`
(git-ignored, like the other result files). Reproduce with:

```bash
PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python \
  benchmarks/bench_v1_speedup.py \
  --v1-python /opt/homebrew/Caskroom/miniconda/base/envs/gasfir/bin/python \
  --v1-src /Users/manor/VSCode/gasfir/src --rounds 2 --n-eval 20
```

v1 is GASFIR v1.0.2 (commit `0416be5`, numba), driven through its own
`gasfir.fitting.ret_residual_function`.

## Workload

51 pulses: 200-1200 nm every 20 nm, 1e14 W/cm^2, 2 cycles FWHM, CEP 0. Argon
parameters from `argon_config.py` (`FIXED` plus `START`). `dt = 2`. v2 splits the
pulses into 8 duration buckets with `chunk_size="auto"`. One *evaluation* is the
residual over all 51 pulses at a new parameter point, which is what an
optimiser pays per step. Each run times 20 such points (the same points on both
sides), and the figure quoted is the median.

## Protocol

v1 and v2 are both called `gasfir` and live in different environments, so each
configuration runs in its own process. The processes run one at a time, never
together. The order is reversed in the second round (A B C D E, then E D C B A),
so a slow change in the machine's speed affects every configuration about
equally, and the figure for each configuration is the mean of its two rounds.

This machine did drift: every configuration was 10-30 % slower in round 2 than
in round 1. The ratios below hold within each round on its own (1.49-1.59x), so
the drift does not change them.

## Results

| configuration | dT | kernel elements | ms / evaluation | round 1 | round 2 |
|---|---|--:|--:|--:|--:|
| v1 | 0.125 | — | 1652 | 1451 | 1852 |
| v1 | 0.0625 | — | 3466 | 3173 | 3759 |
| v2, fast-math | 0.125 | 146 M | 1093 | 977 | 1209 |
| **v2 defaults** (`dT="auto"`, fast-math) | 0.0625 | 292 M | **2254** | 2136 | 2372 |
| v2 defaults, `GASFIR_NO_FAST_MATH=1` | 0.0625 | 292 M | 3513 | 3311 | 3715 |

Ratios, each between two configurations on the same grid:

| comparison | ratio |
|---|--:|
| v2 vs v1, both at dT = 0.125 | **1.51x** |
| v2 defaults vs v1 at the same dT = 0.0625 | **1.54x** |
| fast-math on vs off (v2 defaults) | **1.56x** |

## The two sides compute the same model

chi2 at the common start point:

| dT | v1 | v2 | relative difference |
|---|--:|--:|--:|
| 0.125 | 5765156.4 | 5765010.7 | 2.5e-5 |
| 0.0625 | 5773126.7 | 5774050.9 | 1.6e-4 |

At 0.0625 the v2 run is `dT="auto"`, which uses `exact_window=True` (the time
window is built from the lattice), while v1 snaps the window to integers; that
accounts for the slightly larger difference. Fast-math changes chi2 by 2e-15
relative.

## What v2's default dT is on this workload

`dT="auto"` takes `DT_SAFETY` (0.5) times the wavelength law and caps the
result at `DT_MAX` = 0.0625 (`src/gasfir/grids.py`), so that a small `a1` stays
resolved. At the default accuracy target the cap is the binding limit for every
wavelength above about 143 nm, so on this scan every bucket gets 0.0625: twice
as fine as v1's usual 0.125, and twice the kernel elements. A default v2
evaluation therefore costs more than a default v1 one (2254 against 1652 ms)
while computing on a grid twice as fine; on the same grid v2 is about 1.5x
faster.

## Superseded figures

The earlier claim of 2.87x (556 ms against 1593 ms; commit `b27dad3`) and of
"40 % less work" from spectral `dT` (`RESULTS_argon_step1.md`) were measured
before `DT_SAFETY` and `DT_MAX` existed, when `dT="auto"` gave 0.118-0.25 on
this scan, coarser than v1's 0.125 for most pulses. Those numbers compared
different grids and no longer describe the defaults; this file replaces them.
