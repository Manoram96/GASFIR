# TIPTOE delay sampling: probe rate (`fast=True`) against band-gap rate

Reproduce with:

```bash
PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python benchmarks/bench_tiptoe_fast.py
```

The script also writes the raw numbers to `results_tiptoe_fast.json`, which is not tracked.

## Setup

- Pump: 800 nm, 1e14 W/cm², 2 cycles FWHM, CEP 0.
- Probe: 700 nm, 1e10 W/cm², 2 cycles FWHM, CEP 0.
- Medium: `H_diabatic` (E_g = 0.5 a.u.).
- Everything else at its default: the delay window (±1.5 × the pulses' combined half-widths, −1668 to 1668 a.u.), the grid (`dt = 2`, `dT = 0.0625`, 1186 × 18977 points per delay) and the memory-budgeted chunking.
- Machine: Apple-silicon Mac, 10 cores, macOS 27.2, 2026-11-17. Nothing else heavy was running.

All runs cover the same delay window; only the delay step differs. "Full" is `fast=False`: four delays per period of the fastest of pump, probe and band gap, which here is the band gap (step 3.14 a.u.). The fast runs space the delays by the probe period (2π/ω_probe = 96.5 a.u.).

## Timings

| run | delays | step (a.u.) | precompute (s) | first signal (s) | warm signal (s) |
|---|--:|--:|--:|--:|--:|
| full (`fast=False`) | 1063 | 3.14 | 5.7 | 193.6 | 215.9 |
| **fast (default, 6 per probe period)** | **209** | **16.04** | **1.9** | **32.7** | **34.5** |
| fast, `oversample=8` | 278 | 12.04 | 2.2 | 51.9 | 55.0 |
| fast, `oversample=4` | 140 | 24.00 | 1.4 | 26.8 | 27.9 |

- *Precompute*: the field integrals for every delay (`TIPTOE.precompute`), including compilation. It is done once per pair of pulses.
- *First signal*: the first `signal()` call, including compiling the kernel.
- *Warm signal*: median of two further calls. This is what each step of a fit over the kernel parameters pays once the fields exist.

The signal evaluation dominates and scales with the number of delays: 0.16–0.20 s per delay in every run, with the spread from machine drift over the 10-minute run.

## Accuracy

The full-mode signal is rebuilt from each set of fast samples by band-limited (sinc) interpolation, and compared at every full-mode delay:

| run | max error / signal peak | warm signal vs full | precompute + first signal vs full |
|---|--:|--:|--:|
| **fast (default)** | **1.4e-4** | **6.3×** | **5.8×** |
| fast, `oversample=8` | 1.6e-5 | 3.9× | 3.7× |
| fast, `oversample=4` | 1.6e-2 | 7.7× | 7.0× |

Why `oversample=4` is worse by two orders of magnitude: besides the term linear in the probe field, the yield has a term quadratic in it. That term oscillates at twice the probe frequency, with relative amplitude about the probe-to-pump field ratio (√(1e10/1e14) = 1e-2). Four samples per probe period put the Nyquist frequency exactly on that harmonic. Six put it at three times the probe frequency, above it, which is why 6 is the default.
