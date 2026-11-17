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
- Everything else at its default: the delay window (±1.5 × the pulses' combined half-widths, −1668 to 1668 a.u.), the time window (the pump's interval plus 20 a.u. on each side, `PumpProbe.time_window`), the grid (`dt = 2`, `dT = 0.0625`, 613 × 9809 points per delay) and the memory-budgeted chunking.
- Machine: Apple-silicon Mac, 10 cores, macOS 27.2, 2026-11-17. Nothing else heavy was running.

All runs cover the same delay range and use the same time window; only the delay step differs. "Full" is `fast=False`: four delays per period of the fastest of pump, probe and band gap, which here is the band gap (step 3.14 a.u.). The fast runs space the delays by the probe period (2π/ω_probe = 96.5 a.u.).

## Timings

| run | delays | step (a.u.) | precompute (s) | first signal (s) | warm signal (s) |
|---|--:|--:|--:|--:|--:|
| full (`fast=False`) | 1063 | 3.14 | 3.7 | 48.6 | 55.2 |
| **fast (default, 6 per probe period)** | **209** | **16.04** | **1.7** | **11.2** | **9.7** |
| fast, `oversample=8` | 278 | 12.04 | 1.4 | 13.6 | 13.6 |
| fast, `oversample=4` | 140 | 24.00 | 0.5 | 6.6 | 7.4 |

- *Precompute*: the field integrals for every delay (`TIPTOE.precompute`), including compilation. It is done once per pair of pulses.
- *First signal*: the first `signal()` call, including compiling the kernel.
- *Warm signal*: median of two further calls. This is what each step of a fit over the kernel parameters pays once the fields exist.

The signal evaluation dominates and scales with the number of delays: 0.046–0.053 s per delay in every run. The spread is machine drift: the full run's two warm evaluations took 51.1 s and 59.3 s. So the warm speed-ups below are partly drift; the ratio of delay counts, 5.1× for the default, is the part that carries over to other machines.

## Accuracy

The full-mode signal is rebuilt from each set of fast samples by band-limited (sinc) interpolation, and compared at every full-mode delay:

| run | max error / signal peak | warm signal vs full | precompute + first signal vs full |
|---|--:|--:|--:|
| **fast (default)** | **1.4e-4** | **5.7×** | **4.1×** |
| fast, `oversample=8` | 1.6e-5 | 4.1× | 3.5× |
| fast, `oversample=4` | 1.6e-2 | 7.5× | 7.4× |

Why `oversample=4` is worse by two orders of magnitude: besides the term linear in the probe field, the yield has a term quadratic in it. That term oscillates at twice the probe frequency, with relative amplitude about the probe-to-pump field ratio (√(1e10/1e14) = 1e-2). Four samples per probe period put the Nyquist frequency exactly on that harmonic. Six put it at three times the probe frequency, above it, which is why 6 is the default.
