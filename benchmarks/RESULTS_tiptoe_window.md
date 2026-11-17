# TIPTOE: the time window and the batching

Reproduce with:

```bash
PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/gasfir_jax/bin/python benchmarks/probe_tiptoe_window.py
```

The script also writes the raw numbers to `results_tiptoe_window.json`, which is not tracked.

## Question

`PumpProbe.precompute` used to build its grid from the pump's interval
multiplied by `window_scale = 2`, a factor with no recorded reason behind it.
The grid sets the cost: every ionization moment in the window is evaluated, and
for each one the excursion time `T` runs until `t ± T` leaves the window. So
the window should end where the fields that matter end, not at an arbitrary
multiple of the pump.

Now the window comes from the pulse durations (`PumpProbe.time_window`):

- `fast=True` (the default for `TIPTOE` and `NPS`): the pump's interval plus
  `PUMP_PROBE_MARGIN_AU` = 20 a.u. on each side. A weak probe cannot ionize on
  its own, so nothing happens outside the pump.
- `fast=False`: the union of the pump and the probe at every delay, for probes
  strong enough to ionize by themselves.

This file measures that choice against the old window, other fixed windows,
running the delays one at a time, and giving each delay its own grid.

## Setup

- Pump: 800 nm, 1e14 W/cm², 2 cycles FWHM, CEP 0. Its interval is ±593 a.u.
- Probe: 700 nm, 1e10 W/cm², 2 cycles FWHM, CEP 0.
- Medium: `H_diabatic`.
- The default fast delays: 209, from −1668 to 1668 a.u.
- `dt = 2`, `dT = 0.0625` (the default for these pulses).
- Machine: Apple-silicon Mac, 10 cores, macOS 27.2, 2026-11-17. Each variant ran in its own process, one after another, with nothing else heavy running.

The variants:

| variant | grid of ionization moments |
|---|---|
| **default** | `time_window(fast=True)`: pump ± 20 a.u., i.e. ±613 a.u. |
| scale *S* | the pump's interval × *S*; *S* = 2 was the old default |
| sequential *S* | the scale *S* grid, one delay at a time instead of batched |
| per delay | each delay on its own grid covering the pump and the probe at that delay, one at a time |
| reference | the union of the pump and the probe at every delay (±2187 a.u.); nothing of either pulse is cut off. Every 4th delay (53) |

Scale 3 also ran on every 4th delay only.

## Results

Errors are against the reference at its 53 delays, relative to the signal's
peak. "Core" is the delays with |τ| ≤ 260 a.u., where the signal is large.
*Setup* is the field precompute, including compilation. *Warm* is the median of
two signal evaluations after the first, which is what each step of a fit pays.

| variant | delays | points per delay | setup (s) | warm signal (s) | max error | at τ (a.u.) | core error |
|---|--:|--:|--:|--:|--:|--:|--:|
| **default** | 209 | 6.0M | 1.2 | **8.7** | **6.6e-4** | 577 | 1.8e-5 |
| scale 1 | 209 | 5.6M | 1.1 | 7.9 | 1.6e-3 | −641 | 1.8e-5 |
| scale 1.5 | 209 | 12.7M | 1.3 | 18.9 | 8.7e-4 | −898 | 1.3e-5 |
| scale 2 (old default) | 209 | 22.5M | 1.6 | 36.4 | 7.2e-4 | −1219 | 9.2e-6 |
| sequential 1 | 209 | 5.6M | 1.3 | 10.5 | 1.6e-3 | −641 | 1.8e-5 |
| sequential 2 | 209 | 22.5M | 1.7 | 43.6 | 7.2e-4 | −1219 | 9.2e-6 |
| per delay | 209 | 23.1M (mean) | 54.8 | 49.6 | 9.8e-5 | −513 | 6.2e-5 |
| scale 3 | 53 | 50.6M | 0.6 | 25.2 | 2.4e-4 | 1668 | 4.9e-6 |
| reference | 53 | 76.5M | 1.1 | 41.3 | 0 | — | 0 |

## What this shows

**The cost follows the grid size.** Warm time per delay per point is about the
same in every batched run (8.7 s for 209 × 6.0M, 36.4 s for 209 × 22.5M). The
duration-based window has 3.8× fewer points than the old 2× window and
evaluates 4.2× faster, with a smaller worst-case error (6.6e-4 against 7.2e-4).

**Batching is not the bottleneck.** One delay at a time on the same grid is
slower, not faster: 10.5 s against 7.9 s on the 1× grid, 43.6 s against 36.4 s
on the 2× grid.

**A grid per delay does not pay.** Each delay's grid must cover the pump and the
probe wherever the probe sits, so on average it is larger than the shared
pump-sized grid (23.1M points against 6.0M). The 209 delays need 102 different
grid shapes, each compiled separately, so the setup costs 54.8 s. It is the
most accurate at the edges (9.8e-5) because no probe is cut off, but it is 5.7×
slower per evaluation than the default.

**Where the remaining error comes from.** The worst errors sit at delays where
the probe straddles the edge of the window, far from the pump (τ = 577 a.u. for
the default; the core error is 37× smaller). There the true signal is close to
zero, but ionization moments near the edge have their `T` integrals cut short
by the window, which leaves a small signal linear in the probe. A wider window
moves the edge, but every fixed window has one: 1.6e-3 for the bare pump
interval, 7.2e-4 for 2×, 2.4e-4 for 3×. The 20 a.u. margin cuts the bare
pump interval's error by 2.4× for 7% more points.

**Core differences.** In the core the default differs from the reference by
1.8e-5 of the peak. This comes mostly from where the `dt = 2` lattice of
ionization moments falls, which shifts with the window's edges; the per-delay
grids, whose edges move with every delay, differ by 6.2e-5 for the same reason.
