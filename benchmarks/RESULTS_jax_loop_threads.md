# jax 0.12 runs compiled loops on one CPU core, unless told otherwise

Reproduce with, once per jax version:

```bash
python benchmarks/probe_jax_loop_threads.py
```

## Setup

- Machine: Apple-silicon Mac, 10 cores, macOS 27.2, 2026-11-17. Nothing else heavy was running.
- Three clean virtual environments with Python 3.12, identical except for jax and jaxlib: 0.11.0, 0.11.2 and 0.12.0.1. gasfir from the source at `3dec379`.
- "Cores" is the process's CPU time divided by its wall time, so 1.0 means one core did the work. Times are the mean of 2–3 calls after compiling.

## Results

| | jax 0.11.0 | jax 0.11.2 | jax 0.12.0.1 |
|---|--:|--:|--:|
| **Minimal example, 16 inputs of 9809 × 613** | | | |
| `vmap` (no loop) | 202 ms, 6.8 | 200 ms, 6.7 | 216 ms, 6.9 |
| `lax.map(batch_size=1)` | 201 ms, 6.6 | 203 ms, 6.6 | **1352 ms, 1.0** |
| `lax.scan` | 178 ms, 6.7 | 178 ms, 6.7 | **1341 ms, 1.0** |
| `lax.scan`, fully unrolled | 171 ms, 8.9 | 172 ms, 9.1 | 178 ms, 8.8 |
| Python loop of jitted calls | 245 ms, 6.5 | 243 ms, 6.6 | 244 ms, 6.5 |
| **`ionization_probability_batch`, 16 TIPTOE delays** | | | |
| `vmap` (`chunk_size=None`) | 630 ms, 7.6 | 660 ms, 7.5 | 687 ms, 7.5 |
| `lax.map`, chunk 4 | 705 ms, 6.6 | 717 ms, 6.8 | 733 ms, 6.9 |
| `lax.map`, chunk 1 (the CPU default) | 740 ms, 6.4 | 755 ms, 6.7 | **3293 ms, 1.0** |
| **README TIPTOE, 389 delays, warm signal** | 14.4 s, 8.2 | 15.3 s, 8.0 | **74.8 s, 1.0** |

The TIPTOE signal peaks (3.9277e-3) agree between jax 0.11.0 and 0.12.0.1 to 1e-13, relative.

## What it means

- In jax 0.12, code inside a compiled loop (`lax.map`, `lax.scan`) runs on one core. The same work outside a loop is unchanged. 0.11.2, the newest version below 0.12, is not affected.
- gasfir loops with `lax.map` over pulses (`ionization_probability_batch`, the rate batch) and over MCMC walkers, and the memory planner picks a chunk of 1 on a CPU. TIPTOE scans, batch fits and sampling therefore run about 5× slower on a CPU under 0.12.
- Fully unrolling the loop, or looping in Python over jitted calls, restores the cores. In the minimal example, chunks of 4 also ran on one core under 0.12, but inside gasfir's kernel they kept their cores, so how many cores a loop gets depends on what is inside it.
- None of these options changed it under 0.12: `xla_cpu_use_new_xtile_lowering`, `xla_cpu_use_thunk_runtime`, `xla_cpu_parallel_codegen_split_count`, `xla_cpu_enable_concurrency_optimized_scheduler`, `xla_cpu_experimental_enable_tiling_propagation`, `xla_cpu_multi_thread_eigen`. `xla_cpu_disable_new_fusion_emitters`, which 0.11 has, no longer exists in 0.12. The option that does is below.

gasfir 2.0.0 therefore required `jax < 0.12`.

## The cause, and the fix (2026-11-18)

XLA:CPU runs a loop whose body moves fewer bytes per step than `xla_cpu_small_while_loop_byte_threshold` as one sequential call, on one core. That suits tiny loops, where spreading the work over cores costs more than it saves. jax 0.12 raised the default from 1024 to 1e9 ([openxla/xla#50040](https://github.com/openxla/xla/issues/50040)), so every loop counts as small, including gasfir's, whose bodies are large. This was a deliberate change to speed up small loops, not a calculation bug: results are unchanged.

Since 2.0.1, importing gasfir sets the option back to 1024, the value jax 0.11 uses, when jaxlib is 0.12 or newer (`gasfir.resources.keep_loops_parallel`). A value of your own in `XLA_FLAGS` wins. Older jaxlib is left alone, because XLA aborts on an option it does not know.

Same machine and environments as above, nothing else heavy running, gasfir from the source at `a0501cc` plus this change. Each column is one run of the probe, which now also reports the first call ("first"). The second column sets jax 0.12's own default back by hand: `XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1000000000`.

| | jax 0.11.2 | jax 0.12.0.1, jax's default (1e9) | jax 0.12.0.1, gasfir's 1024 |
|---|--:|--:|--:|
| **Minimal example, 16 inputs of 9809 × 613** | | | |
| `vmap` (no loop) | 195 ms, 6.8 | 211 ms, 6.9 | 204 ms, 6.7 |
| `lax.map(batch_size=1)` | 213 ms, 6.1 | **1355 ms, 1.0** | 170 ms, 6.9 |
| `lax.scan` | 176 ms, 6.7 | **1344 ms, 1.0** | 202 ms, 6.1 |
| `lax.scan`, fully unrolled | 170 ms, 9.3 | 176 ms, 8.9 | 167 ms, 9.3 |
| Python loop of jitted calls | 252 ms, 6.3 | 246 ms, 6.5 | 238 ms, 6.6 |
| **`ionization_probability_batch`, 16 TIPTOE delays** | | | |
| `vmap` (`chunk_size=None`) | 661 ms, 7.5 | 680 ms, 7.5 | 628 ms, 7.5 |
| `lax.map`, chunk 4 | 712 ms, 6.9 | 927 ms, 5.6 | 693 ms, 6.7 |
| `lax.map`, chunk 1 (the CPU default) | 761 ms, 6.6 | **3243 ms, 1.0** | 762 ms, 6.4 |
| **README TIPTOE, 389 delays, warm signal** | 16.0 s, 7.4 | **75.2 s, 1.0** | 15.9 s, 7.7 |
| README TIPTOE, first call | 16.5 s | 75.3 s | 15.8 s |

The TIPTOE signal peak with gasfir's 1024 under jax 0.12 equals the one under jax 0.11.2 to all printed digits (3.927737695611833e-3); with jax's default it differs by 1e-13, relative.

[openxla/xla#52122](https://github.com/openxla/xla/issues/52122) reports that the 1e9 default also makes compiling large loops about 5× slower. These first calls do not show that: gasfir keeps compiled code in a cache between runs, so they may not include compiling.

gasfir 2.0.1 allows `jax < 0.13`. Each new jax minor version is to be checked with this probe before the limit moves, since XLA may rename the option.
