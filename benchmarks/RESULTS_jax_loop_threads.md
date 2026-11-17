# jax 0.12 runs compiled loops on one CPU core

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
- No XLA option found restores the old behaviour. Options tried under 0.12: `xla_cpu_use_new_xtile_lowering`, `xla_cpu_use_thunk_runtime`, `xla_cpu_parallel_codegen_split_count`, `xla_cpu_enable_concurrency_optimized_scheduler`, `xla_cpu_experimental_enable_tiling_propagation`, `xla_cpu_multi_thread_eigen`. `xla_cpu_disable_new_fusion_emitters`, which 0.11 has, no longer exists in 0.12.

gasfir therefore requires `jax < 0.12` until its loops no longer depend on this.
