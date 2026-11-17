# Raven benchmark results

Rows are appended by `benchmarks/raven_bench.py`; see that file for what is
measured.  Workload: *pulses* two-cycle pulses, 400-1200 nm, 1e14 W/cm^2, Argon,
one shared grid, float64.  *time* = warm wall time for the whole batch (median).
*speed-up* = relative to the 1-core CPU row of the same pulse count in this file.
*host busy* = cores kept busy by this process during the timed runs.
*overlap* = (GPU batch with CPU work running meanwhile) / (both one after the
other); 0.5 = CPU work fully hidden, 1.0 = no overlap.

The 2026-10-16 CPU rows for 3-8 cores were removed: on the shared node the
pinned cores landed on hyperthread siblings, and throughput plateaued at ~5
busy cores (10.07 s for 5, 6, 7 and 8 cores alike).  The GPU rows were written
before the CPU reference existed; their speed-up was filled in afterwards.

| date | host | device | cores | pulses | chunk | time (s) | pulses/s | speed-up | host busy | overlap |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 2026-10-16 | ravg1126 | NVIDIA A100-SXM4-40GB | 1 | 100 | 16 | 0.111 | 903.8 | 444x | 0.01 | 0.51 |
| 2026-10-16 | ravg1126 | NVIDIA A100-SXM4-40GB | 18 | 100 | 16 | 0.111 | 902.0 | 444x | 0.01 | 0.51 |
| 2026-10-16 | ravc4047 | cpu | 1 | 100 | 10 | 49.236 | 2.0 | -- | 1.00 | -- |
| 2026-10-16 | ravc4047 | cpu | 2 | 100 | 10 | 24.710 | 4.0 | 2.0x | 2.00 | -- |
