# Performance and numerical error

Two optimisations are **on by default** and together account for a ~2.3-2.9x
speedup over the legacy numba implementation on the same problem. Both trade a
little numerical accuracy for it, and this document says exactly how much, so
the trade is a decision rather than a surprise.

Everything here was measured on the Argon 51-pulse scan (`I = 1e14 W/cm2`,
2-cycle, CEP 0, 200-1200 nm every 20 nm), 88 CMA-ES evaluations, 4 free
parameters, instrumented in-process with before/after baselines.

---

## Summary

| configuration | per-evaluation | kernel work | vs legacy |
|---|---|---|---|
| legacy (numba), uniform dT=0.125 | 1593 ms | 146 M | — |
| JAX, uniform dT, no fast-math | ~1600 ms | 146 M | ~1.0x |
| JAX, uniform dT, fast-math | 1069 ms | 146 M | **1.49x** |
| JAX, spectral dT, no fast-math | 1055 ms | 87 M | **1.51x** |
| **JAX, both (the default)** | **556 ms** | **87 M** | **2.87x** |

The two are independent and compose: 1.49 x 1.51 = 2.25 predicted against 2.87
measured. The spread is run-to-run drift, so **2.3-2.9x is the honest range**.

---

## 1. XLA fast-math (default: on)

```python
import gasfir_jax          # sets XLA_FLAGS before the backend initialises
```

Legacy's numba kernel already compiles with `reassoc`, `arcp` and `nsz` — that is
the documented source of the 1e-8 floor in `test_equivalence.py`, and it is why
the port was **1.39x slower per valid kernel element** (22.1 ns vs 15.9 ns)
before this. Enabling the equivalent in XLA recovers it.

### Controlling it

| how | effect |
|---|---|
| `import gasfir_jax` | full set, on by default |
| `GASFIR_JAX_NO_FAST_MATH=1` | off |
| `XLA_FLAGS` already contains `xla_cpu_enable_fast_math` | your choice is left alone |
| `resources.enable_fast_math(safe=True)` | the conservative subset |

It must run **before the first computation**, because XLA reads `XLA_FLAGS` when
the backend initialises. Importing `gasfir_jax` before doing any JAX work is
enough; calling it later warns and does nothing.

### The flags, measured one at a time

| flag | probability error | speedup |
|---|---|---|
| `honor_nans=false` alone | **bit-exact** | 1.01x |
| `honor_infs=false` alone | **bit-exact** | 1.00x |
| `honor_division=false` alone | **bit-exact** | 0.99x |
| `honor_functions=false` alone | **bit-exact** | 1.00x |
| `enable_fast_min_max` alone | **bit-exact** | 0.99x |
| `enable_fast_math` (master) | 1.49e-13 | 1.06x |
| master + `nnan` | 1.49e-13 | 1.25x |
| master + `ninf` | 1.49e-13 | 1.38x |
| master + `arcp` | 1.49e-13 | 1.12x |
| master + approx transcendentals | 1.49e-13 | 1.11x |
| **master + all** (`FAST_MATH_FLAGS`) | 1.49e-13 | **1.51x** |

Two structural facts worth knowing:

- **The `honor_*` flags are inert on their own.** They only refine what the
  master switch enables, so there is no way to get a partial effect by picking
  one.
- **The master switch is where reassociation enters**, and XLA offers no way to
  disable reassociation while keeping the rest. It is close to all-or-nothing.

`FAST_MATH_FLAGS_SAFE` (master + `arcp` + approx functions + fast min/max) gives
**1.38x** of the 1.51x while leaving NaN and Inf semantics untouched. Use it if
you are working in a parameter regime this document has not checked.

---

## 2. Spectral dT selection (default: on)

```python
ds = build_dataset(table)                 # dT="auto"
ds = build_dataset(table, dT=0.125)       # pinned, legacy-snapped grid
ds = build_dataset(table, dT_target=1e-4) # auto, tighter accuracy
```

`dT` is chosen from each bucket's own pulses instead of being one number for the
whole dataset. `dT_required` scales as **lambda^0.409**, fitted to six
wavelengths with clean second-order convergence (p = 2.13 at every one):

| lambda | dT for 1e-3 relative error |
|---|---|
| 200 nm | 0.1386 |
| 400 nm | 0.1974 |
| 800 nm | 0.2560 |
| 1200 nm | 0.2824 |

A uniform `dT` must satisfy the **shortest** wavelength present, so on a
200-1200 nm scan it over-resolves the long-wavelength pulses by up to 2.3x — and
76 % of the work lives in the four longest-wavelength buckets. Per-bucket `dT` is
40 % less work at *better* accuracy (8.26e-4 against 8.95e-4).

**Legacy cannot do this.** Its `dT_val = min(cap, dT_val)` (`kernels.py:910`)
only ever decreases through the pulse loop, so one batch gets the finest value
any pulse needs.

### Which wavelength

The p90 cumulative-power percentile of `|E(omega)|`, from an FFT of `-dA/dt`.
Not the peak, not the carrier, and not the spectral edge — each was measured:

| estimator | behaviour |
|---|---|
| peak / centroid / p50 | track the **red** component of a two-colour field, under-resolve the blue by 1.2-1.4x |
| spectral edge (~p99) | over-corrects, mispredicts by 14 % on narrowband pulses (it moves with cycle count while the requirement does not) |
| **p90** | within 2 % on 800 + 400 nm, 3-8 % **conservative** on narrowband |

p90 errs toward over-resolving, which is the right direction:
under-resolving is a silent correctness failure, over-resolving only costs time.
On narrowband pulses `lambda_eff / lambda_nominal = 0.910`, constant across
200-1200 nm, so it reproduces the carrier where a carrier exists — and stays
defined for measured, chirped or synthesised fields, where `FWHM_OC` and "the
wavelength" do not exist.

`"auto"` also switches `exact_window=True`, necessarily: the law picks
`dT = dt/m` with **odd** `m` (9, 7, 6 all occur), and in legacy integer-snapped
mode only even `m` is safe. Odd `m` leaves the integer-truncated `t_min` on a
half-lattice point, `nmin` rounds, and every gathered field lands up to `dT/2`
from where `t_grid` says the ionization moment is. `exact_window` derives
`t_grid` *from* the lattice and is safe for any `m`.

---

## 3. Memory and batching (automatic)

`resources.plan_kernel` sizes chunks from the machine rather than from a
constant. The premise is that the three parallel axes consume **different**
resources:

| axis | parallelises | consumes |
|---|---|---|
| `t`/`T` | the `(n_T, n_t)` array | cores / SMs, inside one op |
| pulses | `vmap` within a bucket | memory |
| outer (CMA population, MCMC walkers) | independent items | memory, or whole devices |

**Cores are consumed by the innermost axis alone.** One pulse on a 1M-element
grid exposes ~10^6-way parallelism against ~10 cores, so XLA saturates a CPU on
that array by itself; batching pulses or walkers adds no usable threads there,
only footprint. So the outer axes are driven by memory and device count, never
by core count: outer across devices, pulses within a device, cores left to XLA.

Forward-mode AD is accounted for: `jacfwd` holds `1 + n_params` copies of the
working set. Ignoring that is not a small error — chunk 2 on a 6.34 M grid is
3.2 GB primal but **19.5 GB** under a 5-parameter Jacobian, against 16 GB of RAM.
`jacobian_mode()` therefore switches to a column-by-column Jacobian (peak 2x
instead of `1+n`x, same total arithmetic) when the batched form would not fit,
and stays batched on a large node or GPU where it does.

Overridable: `GASFIR_JAX_MEM_BUDGET`, `_MEM_FRACTION`, `_BYTES_PER_ELEMENT`,
`_PULSE_CHUNK`, `_OUTER_CHUNK`. SLURM-aware.

### 3a. Calibrate before a long run (clusters)

Every chunking decision above scales with one number, `BYTES_PER_KERNEL_ELEMENT
= 256`, which was *counted from the source and never measured*. It is documented
as pessimistic; it is not. Measured here, a columnwise Jacobian planned at 3.2 GB
reached **4.8 GB RSS**.

That direction of error is the expensive one. Over-predicting costs throughput;
under-predicting over-commits and the job is killed — on a cluster, after the
queue wait. So on any machine whose memory model has not been checked, measure
it first:

```bash
PYTHONPATH=src python benchmarks/scan_retrieval.py --medium H --calibrate
```

`resources.calibrate_bytes_per_element(probe, grid_elements, n_tangents)` runs a
probe twice — the first call is discarded because it includes XLA compilation,
whose transient allocations are not steady-state cost — samples peak RSS from a
thread, and derives `(peak - baseline) / (grid_elements * (1 + n_tangents))`.

Details that matter:

- **RSS, not a JAX figure.** RSS is what the OOM killer and the cgroup
  accountant look at. On CPU `device.memory_stats()` returns nothing useful.
- **Sampled from a thread.** XLA allocates and frees inside a single call, so the
  peak is a transient that a before/after comparison cannot see.
- **Probe the smallest bucket**, so calibration cannot itself be what exhausts
  memory, and probe *with a tangent* too — AD is the phase that actually runs
  out, and it need not scale exactly as `1 + n_tangents`. Adopt the larger.
- **Safety factor 1.25** by default, because the two error directions are not
  symmetric.
- **A non-positive measurement is discarded**, not trusted. The allocator can
  return memory to a pool between samples; believing that would set the cost to
  ~0 and plan an unbounded chunk — the exact failure being avoided.

### 3b. cgroup limits

`SLURM_MEM_PER_NODE` / `_PER_CPU` are honoured, but SLURM often enforces `--mem`
through a **cgroup without exporting them**. In that case the old fallback read
`psutil.virtual_memory().available`, which reports the *node's* free memory: a
job limited to 8 GB on a 512 GB node would budget from 512 GB and be killed long
before it noticed. `_cgroup_memory_limit()` now reads `memory.max`/`memory.high`
(v2, walking up to the root since the limit is often on the job rather than the
step) and `memory.limit_in_bytes` (v1), takes the tightest, and binds when it is
below what psutil reports. Precedence: explicit `GASFIR_JAX_MEM_BUDGET` > SLURM
> cgroup > psutil > `sysconf` total.

One thing calibration does **not** fix: the plan is decided once and frozen.
`chunk_size="auto"` is resolved at `jax.jit` trace time and baked into
`lax.map(batch_size=...)`, and `jacobian_mode` is decided once per phase. So a
run that becomes memory-starved later does not adapt — it dies. Calibration makes
the one-shot decision *correct*, not dynamic.

---

## 4. Numerical error

### What the defaults cost

| source | worst observed error in the probability |
|---|---|
| fast-math | **1.37e-6** |
| spectral dT at `dT_target=1e-3` | ~1e-3 (that is the target) |
| both | dominated by the dT target |

The **dT target dominates by three orders of magnitude**. Fast-math is not the
accuracy-limiting choice; the grid is. If you need better than 1e-3, tighten
`dT_target` — that is the knob that matters.

### Where the fast-math error lives

It is **parameter-dependent**, and 1.37e-6 is the worst over 31 points spanning
the Argon search box, not a typical value:

| point | 200 nm | 800 nm |
|---|---|---|
| nominal (`a0=16.4, a1=4.4, a2=2.8, a3=2.6, a4=0`) | 7.5e-15 | 1.5e-13 |
| `a1 = 0.5` (its resolution floor) | 6.7e-13 | 3.6e-10 |
| `a4` straddling -1.5 | < 1e-10 | < 1e-10 |
| **`a3 = -5`** (lower bound) | 4.7e-14 | **1.37e-6** |

Negative `a3` turns the `xi2` damping term into anti-damping, so there is more
cancellation for reassociation to disturb. Quoting the nominal 1e-13 as "the"
error would be wrong by seven orders.

In chi2 terms a 1.4e-6 relative change in the model is ~1.4e-4 sigma at
`relative_sigma = 1e-2`, against a red-chi2 of ~280. Negligible for fitting.

### The rate looks catastrophically wrong, and is not

With fast-math the T-integral's output shows **relative errors up to 340** at
individual ionization moments. That is real and it does not matter:

```
rate_800 worst point:  reference +1.31e-24   fast-math -5.54e-23
                       that point is 1.85e-20 of the peak rate
max ABSOLUTE difference 6.3e-17  =  9e-13 of peak
271/593 points exceed 1e-6 relative -- all with |rate| < 4.4e-8 of peak
```

Those are exponentially-dead-tail points where the true rate is zero: the
**reference itself carries 250 negative entries there**, because they are
quadrature residue rather than signal. Fast-math reshuffles noise at the 1e-24
level and the sign flips. Nothing downstream sees it, because the `t`-integral
weights those points by essentially nothing.

The distinction between *relative error on a dead tail* and *error in the
observable* is the whole of the fast-math accuracy story. Judge it on the
probability.

### What was verified to survive

- **The golden/equivalence suite passes with fast-math on**, including
  `test_grid_matches_legacy` and the tolerances that were set from *legacy's*
  fast-math floor.
- **Gradients.** `jacfwd` stays finite and matches central differences to
  2.3e-6 (that is the FD truncation error at `h = 1e-6`, not a `jacfwd` defect).
  The double-`where` guards around the `T = 0` singularity and the `1/dphi**2`
  branch hold under `nnan`.
- **Non-finite detection.** `a4 = -5` genuinely overflows, and it still reports
  as non-finite with `honor_nans=false`: 1 non-finite point under both settings.
  `run_global_search`'s guard keeps working.

### The risk that remains

`honor_nans=false` tells the compiler NaNs do not occur, and this kernel
deliberately relies on NaN-safe patterns — the double-`where` idiom exists
precisely so a discarded branch's `inf`/`NaN` cannot poison a gradient. Every
test run survived it, including the overflow guard and the gradient path, but
**"no observed failure" is weaker than "cannot fail"**, and a parameter regime
outside the sweep above could expose it.

If that matters for your use, `resources.enable_fast_math(safe=True)` keeps
1.38x of the 1.51x with IEEE special-value semantics intact.

### Accuracy floors that are not our doing

Independent of any of the above:

- **1e-8 vs legacy**, from legacy's own fast-math licensing reassociation that
  XLA does not reproduce. Documented in `test_equivalence.py`; bit-identity was
  never the target.
- **float64 is mandatory.** The kernel differences large cumulative integrals
  divided by small `T`; float32 destroys it. `jax_enable_x64` is set on import
  and should not be turned off.

---

## 5. Reproducing any of this

```bash
# dT scaling law and the convergence ladder behind lambda^0.409
PYTHONPATH=src python benchmarks/probe_dT_wavelength_scaling.py

# the p90 choice: two-colour under-resolution, narrowband over-correction
PYTHONPATH=src python benchmarks/probe_two_colour.py

# largest dT meeting a target, per wavelength
PYTHONPATH=src python benchmarks/probe_base_dT.py

# stage-by-stage cost of one evaluation
GASFIR_BENCH_N=20 PYTHONPATH=src python benchmarks/profile_hotpath.py
```

**Measurement protocol.** Wall-clock ratios between two processes on one machine
are not usable — drift reaches 2x, and a heavyweight run leaves the machine
warmer for its successor. Every incorrect performance number in this project's
history came from that, and every one was corrected by in-process instrumentation
with before/after baselines. If you benchmark this code, instrument inside one
process and report the baseline drift.
