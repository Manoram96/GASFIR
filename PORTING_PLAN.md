# GASFIR → JAX: porting analysis and plan

Baseline: snapshot of `gasfir` v1.0.2 at upstream commit `0416be5`, imported as commit `7c873b0`.

## Status

| Phase | State |
|---|---|
| **P0** Scaffold, x64, golden data | **done** |
| **P1** Units, pulses as pytrees, autodiff fields | **done** — and §7.1 validated, so §2.7 is retired and the closed forms are deleted |
| **P2** Quadrature (`IOF` + Simpson), gradient-safe | **done** — two legacy bugs found, see `DIVERGENCES.md` |
| **P3** GASFIR kernel, merged linear+circular, tensor `n_pol` | **done** |
| **P4** Autodiff hardening (`jacfwd`, `vmap`, `checkpoint`) | partial — `jacfwd`/`vmap` in place and benchmarked; `checkpoint` and chunking not yet |
| **P5** Inference (`optimistix` LM, `blackjax` NUTS) | not started |
| **P6** exact-SFA, QS/ADK/Tong–Lin, `DataPulse` | not started |
| **P7** Docs, release | deferred by request |
| **P8** Crystal tensors, differentiable orientation | not started |

Measured on an M4 (CPU), 0.35 M-element kernel: Layer 1 precompute 11.7 ms
(once), Layer 2 contraction 0.12 ms, Layer 3 kernel 4.1 ms per parameter
update. `n_pol` = 1 / 2 / 3 → 4.1 / 6.9 / 8.9 ms. For 8 parameters × 16 pulses,
`jacfwd` costs 759 ms against 726 ms for an equivalent central-difference
Jacobian and 7915 ms for `jacrev` — confirming the forward-mode choice of §2.9.

Deliberate differences from legacy are recorded in `DIVERGENCES.md`.

---

## 0. Why this port, and what it actually buys

The stated motivation is **autodiff for efficient convergence against input data**. It is worth being
precise about where the gain comes from, because it is *not* mainly raw forward-pass speed.

### 0.1 The current cost model

The retrieval pipeline (`retrieval.py:1798` `retrieve()`) is three gradient-free phases:

| Phase | Method | Model evaluations |
|---|---|---|
| Global | CMA-ES (`cma_maxiter=10_000`) or DE (`de_maxiter=1000`, `popsize=15`) | ~10⁴ |
| Local polish | `lmfit` `least_squares` with **numerical** Jacobian | ~(n_par+1) per LM step |
| Uncertainty | `emcee` affine-invariant, `32 walkers × 3000 steps` | ~10⁵ |

Each "evaluation" is `get_diabatic_ionization_probability_batch` over the whole pulse set.
Everything above is finite-difference or derivative-free.

### 0.2 What autodiff changes

Shape of the problem: **n_params ≈ 5–8** varied (`a0, a1, a2, a3, a4, a5, a6, αPol, m_eff`),
**n_residuals ≈ 10²–10³** (one per pulse, plus QS points).

- **n_params ≪ n_residuals ⇒ forward-mode wins.** `jax.jacfwd` of the residual vector costs
  ~n_params JVP passes and can be `vmap`-ed into essentially *one* batched pass. That is an exact
  Jacobian at roughly the cost of the finite-difference Jacobian LM already pays — but exact, so
  Levenberg–Marquardt actually converges quadratically instead of stalling on FD noise.
  Forward-mode also has **no reverse tape**, which matters (see §2.9).
- **MCMC is the big one.** Replacing `emcee` with gradient-based **NUTS** (`blackjax`/`numpyro`)
  typically buys 1–2 orders of magnitude in effective samples per model evaluation for a
  5–10-dimensional correlated posterior. This is where the wall-clock win lives.
- **Gradients w.r.t. the *pulse*, not just the kernel parameters.** Today impossible. If `CosNPulse`
  becomes a JAX pytree, `∂P/∂(intensity, CEP, FWHM, τ₀)` falls out for free — that opens
  pulse-characterisation retrieval and TIPTOE inversion, which is arguably a bigger scientific win
  than faster fitting.
- **`vmap` replaces the hand-rolled batch machinery.** `precompute_pulse_batch` +
  `numba.typed.List` + `prange` (`kernels.py:811–970`) collapses into a `vmap` over a stacked pytree.

### 0.3 Honest caveats — read these before committing

1. **This machine is an Apple M4.** `jax-metal` is experimental and does **not** reliably support
   float64, which this code cannot do without (§2.1). In practice you will run **JAX on CPU** locally.
   Numba is already an excellent CPU backend here. **Expect the JAX forward pass to be comparable or
   initially slower than Numba on this laptop.** The speedup story is: exact gradients, plus GPU
   portability for the MPCDF cluster.
2. **Numba's `cache=True` amortises compilation across processes; JAX does not by default.** JAX's
   persistent compilation cache must be switched on explicitly, or every fresh Python process pays
   the XLA compile again.
3. **The kernel matrix is `(T_grid × t_grid)`.** For an 800 nm 6-cycle pulse: `T` ≈ 4000 points at
   `dT=0.25`, `t` ≈ 500 at `dt=2` → ~2×10⁶ complex128 = 32 MB per array, ×2 arrays (`f0`, `phase0`).
   Numba streams this scalar-wise; JAX materialises it. Batched over 100 pulses that is 6.4 GB.
   Memory management is a real design constraint, not an afterthought (§2.9).
4. **`fastmath` has no JAX equivalent.** The current kernels lean on aggressive LLVM fast-math flags
   (`kernels.py:54–62`). XLA's fusion is different. Bitwise agreement with legacy GASFIR is
   *not achievable*; the equivalence tests must target physics tolerances, not bit-identity (§4).

---

## 1. Module inventory

| File | LOC | Role | Port difficulty | Principal blocker |
|---|---:|---|---|---|
| `kernels.py` | 1114 | GASFIR + exact-SFA kernel, probability, batch driver | **Hard** | Numba scalar loops, index arithmetic, `simpson` |
| `pulse.py` | 1372 | Pulse class hierarchy, TIPTOE, `DataPulse` | **Hard** | `CubicSpline`, hash-keyed mutable cache, must become pytree |
| `cosN_envelope_analytical.py` | 1073 | Closed-form ∫A, ∫A², ∫E² for cos⁸ envelope | **Medium** | Mechanical `np`→`jnp`, but removable singularities (§2.7) |
| `utils.py` | 1147 | `IOF` quadrature, units, FFT, momentum grid | **Mixed** | `IOF` branch (§2.3); ~40% is dead/plotting code |
| `retrieval.py` | 2171 | DE/CMA → LM → emcee pipeline, plots, LaTeX | **Rewrite** | Entire optimiser layer is replaced, not ported |
| `kernels_circ.py` | 606 | Circular-polarisation variant of `kernels.py` | **Hard** | Near-duplicate of `kernels.py` — should be *merged*, not ported |
| `fitting.py` | 229 | lmfit residual closures | **Rewrite** | lmfit goes away |
| `_parameter_store.py` | 314 | JSON parameter persistence | **Trivial** | Pure Python, port as-is |
| `_atomic_data.py` | 298 | Ionisation potentials lookup | **Trivial** | Pure data |
| `josn_handler.py` | 107 | JSON helpers (note: filename typo) | **Trivial** | — |
| `old_modules/` | 2934 | Superseded code | **Delete** | Not carried forward |

**Total live physics to port: ~5300 LOC. Total to delete outright: ~3400 LOC.**

### 1.1 Things to fix rather than faithfully reproduce

Found while reading; these are latent defects, not intentional physics:

- **`kernels.py:555` — `json.loads` is called but `json` is never imported.** The
  `isinstance(t_grid, str)` branch raises `NameError`. Dead in practice; drop the branch.
- **`kernels.py:24` — `warnings` imported, used only inside a commented-out block** (`:786`).
- **`kernels.py:653–654`** — `rate = np.real(tmp)` then `assert np.all(abs(np.imag(rate)) <= 1e-10)`.
  `np.imag` of an already-real array is identically zero, so the assertion is vacuous. The intended
  check was presumably on `tmp` before taking the real part.
- **`pulse.py:455` and `:549`** — `timeGrid = self.get_tgrid(dt=0.125)` is computed and never used
  in `_cummulative_vector_potential_squared`.
- **`kernels.py:260`, `utils.py:511`** — decorated `@njit(parallel=False)` yet use `prange`
  internally, so `prange` silently degrades to `range`. Either intentional (outer `prange` at
  `:811` provides the parallelism) or a leftover; worth confirming which before matching behaviour.
- **`pulse.py:1051`** — `result * E0 / max(abs(result))` renormalises against the *sampled* maximum,
  so the returned peak intensity depends on the requested time grid. Non-deterministic API.
- **`utils.py:787`** — `plt.plot` inside `integrate_oscillating_function_splined`, but `matplotlib`
  is never imported in `utils.py`. That function is documented as unused/experimental — delete it
  along with `calculate_c` / `calculate_expression*` (~200 LOC).

---

## 2. The hard technical problems

This section is the substance of the port. Each item is a place where a naive `import jax.numpy as jnp`
substitution produces silently wrong numbers or `NaN` gradients.

### 2.1 float64 is mandatory

JAX defaults to **float32**. This code cannot tolerate that: `Kernel_jit_helper` computes
`DelAbar = (intA[tp] − intA[tm]) / (2T)` — a difference of two large cumulative integrals divided by a
small `T`. The author already fought this (`utils.py:562–583`, `safe_diff_linear`/`safe_diff_squared`,
"prevent catastrophic cancellation").

```python
# must run before any jax.numpy import touches a device
import jax
jax.config.update("jax_enable_x64", True)
```

Enforce it in `__init__.py` **and** add a test that asserts `jnp.zeros(1).dtype == jnp.float64`, so a
silent downgrade (which would look like a plausible-but-wrong physics result) fails loudly instead.

### 2.2 Static shapes vs. differentiable pulse parameters — *the key architectural decision*

Grid construction is currently derived from the pulse:

```python
# kernels.py:449-472
dt  = min(np.round(np.diff(t), 4))
dT  = min(np.diff(T))
n   = int(dt // dT)
N   = int(a1_injection // dT) + 1
Ti_ar = (T // dT).astype(np.int64)
```

`a1_injection` comes from `pulse.get_time_interval()`, i.e. from `tau`, i.e. from **FWHM** — a
quantity we want to differentiate with respect to. Under `jit`, array shapes must be static, so
`FWHM` as a traced value would force a recompile per pulse and make `∂/∂FWHM` impossible.

**Proposal — separate the grid from the physics:**

- A `Grid` object holding *static* `(n_t, n_T, dt, dT)`, chosen once from the **widest** pulse in the
  batch (or set explicitly by the user).
- Pulses evaluated on that fixed grid, with a smooth mask for the support region rather than a hard
  `np.where(|t| <= tau, ...)` truncation.
- All pulse parameters (`A0, w0, tau, cep, t0`) become **traced leaves of a pytree** → fully
  differentiable, zero recompiles across a parameter sweep.

This also fixes a current inefficiency: `precompute_pulse_batch` (`kernels.py:908–918`) picks `dt`/`dT`
per pulse from wavelength, so every distinct wavelength gets its own grid. Under `vmap` that is
impossible anyway — a common padded grid is *required*, not merely convenient.

### 2.3 The branch inside `IOF` — the #1 NaN-gradient trap

`utils.py:511–559`, the oscillatory-integral quadrature, is the numerical heart of the code:

```python
if abs(dphi.real) < phase_step_threshold:
    Z = (0.5*(f1+f2) + 0.125j*dphi*df) * exp(0.5j*(phi1+phi2))     # Taylor branch
else:
    Z = (1/(dphi*dphi)) * (exp(1j*phi1)*(df - 1j*f2*dphi) - ...)   # exact branch
```

In JAX this must become `jnp.where`. **A naive `jnp.where` gives correct values but `NaN` gradients.**
When `dphi → 0`, the *unselected* exact branch evaluates `1/dphi²` → `inf`; reverse/forward-mode then
computes `0 × inf = NaN` and poisons the gradient. This is the single most likely source of
"it runs, the gradient is NaN, and nobody knows why."

**Fix — the double-`where` idiom:** sanitise the input to the dangerous branch *before* it is
evaluated, so its derivative is finite even where it is discarded.

```python
safe_dphi = jnp.where(is_small, jnp.ones_like(dphi), dphi)   # never 0 in the exact branch
Z = jnp.where(is_small, taylor(dphi), exact(safe_dphi))
```

Then verify with `jax.test_util.check_grads` **specifically on inputs straddling the threshold** —
this needs its own dedicated test, not incidental coverage.

The same pattern recurs at:
- `utils.py:641` — `E_odd[mask] = (1 − cos x)/x`, singular at `x = 0`
- `kernels.py:622` — `field = field[cond]` boolean-mask compaction (data-dependent shape → must
  become masked arithmetic)
- `pulse.py:341, 354, 736, 752` — `np.where(|t| <= tau, expr, 0.0)`

### 2.4 Numba scalar loops → vectorised gather

`Kernel_jit_helper` (`kernels.py:260–348`) is a doubly-nested scalar loop with integer index
arithmetic and bounds guards. The JAX form:

```python
tj = N + nmin + jnp.arange(n_t) * n            # (n_t,)
tp = tj[None, :] + Ti_ar[:, None]              # (n_T, n_t)
tm = tj[None, :] - Ti_ar[:, None]
valid = (tp >= 0) & (tp < EF.size) & (tm >= 0) & (tm < EF.size)
EFp = jnp.take(EF, tp, mode="clip")            # clip, then mask — never let OOB reach the math
...
f0 = jnp.where(valid, f_term, 0.0)
```

Two subtleties:
- **`mode="clip"` is mandatory.** JAX's default out-of-bounds behaviour on gather silently clamps but
  its *scatter* gradient drops OOB updates; combined with `where`-masking this is correct, but only
  if the masking happens *after* the gather and the clipped values are finite.
- **The `T == 0` special case** (`kernels.py:292–312`, `term0 = 1/a1`) is a distinct algebraic branch.
  Handle it as a masked-in separate expression, again with the double-`where` guard, since the general
  branch computes `1/(T²+a1²)` which is fine at `T=0` — but `term0` differs.

### 2.5 SciPy dependencies that have no JAX equivalent

| Used at | Function | Replacement |
|---|---|---|
| `pulse.py:1154, 1164, 1165` | `scipy.interpolate.CubicSpline` | `interpax` (JAX-native, differentiable) or hand-rolled natural cubic spline. **Needed for `DataPulse` and every experimental-pulse workflow.** |
| `utils.py:955` | `scipy.integrate.cumulative_simpson` | ~20-line `jnp.cumsum`-based Simpson; must match legacy's `initial=0.0` edge handling exactly |
| `kernels.py:719, 780` | `scipy.integrate.simpson` | same, non-cumulative |
| `pulse.py:11` | `scipy.special.sici` | **imported but never used** — drop |
| `kernels.py:107` | `scipy.special.factorial, gamma` | only in ADK path (`adk_rate`), operates on *static* quantum numbers → can stay NumPy/host-side |
| `utils.py:841` | `np.fft` in `FourierTransform` | `jnp.fft`, but the function has data-dependent `while` loops sizing `N_fft` → keep host-side, it is diagnostic only |

`interpax` is the pragmatic choice for splines — it exists precisely for this, is differentiable, and
avoids reimplementing tridiagonal solves. Worth an early spike to confirm it matches `CubicSpline`'s
`bc_type="natural"` to ~1e-12.

### 2.6 The pulse cache is fundamentally incompatible with tracing

`pulse.py:19–43` caches results in a dict keyed by `hashlib.sha1(arr.tobytes())`. Under `jit`, `t` is a
tracer with no `.tobytes()` → immediate failure. Even if it worked, mutable per-instance state makes
`Pulse` an invalid pytree.

**Replacement:** pulses become frozen dataclasses registered as pytrees
(`jax.tree_util.register_dataclass` or `equinox.Module`). Field-array precomputation happens once, in
a pure function returning a `PulseArrays` pytree; JAX's own `jit` cache then does the memoisation the
hash-cache was hand-rolling. Cleaner *and* faster.

`equinox` is worth serious consideration here — it gives pytree-dataclasses with inheritance, which
maps directly onto the existing `Pulse` ABC hierarchy (`CosNPulse`, `EllipticalCosNPulse`,
`flatTopPulse`, `SumOfPulses`, `DataPulse`, `_DelayedPulse`) with minimal restructuring.

### 2.7 Removable singularities in the cos⁸ closed forms

`cos8_int_A` (`cosN_envelope_analytical.py:86`) contains denominators of the form
`(π² − θ²)`, `(−4π² + θ²)`, `(−9π² + θ²)`, `(−16π² + θ²)` where `θ = w0·τ`.

These vanish when the pulse duration hits `τ = kπ/w0` — i.e. **exact half-integer optical-cycle
durations**. The limits are finite (the singularities are removable), but:
- the *values* are already numerically fragile near those points, and
- the **gradients w.r.t. `w0` and `τ` will be `NaN`** there, which now matters because `w0` and `τ`
  become differentiable parameters.

This needs an explicit audit of every denominator in the 1073 lines, `where`-guarded series expansions
near each pole, and a targeted test sweeping `τ` across `kπ/w0` for `k = 1…4`. **This is the most
tedious single item in the port and the easiest to underestimate.**

> **Superseded by §7.1.** If the cumulative integrals are obtained by quadrature on the dense grid
> instead of from these closed forms, this entire problem disappears along with all 1073 lines. See
> §7.1 — that is now the recommended route, with the closed forms retained only as a *test oracle*.

### 2.8 Data-dependent shapes

Anything whose *output size* depends on *values* cannot be jitted:

- `utils.py:409–433` `find_zero_crossings` — builds a Python list, returns variable length.
  Used by the `filterTreshold` path (`kernels.py:755–772`).
- `utils.py:815–838` `get_momentum_grid` — `np.unique`, `int(np.log2(...))`, `max(15, ...)`; grid size
  depends on pulse energy. Needed by exact-SFA.
- `kernels.py:622` — `field = field[cond]`.

**Policy:** these stay as host-side NumPy *setup* code producing static shapes, called outside `jit`.
The `filterTreshold` feature should be reframed as "caller supplies the window", which it effectively
already is.

### 2.9 Memory: forward-mode is not just faster here, it is *necessary*

Reverse-mode AD over the `(n_T × n_t)` kernel matrix stores every intermediate. With ~2×10⁶ complex
elements and ~10 intermediates per element, one pulse's backward pass is O(GB). Batched, it is
untenable on a laptop.

**Therefore: `jacfwd`, not `jacrev`, for the residual Jacobian.** This is also the mathematically
right choice given n_params ≪ n_residuals (§0.2) — the two arguments happily agree. Where reverse-mode
is unavoidable (a scalar χ² objective for NUTS), use `jax.checkpoint` on the per-pulse kernel
evaluation to trade recomputation for memory.

Concretely, the recommended composition:

```python
residuals = jax.jit(jax.vmap(single_pulse_residual, in_axes=(None, 0)))  # params, pulses
jacobian  = jax.jit(jax.jacfwd(residuals))                               # (n_pulses, n_params)
```

### 2.10 Complex autodiff conventions

The kernel is complex throughout (`f0`, `phase0`, `term0`, `T_saddle`), with the physical observable
being `2·Re[∫ f·e^{iφ} dT]`. JAX handles ℂ→ℝ correctly, but two conventions bite:

- `jax.grad` of a complex-output function requires `holomorphic=True`, and **the GASFIR kernel is not
  holomorphic** (it takes `Re[·]`, `abs(·)`).
- The rule that works: keep every *parameter* real, let intermediates be complex, and ensure the
  *final output is real* before differentiating. Then standard `grad`/`jacfwd` is correct with no
  flags. The code already has this structure — preserve it deliberately rather than by accident.
- `T_saddle` in the QS limit (`kernels.py:625–632`) is explicitly complex and involves
  `np.sqrt(...)` of a quantity that must stay positive. Guard the branch cut: `jnp.sqrt` of a negative
  real returns `NaN`, not the complex root, unless the input is cast complex first.

### 2.11 `m_eff`, `E_g` and the parameter container

`KernelParams` (`kernels.py:66–104`) is a `NamedTuple` with defaults — which is *already* a valid JAX
pytree. Pleasant surprise: this part ports nearly unchanged. Two adjustments:
- `div_theta`/`div_p` are **grid-resolution** knobs, not physics — they must move out of the traced
  parameter tuple into static grid config, or every resolution change triggers a recompile.
- `T_thresh` likewise (currently unused — the branch at `kernels.py:313` is commented out).

---

## 3. Proposed architecture

```
src/gasfir_jax/
├── __init__.py            # enables x64 FIRST, then re-exports public API
├── units.py               # AtomicUnits — pure, port verbatim from utils.py:15-355
├── grids.py               # NEW: static Grid/TimeGrid config objects (§2.2)
├── pulses/
│   ├── base.py            # Pulse as equinox.Module / registered pytree
│   ├── cosn.py            # CosNPulse, EllipticalCosNPulse
│   ├── analytic.py        # cos8 closed forms, pole-guarded (§2.7)
│   ├── flattop.py         # flatTopPulse, FlatFrequencyPulse
│   ├── composite.py       # SumOfPulses, DelayedPulse, TIPTOE
│   └── data.py            # DataPulse (needs the differentiable spline)
├── quadrature.py          # IOF with double-where guards (§2.3), Simpson, cumulative Simpson
├── kernel.py              # GASFIR kernel — vectorised, merged linear+circular (§1)
├── sfa.py                 # exact-SFA kernel
├── quasistatic.py         # QS limit, ADK, Tong–Lin
├── observables.py         # rate(t), probability, vmap batch driver
├── inference/
│   ├── residuals.py       # pure residual fns, jacfwd-ready
│   ├── optimise.py        # optimistix/jaxopt LM + optax
│   └── mcmc.py            # blackjax NUTS
├── parameters.py          # port of _parameter_store.py (unchanged)
└── atomic_data.py         # port of _atomic_data.py (unchanged)
```

**Merge `kernels.py` and `kernels_circ.py`.** They are ~85% duplicated. Under JAX the polarisation
difference is a shape difference (scalar vs. 2-vector field components) that `vmap`/broadcasting
handles naturally. Carrying two copies forward would double the porting *and* the testing work for
no benefit.

### 3.1 Dependency changes

| Drop | Add |
|---|---|
| `numba` | `jax`, `jaxlib` |
| `lmfit`, `asteval`, `uncertainties` | `optimistix` (or `jaxopt`) — LM with exact Jacobian |
| `emcee`, `h5py`, `corner` | `blackjax` — NUTS; `arviz` — diagnostics + corner plots |
| `cma` | (global search largely unnecessary with exact gradients + multistart) |
| `scipy.interpolate` | `interpax` — differentiable splines |
| — | `equinox` — pytree dataclasses (optional but recommended) |
| — | `chex` — shape/dtype assertions in tests |

`scipy` stays as a *test* dependency: the reference implementations for `simpson`/`CubicSpline`
equivalence checks.

### 3.2 Environment

You use miniconda, so the deliverable is a rewritten `environment.yml`:

```yaml
name: gasfir_jax
channels: [conda-forge]
dependencies:
  - python=3.12
  - numpy>=1.26,<3
  - scipy>=1.15          # tests + host-side setup only
  - pandas>=1.5
  - pip
  - pip:
      - jax[cpu]>=0.4.35   # CPU on M4; swap for jax[cuda12] on the MPCDF cluster
      - equinox
      - optimistix
      - blackjax
      - interpax
      - arviz
```

Two notes specific to your setup:
- `jax` is on conda-forge, but the pip wheels track releases faster and the `[cuda12]` extra is
  pip-only — a hybrid conda-env-with-pip-jax is the least painful arrangement for a project that has
  to run on both an M4 laptop and a CUDA cluster.
- Do **not** install `jax-metal`. It cannot do float64 (§0.3, §2.1) and will produce quietly wrong
  physics.

---

## 4. Test strategy: numerical equivalence with legacy GASFIR

This is the part that makes the port trustworthy, and it deserves as much design as the code.

### 4.1 Bit-identity is not the target

Legacy GASFIR runs with aggressive LLVM fast-math (`reassoc`, `arcp`, `nsz` — `kernels.py:54–62`),
which licenses the compiler to reassociate floating-point operations. XLA fuses differently. **The two
implementations will not agree to the last bit and it would be a mistake to demand it.** Tolerances
must be set per tier from physics, and each one justified in a comment.

### 4.2 Golden-data harness

Rather than requiring `numba` and `jax` in the same environment forever (they coexist fine, but it
couples the envs), generate a frozen reference **once**:

```
tests/golden/
├── generate.py          # runs ONLY against legacy gasfir; pinned to upstream 0416be5
├── fields.npz           # A, E, ∫A, ∫A², ∫E² on fixed grids, several pulse configs
├── kernel_matrices.npz  # f0, phase0 for GASFIR + exact_SFA
├── rates.npz            # rate(t) curves
├── probabilities.npz    # scalar P for a grid of (λ, I, CEP, FWHM) × parameter sets
├── qs_rates.npz         # quasi-static, incl. ADK and Tong–Lin
└── MANIFEST.json        # legacy commit, versions, host, date, tolerances
```

`generate.py` runs in a **separate `gasfir_legacy` conda env** and is *not* part of normal CI. The
`.npz` files are committed. This makes equivalence tests fast, hermetic, and reproducible, and it
means a legacy regression can never silently redefine "correct".

Keep an *optional* `--live-legacy` pytest flag that imports legacy `gasfir` directly for the rare case
of debugging a discrepancy interactively.

### 4.3 Test tiers

**Tier 0 — infrastructure.** float64 actually enabled; no accidental float32 anywhere
(`chex.assert_type`); every public function is `jit`-able; no host-callback fallbacks.

**Tier 1 — pulse fields.** `A(t)`, `E(t)`, `∫A`, `∫A²`, `∫E²` against `fields.npz`.
Target `rtol=1e-12` — these are closed-form expressions, any larger deviation is a transcription
error. Cover: several wavelengths (140/400/800/2000 nm — note the 140 nm branch at `kernels.py:749`),
CEP ∈ {0, π/4, π/2}, FWHM ∈ {0.1, 3, 6, 30} cycles, and **explicitly τ near kπ/w0** (§2.7).
Also: `E(t) == −dA/dt` verified by `jax.grad` — a self-consistency check legacy could not perform.

**Tier 2 — quadrature.** `IOF` against `integrate_oscillating_function_jit` on the same
`(X, f, phi)`. Include inputs deliberately straddling `phase_step_threshold=1e-3` in both directions.
Target `rtol=1e-10`. Plus an analytic case: `∫ e^{iωx} dx` over a known interval, where the exact
answer is available independent of both implementations.

**Tier 3 — kernel matrices.** `f0`, `phase0` elementwise vs. `kernel_matrices.npz`, `rtol=1e-9`.
Compare `phase0` as `exp(phase0)` where `|Im|` is large, since the phase itself is only meaningful mod 2π.

**Tier 4 — observables.** `rate(t)` `rtol=1e-8`; scalar `P` `rtol=1e-8`. Sweep the full
`(λ, I, CEP, FWHM) × {H_SFA, H_diabatic, He_Hacc5, Ar_SAE, SiO2_Ulmic, Si_TBmBJ}` grid from
`_parameter_store.py`. **Include the solid-state parameter sets** — they exercise `m_eff ≠ 1`, which
is a distinct code path (`kernels.py:252–254`) that the atomic sets never touch.

**Tier 5 — gradients** (no legacy counterpart; this is new functionality).
- `jax.test_util.check_grads(f, order=2)` on the kernel w.r.t. every parameter.
- Central finite differences on `P(params)` with a **step-size sweep** — the FD error should show the
  characteristic V-shape (truncation ∝ h², round-off ∝ 1/h) with a minimum around
  `h ~ 1e-5 · |param|` matching AD to ~1e-6 relative. A *flat* or monotone curve means the AD
  gradient is wrong, and this diagnostic catches what a single-`h` check misses.
- Explicit NaN sweeps: gradients finite at `T=0`, at `dphi=0`, at `field=0`, at `τ = kπ/w0`, at
  zero intensity (`conftest.py` already has a `zero_laser` fixture — reuse it).

**Tier 6 — inference, end-to-end.** Generate synthetic data from known parameters, add noise,
retrieve. Assert the true parameters are recovered inside the reported uncertainty. Then the headline
comparison: **same synthetic problem, legacy CMA→LM→emcee vs. JAX LM→NUTS** — report
(model evaluations, wall-clock, ESS, parameter accuracy). This both validates the port and produces
the plot that justifies it.

### 4.4 What to keep from the existing suite

The current 13 test files are mostly *smoke* tests (`0 <= prob <= 1`, `len(rates) == len(t_grid)`) —
useful but weak. Keep and port `conftest.py`'s physics-grounded fixtures (Keldysh-indexed intensities,
10-photon-resonance wavelength) — that design is good and should carry over verbatim.
`tests/physics.py` (constants) ports unchanged.

Note that `conftest.py:36–50`'s `warmup_numba_kernels` session fixture becomes a **JIT warm-up**
fixture — same purpose, and still needed: the first `jit` trace of the kernel will not be cheap.

---

## 5. Phased roadmap

Each phase ends with a green test tier, so the port is never in a "trust me" state.

| Phase | Scope | Exit criterion |
|---|---|---|
| **P0** Scaffold | Repo rename, `pyproject.toml`, `environment.yml`, x64 config, CI, golden-data generator run against legacy | Tier 0 green; `fields.npz` etc. committed |
| **P1** Units + analytic fields | `units.py`, `pulses/analytic.py` (pole-guarded), `pulses/cosn.py` as pytrees | **Tier 1 green.** Gradients w.r.t. `A0, w0, τ, cep` finite everywhere incl. poles |
| **P2** Quadrature | `IOF` with double-`where`, Simpson, cumulative Simpson | **Tier 2 green** + `check_grads` across the threshold |
| **P3** GASFIR kernel | `kernel.py` vectorised gather, merged linear+circular, `observables.py` | **Tiers 3–4 green** for the GASFIR path |
| **P4** Autodiff hardening | `jacfwd` residuals, `vmap` batching, `checkpoint`, memory profiling | **Tier 5 green.** Jacobian of a 100-pulse batch fits in laptop RAM |
| **P5** Inference | `optimistix` LM, `blackjax` NUTS, arviz reporting | **Tier 6 green** + the benchmark plot |
| **P6** Remaining physics | exact-SFA (`sfa.py`), QS/ADK/Tong–Lin, `DataPulse` + `interpax` splines, TIPTOE | Tiers 1–4 extended to these paths |
| **P7** Docs + release | Sphinx rebuild, migration guide from `gasfir`, GitLab CI | Docs build; new GitLab project set up |

**Suggested ordering rationale:** P1–P3 is the critical path and the bulk of the risk. P6 is deferred
because exact-SFA and `DataPulse` are lower-use paths that would otherwise block the autodiff payoff.
If effort has to be cut, **P6 is the part to descope**, not the tests.

### 5.1 Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| ~~cos⁸ pole-guarding~~ — *retired by §7.1*; replaced by ↓ | — | — |
| Quadrature-derived ∫A/∫A² not accurate enough at coarse `dT` to replace the closed forms (§7.1) | Medium | Validate against the cos⁸ oracle *first* (P1 gate); if it fails only at `dT=0.5`/short wavelengths, use a finer precompute grid — the code already does this elsewhere (`get_tgrid(dt=0.125)`) |
| Memory blowup on batched Jacobian (§2.9) | Medium | `jacfwd` + `checkpoint`; chunk the pulse batch with `lax.map` if needed |
| JAX CPU slower than Numba on M4, port looks like a regression | **High** | Set expectations now (§0.3); benchmark *gradient-to-solution*, not forward-pass; validate the GPU story early on an MPCDF node |
| Silent float32 downgrade | Medium | Tier 0 test; `chex` dtype assertions throughout |
| Legacy has an undiscovered bug the port "fixes", breaking equivalence | Medium | Investigate every Tier 3/4 failure as physics before adjusting tolerance; document each deliberate divergence in `DIVERGENCES.md` |

---

## 6. Decisions needed before P0

1. **Package/import name.** `gasfir_jax` (explicit, coexists with `gasfir` in one env — best for the
   equivalence tests) vs. keeping the `gasfir` import name under a new distribution (drop-in for
   existing scripts, but cannot be installed alongside the original).
2. **`equinox` or plain `jax.tree_util`?** Equinox makes the `Pulse` hierarchy far cleaner but is
   another dependency for a scientific package aiming at PyPI.
3. **Do exact-SFA and `kernels_circ` survive?** Both are substantial. If they see little use, dropping
   them removes ~1200 LOC of the hardest porting work.
4. **Is the legacy API a compatibility target, or is this a clean break?** A clean break allows a much
   better functional API (`P(params, pulse, grid)`) instead of the current `param_dict`-and-object
   style. A break is recommended — but it means existing analysis scripts need updating.
5. **GPU access.** Confirm CUDA availability on MPCDF early; the performance argument for this port
   partly rests on it.

---

## 7. Addendum: autodiff-generated fields, polarization, and the crystal path

Added after review. These change §2.7, §3, and the phase ordering.

### 7.1 Deriving the field quantities from one formula

**What autodiff can give you.** `E(t) = −dA/dt` is exact via `vmap(grad(A))`. Better: define the pulse
by its **antiderivative** `F(t)` with `A = F′`. Then a single scalar formula yields three of the five
required arrays by successive differentiation:

| Quantity | From `F` | Mechanism |
|---|---|---|
| `∫A dt` | `F` | free |
| `A(t)` | `F′` | `jacfwd` |
| `E(t)` | `−F″` | `jacfwd(jacfwd(...))` |

**What autodiff cannot give you.** `∫A² dt` and `∫E² dt` are integrals of *nonlinear* functions of the
field. No amount of differentiation produces them — they need quadrature. (In the tensor case, §7.3,
they become `∫A_iA_j dt` and `∫E_iE_j dt`.)

So the pulse layer is: **one analytic scalar `F(t)` + differentiation for the linear quantities +
cumulative Simpson for the quadratic ones.** Both halves are differentiable end-to-end.

**Cost.** Nested `jacfwd` on a scalar function is ~4× the cost of `F` itself, `vmap`-ed over ~10⁴–10⁵
grid points — microseconds, against an `(n_T × n_t)` kernel that is 10⁶ elements. **The hand-derived
`_e_field` expressions in the current code buy nothing.** Deriving them is strictly better: no
transcription risk, and `E = −dA/dt` holds to machine precision by construction instead of by hand
algebra (`pulse.py:350–363` is a hand-differentiated product rule that has to be trusted).

**The payoff is bigger than convenience: it retires §2.7.** If `∫A` comes from quadrature rather than
`cos8_int_A`, the removable singularities at `τ = kπ/w0` never arise, and
`cosN_envelope_analytical.py` (1073 LOC) is **deleted** — demoted to a test oracle in
`tests/golden/`, which is exactly what it should be. That was the top risk in §5.1; it is now retired.

**The one thing to validate first (P1 gate).** Quadrature must match the closed form well enough.
Simpson error is `O(dT⁴)`. At 800 nm (`w0 = 0.057`, period ≈ 110 a.u.) with `dT = 0.25` there are ~440
points per cycle → expect ~1e-12 relative, comfortably fine. The marginal case is **short wavelength
with coarse `dT`**: at 140 nm with `dT = 0.5` (which `precompute_pulse_batch` does select,
`kernels.py:910–918`) there are only ~38 points per cycle. Measure this before deleting anything. If
it fails, decouple the precompute grid from `dT` and integrate on a finer one.

### 7.2 Caching and the autodiff boundary — two distinct modes

"Compute once and cache" is right, but *where* the cache sits relative to the AD boundary is a design
decision that must be made now, because it is painful to retrofit.

- **Mode A — pulse fixed, kernel parameters fitted** (today's retrieval problem).
  `FieldArrays` is computed once, **outside** the differentiated region, and treated as a constant.
  `jacfwd` runs only w.r.t. `a0…a6`. This is a genuine value-cache: zero repeat cost across the
  entire optimisation. **This is the default and the fast path.**
- **Mode B — pulse parameters also fitted** (pulse characterisation, TIPTOE inversion, CEP retrieval).
  The precompute must live **inside** the traced region. There is no value-cache; the "caching" is
  JAX's `jit` trace cache. Cost is ~2–3× Mode A.

Concretely this means `precompute_fields(pulse_params, grid) -> FieldArrays` must be a **pure
function** that can sit on either side of the boundary, and the observable must accept
`FieldArrays` directly (Mode A) *or* `pulse_params` (Mode B). One extra entry point, decided at P1.

Note Mode A also makes the `∫A_iA_j` tensor design in §7.4 pay off: the field integrals are cached
while the fitted mass/polarisability tensors contract against them at the end.

### 7.3 2D/3D polarization now — verdict: **yes, and it is nearly free**

This turned out to be the strongest argument in the review, because `kernels_circ.py` already contains
the answer in hand-expanded form.

**What `kernels_circ.py:109–130` actually computes.** It builds four terms `ZZ`, `XX`, `ZX`, `XZ` and
sums them. That is a **bilinear form**:

```
f(t,T)  =  Σ_ij  E_i(t+T) · M_ij · E_j(t−T)  ×  (iπ)^{3/2} a₀ term0^{1.5+a₄}
```

Reading the coefficients off `kernels_circ.py` with `u = A(t+T) − A(t−T)` and
`v = A(t+T) + A(t−T) − 2Ā` (i.e. its `z1,x1` and `z2,x2`):

```
M_ij = 2·term0·δ_ij  −  a₆ u_i u_j  −  a₅ term0² T² v_i v_j  −  (i·term0·T)(u_i v_j − v_i u_j)
```

Three observations, in increasing order of importance:

1. **The diagonal reproduces `kernels.py` exactly.** `M_ii = 2·term0 − a₆u_i² − a₅v_i²term0²T²` is
   precisely the bracket in `Kernel_f_term` (`kernels.py:192–199`) once `term1 = u²/4` and
   `term2 = (v/2)²` are substituted. **The linear kernel is the `n_pol = 1` case of the tensor
   kernel.** They are not two models; they are one model at two ranks.
2. **The last term is antisymmetric** and vanishes identically when `i = j`. It is the helicity term —
   the thing that makes circular polarization physically different from linear. It costs nothing in 1D
   because it is *structurally* zero, not numerically zero.
3. **Two discrepancies between the files that must be resolved before merging** (flagging, not
   asserting — this is reverse-engineered and needs your physics judgement):
   - `a₅`/`a₆` (`internal_param_xi1`) appear on the **diagonal** terms of `kernels_circ.py` but **not**
     on the off-diagonal `ZX`/`XZ` terms, which hardcode coefficient 1. If they are the same physical
     parameters, the off-diagonals are missing them.
   - **`E2diff` differs by a factor of `2T` between the two files.** `kernels.py:339` computes
     `(EF2[tp] − EF2[tm]) / (2T)`; `kernels_circ.py:229` computes `EF2[tp] − EF2[tm]`. Both feed
     `αPol·E2diff/2`. One is wrong. It is latent because `αPol = 0` in every stored parameter set
     (`_parameter_store.py:17–133`), so no test would have caught it.
   - Minor: `kernels_circ.py:175` omits `m_eff` from the phase term where `kernels.py:252` divides by
     it; and circ passes `params` as a numba `Dict` rather than the `NamedTuple`, which is slower.

**Why 1D costs nothing: make `n_pol` a static trailing axis.** In JAX all shapes are static at trace
time. With `A.shape == (..., n_pol)` and `n_pol = 1` a compile-time constant, XLA folds the
contraction over a size-1 axis away entirely — `jnp.sum(a*b, axis=-1)` over one element compiles to a
single multiply. The emitted HLO for the 1D path should be equivalent to hand-written scalar code.

The way to get this **wrong** is to pad 1D data into a zero-filled 3-vector. That really does cost
3× and it is the obvious-looking shortcut. Specialise by shape; never pad.

Two supporting design rules:
- **Contract the polarization axis as early as possible.** `f0` and `phase0` stay scalar per `(T, t)`
  — only the field intermediates carry the `n_pol` axis, and `M_ij` is contracted immediately. The big
  `(n_T × n_t)` arrays never grow.
- **Precompute cost scales as the number of independent tensor components**, not as `n_pol`:
  `∫A_iA_j` is symmetric, so 1 integral in 1D, 3 in 2D, 6 in 3D. Only on the cheap dense grid.

**Do not take this on faith — make it a test.** Add a benchmark asserting the `n_pol=1` path is within
a few percent of a hand-written scalar reference, and a test that inspects the compiled HLO
(`jax.jit(f).lower(x).compile().as_text()`) to confirm the size-1 reduction was folded. If XLA ever
stops doing this, that test fails loudly rather than silently costing 2×.

**Verdict: implement the tensor form at P3, not later.** Retrofitting a polarization axis into the
kernel afterwards means rewriting every line of it *and* regenerating every golden file. Doing it now
also lets `kernels.py` and `kernels_circ.py` merge into one implementation (§1, −606 LOC) instead of
two that have already drifted apart in at least two places.

### 7.4 The crystal path — what to build now vs. later

**Build the *shape* generality now; defer the *physics*.** The shape is what is expensive to retrofit.

Now (P3), with no crystal physics:
- `n_pol` static axis, `M_ij` bilinear form (§7.3).
- Store `∫A_iA_j dt` and `∫E_iE_j dt` as **tensors** rather than the pre-contracted scalars
  `intA2`/`EF2`.

That second point is the one that directly serves *fitting speed*. Today `m_eff` is a scalar dividing
`DelA2bar` (`kernels.py:252`) and `αPol` a scalar multiplying `E2diff`. In a crystal both become
tensors: `A·M⁻¹·A` and `E·α·E`. If the cumulative integrals are stored as tensors,
**the fitted anisotropy parameters contract at the very end** — so the expensive field integrals stay
cached across the whole optimisation (Mode A, §7.2) even while the mass tensor varies. Pre-contracting
to a scalar would force a full field recompute on every optimiser step. This is a small change now and
a large cost later.

Later (post-P6):
- Inverse effective-mass tensor `M⁻¹_ij`; reduces to the current scalar for cubic/isotropic media, so
  the existing `Si_TBmBJ`/`Diamond_TBmBJ`/`SiO2_Ulmic` parameter sets stay valid as the isotropic
  special case.
- **Crystal orientation as differentiable Euler angles.** A rotation `R(θ,φ,ψ)` between lab and
  crystal frames, with the angles as ordinary traced parameters — which means **you can fit the
  crystal orientation itself** against angle-resolved data. That is new science the current code
  cannot express at all, and it comes essentially for free once the tensor plumbing exists.
- Full band dispersion beyond effective mass, if wanted, slots into the same contraction point.

### 7.5 Deep learning / AlphaEvolve as a design constraint

Two requirements this places on the architecture, both cheap if honoured from the start:

1. **The kernel must be one small, isolated, pure function over an opaque pytree.** Keep the signature
   `M_ij(term0, u, v, T, params)` and never introspect `params` inside it. Then `params` can be a
   `KernelParams` NamedTuple *or* an `eqx.Module` holding MLP weights, with no change to the caller.
   This ~30-line function is the target for both gradient-based learning and evolutionary code search;
   everything around it is fixed harness.
2. **The AD regime flips, so the harness must support both.** §2.9 recommends `jacfwd` because
   `n_params ≈ 5–8 ≪ n_residuals`. A neural kernel inverts that: `n_params ~ 10³–10⁶` ⇒ reverse-mode
   `grad` on a scalar loss ⇒ **the `(n_T × n_t)` reverse tape becomes the binding constraint, and
   `jax.checkpoint` on the per-pulse kernel evaluation stops being optional.** Build the
   checkpointing at P4 rather than discovering the need later.

A note on inductive bias: the bilinear structure of §7.3 is a good place to insert a learned
component. Learning the *scalar coefficient functions* of `M_ij` — the things multiplying `δ_ij`,
`u_iu_j`, `v_iv_j` and the antisymmetric term, as functions of `(T, ξ₁, ξ₂)` — keeps the tensor
structure (which encodes the polarization symmetry) exact while letting the radial/temporal
dependence be learned. That is a far better-conditioned problem than learning `f(t,T)` wholesale, and
it keeps the result physically interpretable.

### 7.6 Consequent changes to the roadmap

| Phase | Change |
|---|---|
| **P1** | Now the gate for §7.1: validate quadrature ∫ against the cos⁸ oracle **before** deleting the closed forms. Pulses defined via `F(t)`; `E = −F″` by nested `jacfwd`. Decide Mode A/B entry points (§7.2). |
| **P3** | Kernel written as the `M_ij` bilinear form with static `n_pol` from the start; `kernels.py` + `kernels_circ.py` merge here. Add the HLO-folding test and the 1D-overhead benchmark. Resolve the two `kernels_circ` discrepancies (§7.3.3) first — they must be settled before a merged golden file means anything. |
| **P4** | `jax.checkpoint` promoted from optimisation to requirement (§7.5.2). |
| **P6** | Shrinks: `cosN_envelope_analytical.py` is gone, `kernels_circ.py` is gone. |
| **new P8** | Crystal tensors: `M⁻¹_ij`, `α_ij`, differentiable orientation (§7.4). |

Net effect on scope: **−1679 LOC** (`cosN_envelope_analytical.py` 1073 + `kernels_circ.py` 606), the
top risk retired, and the 2D/3D and DL paths opened at close to zero marginal cost — provided the
static-`n_pol` and tensor-integral decisions are made **now** rather than retrofitted.
