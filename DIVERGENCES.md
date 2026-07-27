# Deliberate divergences from legacy GASFIR

Every place this port knowingly does something different from legacy `gasfir`
v1.0.2 (commit `0416be5`), with the evidence. Anything not listed here is
intended to agree with legacy to the tolerances in `tests/test_equivalence.py`.

---

## 1. Oscillatory-integral Taylor branch: `1/12`, not `1/8`

**Legacy:** `utils.py:546` (and `:494` in the older variant)

```python
Z = (0.5*(f1+f2) + 0.125j*dphi*df) * exp(0.5j*(phi1+phi2))
```

**Here:** `quadrature.py`, coefficient `1/12`.

**Why.** Expanding the exact branch about `dphi = 0`:

```
exact = exp(i phi_mid) * [ (f1+f2)/2  +  i dphi df / 12  -  (f1+f2) dphi^2 / 48  + O(dphi^3) ]
```

so `1/8` leaves a residual of `i dphi df (1/8 - 1/12) = i dphi df / 24` — the
Taylor branch is only **first order** in legacy. Measured on a single interval
with `f1=1.0, f2=1.3`:

| `dphi` | error with `1/8` | error with `1/12` |
|---|---|---|
| 1e-1 | 1.34e-3 | 4.79e-4 |
| 1e-2 | 1.25e-4 | 4.79e-6 |
| 1e-3 | 1.25e-5 | 4.79e-8 |
| 1e-4 | 1.25e-6 | 2.29e-9 |

`1/8` scales as `O(dphi)`; `1/12` as `O(dphi^2)` with a clean constant
(`resid/dphi^2 = 0.0479` at every step). At the `1e-3` branch crossover the
legacy coefficient is ~260x less accurate than it should be.

**Impact on equivalence.** Small in practice: the Taylor branch is selected
when `|Re dphi| < 1e-3`, and in the kernel `Re dphi ~ dT * 2 E_g ~ 0.25`, so the
exact branch is taken almost everywhere. The fix matters at phase-stationary
points, and would matter a lot more for any future use of this quadrature with
a slowly varying phase.

**Pinned by:** `tests/test_quadrature.py::test_taylor_branch_is_second_order`.

---

## 2. Cumulative integrals by quadrature, not closed form

**Legacy:** `cosN_envelope_analytical.py` — 1073 lines of hand-derived
closed forms for `int A`, `int A^2`, `int E^2` of the `cos^8` envelope,
compiled with unrestricted `@njit(fastmath=True)`.

**Here:** cumulative Simpson on a refined grid (`precompute_fields(refine=...)`).
The closed forms are **not ported**; they survive only as golden test data.

**Why.** Three reasons, in order of importance:

1. **It is more accurate.** Adjudicated against `scipy.quad` (adaptive
   Gauss–Kronrod, independent of both implementations), on `int A^2 dt` for the
   2000 nm pulse:

   | | max abs error vs `quad` |
   |---|---|
   | this port, `refine=16` | **1.1e-13** |
   | legacy closed form | 7.5e-12 |

   Legacy is ~10–20x worse, almost certainly because that file is compiled with
   *unrestricted* `fastmath` and the expressions contain large cancelling terms.

2. **It removes a class of NaN gradients.** The closed forms contain
   denominators `(pi^2 - theta^2)`, `(-4pi^2 + theta^2)`, ... with
   `theta = w0 * tau`, which vanish at half-integer-cycle pulse durations. The
   singularities are removable in *value* but not in *derivative*, and `w0` and
   `tau` are now differentiable parameters. Quadrature has no such poles.

3. **It generalises.** The same code path serves any pulse shape, any
   polarization, and measured `DataPulse` input — the closed forms only ever
   covered `cos^8`.

**Cost.** Truncation error falls as `refine^-4`; `refine=4` (the default) puts
it well below every other error term. Verified to converge at order ~4.

**Pinned by:** `tests/test_equivalence.py::test_quadrature_beats_legacy_closed_form`,
`::test_quadrature_converges_at_fourth_order`.

---

## 3. Simpson: `1/12`-detrended accumulation

`precompute_fields` subtracts the mean of the integrand before accumulating and
adds back the exact linear ramp. `int A_i A_j dt` has a positive-definite
diagonal, so it grows monotonically and a plain cumulative sum accumulates
round-off in one direction.

This is defensive rather than currently load-bearing: with `refine >= 4` the
measured accuracy is dominated by legacy's own error, not by our accumulation.
It matters for long, many-cycle pulses where the integral grows much larger.

---

## 4. Kernel written as a polarization bilinear form

**Legacy:** two separate implementations — `kernels.py` (scalar) and
`kernels_circ.py` (hand-expanded 2-component, `ZZ + XX + ZX + XZ`).

**Here:** one bilinear form, `f = sum_ij E_i(t+T) M_ij E_j(t-T)`, with `n_pol`
a static axis. `n_pol=1` reproduces `kernels.py` exactly (verified to 1e-12
against the 2-D and 3-D paths carrying a linear pulse).

Two unresolved discrepancies **between the two legacy files** had to be
adjudicated to write a single implementation. Both are flagged for physics
review; neither affects `n_pol = 1`:

- **`a5`/`a6` on the off-diagonal.** `kernels_circ.py` applies `a5`/`a6`
  (`internal_param_xi1`) to the diagonal `ZZ`/`XX` terms but *not* to the
  off-diagonal `ZX`/`XZ` terms, which hardcode coefficient 1. This port follows
  legacy `kernels_circ` for the antisymmetric term. If `a5`/`a6` are meant to
  weight it too, `gasfir_M` in `kernel.py` needs one line changed.
- **`E2diff` differs by a factor `2T`.** `kernels.py:339` computes
  `(EF2[tp] - EF2[tm]) / (2T)`; `kernels_circ.py:229` computes
  `EF2[tp] - EF2[tm]`. Both then feed `alphaPol * E2diff / 2`. One is wrong.
  **This port follows `kernels.py`** (the `/(2T)` form), on the grounds that it
  is the maintained scalar path and is dimensionally consistent with the
  neighbouring `DelA2bar` term. It is latent in legacy because `alphaPol = 0`
  in every stored parameter set, so no test could have caught it.

---

## 5. RESOLVED: the Stark term's `T` scaling — three legacy sites disagreed

**Resolution:** this port follows legacy's quasi-static function and
`kernels_circ.py` (which agree with each other), not `kernels.py:339`. The
phase term is

```python
1j * T * (2.0*params.E_g + A2bar - Abar2 + E2bar)      # -> α·Δ∫E²/2
```

The 15 `with_alphaPol` golden comparisons are `xfail`-ed with that reason —
they were generated from legacy `kernels.py`, whose convention is the one being
rejected, so regenerating them would not help. Replacement coverage is
`tests/test_stark_consistency.py`, which is a **stronger** test than the golden
comparison it replaces: it runs at `alpha_pol ∈ {0, 0.7, −1.3}` and
`m_eff ∈ {1, 0.235}` on a constant field whose integrals are known in closed
form, and checks the grid kernel against `quasistatic.py`'s moments to 1e-12.
It also asserts the Stark phase grows **linearly in `T`**, which is the property
that settled the argument.

The evidence below is what led there.

Three places in legacy compute the Stark contribution differently:

| site | `E2diff` | resulting phase term |
|---|---|---|
| `kernels.py:339` | `(EF2[tp]-EF2[tm]) / (2T)` | `α·Δ∫E² / (4T)` |
| `kernels_circ.py:229` | `EF2[tp]-EF2[tm]` | `α·Δ∫E² / 2` |
| `kernels.get_quasi_static_rate_for_field:634` | `2·field²·T_saddle` (= `Δ∫E²`) | `α·Δ∫E² / 2` |

Two of the three agree. The scaling argument agrees with them: the term enters
as `αPol·E2diff/2` with **no** explicit factor of `T`, while the neighbouring
`DelA2bar` term is a *mean* that **is** multiplied by `T`. For the Stark phase
to grow with excursion time — as it must — `E2diff` has to be the unnormalised
difference. So `kernels.py:339` looks like the outlier.

`kernel.py` in this port was edited to `1j*T*(... + 0.5*E2bar)`, which fixes the
`T` scaling but lands on `α·Δ∫E²/4` — a factor 2 below the other two sites.
With `E2bar = α·Δ∫E²/(2T)`, the coefficient that reproduces legacy's QS and
`kernels_circ` is **1.0, not 0.5**:

```python
1j * T * (2.0*params.E_g + A2bar - Abar2 + E2bar)   # -> α·Δ∫E²/2
```

Both modules now use `α·Δ∫E²/2` and agree to machine precision — verified
directly at `αPol = 0.7` against a constant field with exact integrals.

Latent in legacy because `αPol = 0` in every stored parameter set, so no legacy
test could have caught it.

---

## 6. Not carried over

| Legacy | Status |
|---|---|
| `old_modules/` (2934 LOC) | dropped |
| `integrate_oscillating_function_splined` and helpers | dropped — documented as unused/experimental, and calls `plt` without importing it |
| `Pulse._cache` (sha1-of-bytes memoisation) | replaced by the explicit `PulseFields` precompute; the old scheme cannot survive tracing |
| `filterTreshold` window selection | data-dependent output shape; the caller supplies the window instead |
| `t_grid` as a JSON string (`kernels.py:555`) | dropped — that branch calls `json.loads` without importing `json`, so it always raised `NameError` |
| exact-SFA kernel, ADK / Tong–Lin, `DataPulse` | **not yet ported** (planned P6), not a divergence |
