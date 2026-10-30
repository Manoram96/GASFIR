# Deliberate divergences from GASFIR v1.x

Every place GASFIR v2.0 knowingly does something different from GASFIR v1.0.2
(commit `0416be5`), with the evidence.

---

## 1. Oscillatory-integral Taylor branch: `1/12`, not `1/8`

**v1.x:** `utils.py:546` (and `:494` in the older variant)

```python
Z = (0.5*(f1+f2) + 0.125j*dphi*df) * exp(0.5j*(phi1+phi2))
```

**v2.0:** `quadrature.py`, coefficient `1/12`.

**Why.** Expanding the exact branch about `dphi = 0`:

```
exact = exp(i phi_mid) * [ (f1+f2)/2  +  i dphi df / 12  -  (f1+f2) dphi^2 / 48  + O(dphi^3) ]
```

so `1/8` leaves a residual of `i dphi df (1/8 - 1/12) = i dphi df / 24` — the
Taylor branch is only **first order** in v1.x. Measured on a single interval
with `f1=1.0, f2=1.3`:

| `dphi` | error with `1/8` | error with `1/12` |
|---|---|---|
| 1e-1 | 1.34e-3 | 4.79e-4 |
| 1e-2 | 1.25e-4 | 4.79e-6 |
| 1e-3 | 1.25e-5 | 4.79e-8 |
| 1e-4 | 1.25e-6 | 2.29e-9 |

`1/8` scales as `O(dphi)`; `1/12` as `O(dphi^2)` with a clean constant
(`resid/dphi^2 = 0.0479` at every step). At the `1e-3` branch crossover the
`1/8` coefficient is ~260x less accurate than `1/12`.

**Impact on equivalence.** Small in practice: the Taylor branch is selected
when `|Re dphi| < 1e-3`, and in the kernel `Re dphi ~ dT * 2 E_g ~ 0.25`, so the
exact branch is taken almost everywhere. The fix matters at phase-stationary
points, and for any use of this quadrature with a slowly varying phase.

**Pinned by:** `tests/test_quadrature.py::test_taylor_branch_is_second_order`.

---

## 2. Cumulative integrals by quadrature, not closed form

**v1.x:** `cosN_envelope_analytical.py` — 1073 lines of hand-derived
closed forms for `int A`, `int A^2`, `int E^2` of the `cos^8` envelope,
compiled with unrestricted `@njit(fastmath=True)`.

**v2.0:** cumulative Simpson on a refined grid (`precompute_fields(refine=...)`).
The closed forms are not used.

**Why.** Three reasons, in order of importance:

1. **It is more accurate.** Adjudicated against `scipy.quad` (adaptive
   Gauss–Kronrod, independent of both implementations), on `int A^2 dt` for the
   2000 nm pulse:

   | | max abs error vs `quad` |
   |---|---|
   | v2.0 cumulative Simpson, `refine=16` | **1.1e-13** |
   | v1.x closed form | 7.5e-12 |

   The v1.x closed form is ~10–20x worse because that file is compiled with
   *unrestricted* `fastmath` and the expressions contain large cancelling terms.

2. **It removes a class of NaN gradients.** The closed forms contain
   denominators `(pi^2 - theta^2)`, `(-4pi^2 + theta^2)`, ... with
   `theta = w0 * tau`, which vanish at half-integer-cycle pulse durations. The
   singularities are removable in *value* but not in *derivative*, and `w0` and
   `tau` are now differentiable parameters. Quadrature has no such poles.

3. **It generalises.** The same code path serves any pulse shape (`CosNPulse`,
   `FlatTopPulse`, `FlatFrequencyPulse`/`SincPulse`, `DataPulse`, `SumOfPulses`),
   any polarization, and pump–probe (`PumpProbe`, `TIPTOE`, `NPS`) — the closed
   forms only ever covered `cos^8`.

**Cost.** Truncation error falls as `refine^-4`; `refine=4` (the default) puts
it well below every other error term. Verified to converge at order ~4.

---

## 3. Simpson: `1/12`-detrended accumulation

`precompute_fields` subtracts the mean of the integrand before accumulating and
adds back the exact linear ramp. `int A_i A_j dt` has a positive-definite
diagonal, so it grows monotonically and a plain cumulative sum accumulates
round-off in one direction.

This is defensive rather than currently load-bearing: with `refine >= 4` the
measured accuracy is dominated by grid discretisation error, not by accumulation.
It matters for long, many-cycle pulses where the integral grows much larger.

---

## 4. Kernel written as a polarization bilinear form

**v1.x:** two separate implementations — `kernels.py` (scalar) and
`kernels_circ.py` (hand-expanded 2-component, `ZZ + XX + ZX + XZ`).

**v2.0:** one bilinear form, `f = sum_ij E_i(t+T) M_ij E_j(t-T)`, with `n_pol`
a static axis. `n_pol=1` reproduces `kernels.py` (verified to 1e-12
against the 2-D and 3-D paths carrying a linear pulse).

Two discrepancies **between the two v1.x files** had to be adjudicated to
write a single implementation. Neither affects `n_pol = 1`:

- **`a5`/`a6` on the off-diagonal — resolved.** `kernels_circ.py` applies
  `a5`/`a6` to the diagonal `ZZ`/`XX` terms but hardcodes 1 on the off-diagonal
  `ZX`/`XZ`. That is inconsistent, and the factored form fixes the coefficient:
  writing the cross term with the weights where they belong,
  `-(√a6·u_i − c√a5·v_i)(√a6·u_j + c√a5·v_j)` with `c = i·term0·T`, reproduces
  the diagonal exactly at `i = j` and leaves `√(a5·a6)` on the antisymmetric
  part. v2.0 applies that. It reduces to 1 at `a5 = a6 = 1`, which is
  where these are almost always held. Only affects `n_pol >= 2`.
  Pinned by `test_polarization.py::test_helicity_weight_is_consistent_with_the_diagonal`.
- **`E2diff` differs by a factor `2T` — resolved, see section 5.** v2.0
  follows `kernels_circ.py` and the quasi-static function, *not*
  `kernels.py:339`.

---

## 5. RESOLVED: the Stark term's `T` scaling — three v1.x sites disagreed

**Resolution:** v2.0 follows the quasi-static function and
`kernels_circ.py` (which agree with each other), not `kernels.py:339`. The
phase term is

```python
1j * T * (2.0*params.E_g + A2bar - Abar2 + E2bar)      # -> α·Δ∫E²/2
```

Coverage is `tests/test_stark_consistency.py`: it runs at
`alpha_pol ∈ {0, 0.7, −1.3}` and `m_eff ∈ {1, 0.235}` on a constant field whose
integrals are known in closed form, and checks the grid kernel against
`quasistatic.py`'s moments to 1e-12. It also asserts the Stark phase grows
**linearly in `T`**, which is the property that settled the argument.

Three places in v1.x computed the Stark contribution differently:

| site | `E2diff` | resulting phase term |
|---|---|---|
| `kernels.py:339` | `(EF2[tp]-EF2[tm]) / (2T)` | `α·Δ∫E² / (4T)` |
| `kernels_circ.py:229` | `EF2[tp]-EF2[tm]` | `α·Δ∫E² / 2` |
| `kernels.get_quasi_static_rate_for_field:634` | `2·field²·T_saddle` (= `Δ∫E²`) | `α·Δ∫E² / 2` |

Two of the three agree. The scaling argument agrees with them: the term enters
as `αPol·E2diff/2` with **no** explicit factor of `T`, while the neighbouring
`DelA2bar` term is a *mean* that **is** multiplied by `T`. For the Stark phase
to grow with excursion time — as it must — `E2diff` has to be the unnormalised
difference. So `kernels.py:339` is the outlier.

Both `kernel.py` and `quasistatic.py` in v2.0 use `α·Δ∫E²/2` and agree to
machine precision — verified directly at `αPol = 0.7` against a constant field
with exact integrals.

---

## 6. Per-atom `a0` normalization for crystalline solids

**v1.x:** stored `a0_per_au3` alongside `lattice_constant_au` in `_parameter_store`,
converting on the fly using `a^3`.

**v2.0:** stores `a0` **per atom** in `gasfir.parameter_sets`, paired with an
explicit `gasfir.normalization.Cell` (`Cell.cubic`, `Cell.orthorhombic`) carrying
the unit-cell dimensions and atom count (`n_atoms`). `ParameterSet.a0_in(units)`
and `convert_units` convert between `"per_atom"`, `"per_cell"`, `"per_bohr3"`,
and `"per_angstrom3"`.

---

## 7. Replaced or retired v1.x internals

| v1.x | v2.0 status |
|---|---|
| `old_modules/` (2934 LOC) | dropped |
| `integrate_oscillating_function_splined` and helpers | dropped — documented as unused/experimental |
| `Pulse._cache` (sha1-of-bytes memoisation) | replaced by the explicit `PulseFields` / `ContractedFields` / `PumpProbeBatch` precompute |
| `filterTreshold` window selection | replaced by explicit static windowing so array shapes remain static under `jax.jit` |
| `t_grid` as a JSON string (`kernels.py:555`) | dropped |
