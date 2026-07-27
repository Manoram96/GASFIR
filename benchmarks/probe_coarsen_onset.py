"""Where is it safe to coarsen the T grid -- and does that depend on the pulse
or the parameters?

The lesson from the ``coarsen-from-40`` failure is that the safe onset is *not*
set by where the integrand's amplitude dies.  Coarsening at T in [40, 80],
where |f0| was only 3.6e-5, still biased ``a3`` to 0.61, because that is
precisely the region ``a3`` acts on.  So the criterion has to be:

    coarsen only beyond the T where a3 stops changing the answer.

For each pulse this computes the *cumulative* T-integral and reports

  T_mag   : T capturing 99.9 % of the integral            (magnitude criterion)
  T_a3    : T capturing 99.9 % of the a3 *sensitivity*    (the one that matters)

and compares both against pulse duration, so the scaling is visible.

    GASFIR_BENCH_N=100 PYTHONPATH=src python benchmarks/probe_coarsen_onset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argon_config as cfg  # noqa: E402

from gasfir_jax.datasets import build_dataset, fwhm_au_from_row  # noqa: E402
from gasfir_jax.kernel import KernelParams, kernel_matrices  # noqa: E402
from gasfir_jax.quadrature import simpson  # noqa: E402

FINE_DT = 0.125


def make_params(a0, a2, a3):
    d = dict(cfg.FIXED)
    d.update(a0=a0, a2=a2, a3=a3)
    return KernelParams(**d)


def cumulative_T_integral(fields, grid, params):
    """Per-interval contributions to the T integral, cumulated.

    Replicates ``integrate_oscillating``'s per-interval term so the running
    integral can be inspected as a function of the upper limit.
    """
    f0, phase = kernel_matrices(fields, grid, params)
    f0 = np.asarray(f0)
    phase = np.asarray(phase)
    T = np.asarray(grid.T_grid)

    dx = (T[1:] - T[:-1])[:, None]
    f1, f2 = f0[:-1], f0[1:]
    phi1, phi2 = -1j * phase[1:], -1j * phase[:-1]
    df, dphi = f2 - f1, phi1 - phi2

    small = np.abs(dphi.real) < 1e-3
    safe = np.where(small, 1.0, dphi)
    exact = (1.0 / (safe * safe)) * (
        np.exp(1j * phi1) * (df - 1j * f2 * safe)
        - (df - 1j * f1 * safe) * np.exp(1j * phi2)
    )
    taylor = (0.5 * (f1 + f2) + (1.0 / 12.0) * 1j * dphi * df) * np.exp(
        0.5j * (phi1 + phi2)
    )
    Z = np.where(small, taylor, exact) * dx          # (n_T-1, n_t)
    return T[1:], 2.0 * np.real(Z)                   # per-interval, not cumulated


def scalar(rate_t, grid):
    return float(simpson(jnp.asarray(rate_t), jnp.asarray(grid.t_grid), axis=-1))


def onset(T, cum_abs, frac=0.999):
    """First T at which a *monotone* cumulative measure reaches ``frac``.

    Must be fed a monotonically increasing curve (a cumulative sum of absolute
    per-interval contributions).  Using the signed running integral instead
    makes this meaningless: it oscillates about its limit, so the crossing
    point is set by residual ripple rather than by convergence.
    """
    final = cum_abs[-1]
    if final < 1e-300:
        return np.nan
    return float(T[int(np.argmax(cum_abs >= frac * final))])


def main() -> None:
    table = cfg.load_sample()
    targets = [200.0, 400.0, 700.0, 990.0]
    idx = sorted({int((table.wavel - w).abs().idxmin()) for w in targets})

    print(f"base dT = {FINE_DT}, dt = {cfg.DT}, refine = {cfg.REFINE}")
    print("T_mag = 99.9% of the integral;  T_a3 = 99.9% of the a3 sensitivity\n")
    print(f"{'pulse':>8s} {'FWHM':>7s} {'a1_inj':>7s} {'T_mag':>7s} "
          f"{'T_a3':>7s} {'T_a3/FWHM':>10s} {'T_a3/a1_inj':>12s}")
    print("-" * 68)

    rows_out = []
    for i in idx:
        row = table.iloc[[i]].reset_index(drop=True)
        fwhm = fwhm_au_from_row(table.iloc[i])
        ds = build_dataset(row, dt=cfg.DT, dT=FINE_DT, refine=cfg.REFINE,
                           relative_sigma=cfg.RELATIVE_SIGMA)
        f = jax.tree.map(lambda x: x[0], ds.fields)

        base = make_params(cfg.START["a0"], cfg.START["a2"], 0.0)
        pert = make_params(cfg.START["a0"], cfg.START["a2"], 0.5)
        T, z0 = cumulative_T_integral(f, ds.grid, base)
        _T, z1 = cumulative_T_integral(f, ds.grid, pert)

        # L1 over ionization moments -> monotone cumulative measures
        mag = np.cumsum(np.abs(z0).sum(axis=1))
        sens = np.cumsum(np.abs(z1 - z0).sum(axis=1))
        t_mag = onset(T, mag)
        t_a3 = onset(T, sens)
        Ts = T
        rows_out.append((table.wavel.iloc[i], fwhm, ds.grid.a1_injection,
                         t_mag, t_a3))
        print(f"{table.wavel.iloc[i]:7.0f}n {fwhm:7.1f} {ds.grid.a1_injection:7d} "
              f"{t_mag:7.1f} {t_a3:7.1f} {t_a3/fwhm:10.2f} "
              f"{t_a3/ds.grid.a1_injection:12.2f}")

    # NB: `idx` holds dataframe row indices, not a wavelength ordering, so name
    # the pulse from the table rather than assuming idx[-1] is the longest.
    i = idx[-1]
    print(f"\nparameter dependence: T_a3 for the "
          f"{table.wavel.iloc[i]:.0f} nm pulse across the (a0, a2) box")
    row = table.iloc[[i]].reset_index(drop=True)
    ds = build_dataset(row, dt=cfg.DT, dT=FINE_DT, refine=cfg.REFINE,
                       relative_sigma=cfg.RELATIVE_SIGMA)
    f = jax.tree.map(lambda x: x[0], ds.fields)
    for a0 in (1.0, 13.3, 40.0):
        for a2 in (0.0, 2.96, 5.0):
            T, c0 = cumulative_T_integral(f, ds.grid, make_params(a0, a2, 0.0))
            _T, c1 = cumulative_T_integral(f, ds.grid, make_params(a0, a2, 0.5))
            sens = np.cumsum(np.abs(c1 - c0).sum(axis=1))
            print(f"    a0={a0:5.1f} a2={a2:4.2f} -> T_a3 = {onset(T, sens):7.1f}")


if __name__ == "__main__":
    main()
