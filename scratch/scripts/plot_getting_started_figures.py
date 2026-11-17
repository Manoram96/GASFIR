"""Regenerate the figures embedded in docs/user_guide/getting_started.rst.

Writes into docs/_static/ (paths resolved from the repo root, so the script
runs from anywhere):

- ``gs_rate_vs_field.png``      -- E(t) and Gamma(t) overlay, with P printed
- ``gs_drate_dfield.png``       -- dP/dE(t') and dGamma(t=0)/dE(t') sensitivities
- ``gs_tiptoe.png``             -- TIPTOE delta-P(tau) against the probe field
- ``gs_polarization.png``       -- polarization ellipses and their rates

Every number quoted in the prose of getting_started.rst next to these figures
comes from this script's stdout; rerun it after a physics change and update
both together.
"""

from __future__ import annotations

import pathlib
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "_static"

from gasfir import (  # noqa: E402
    TIPTOE,
    AtomicUnits,
    DataPulse,
    Grid,
    create_circular_pulse,
    create_elliptical_pulse,
    create_pulse,
    get_parameters,
    ionization_probability,
    ionization_rate,
    prepare,
    probability_from_pulse,
    rate_from_pulse,
)

# Consistent, CVD-safe small palette (slate context + blue/orange/teal series).
C_FIELD = "#64748b"
C1, C2, C3 = "#2563eb", "#ea580c", "#0d9488"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "axes.axisbelow": True,
        "legend.framealpha": 0.9,
    }
)

PARAMS = get_parameters("H_diabatic")


# ---------------------------------------------------------------------------
# 1. Rate vs field overlay (the first example of the page)
# ---------------------------------------------------------------------------


def fig_rate_vs_field():
    pulse = create_pulse(800.0, 1e14, 0.0, 2.0)
    t, rate = rate_from_pulse(pulse, PARAMS, return_time=True)
    P = probability_from_pulse(pulse, PARAMS)

    t_fs = np.asarray(AtomicUnits.au_to_fs(t))
    E_t = np.squeeze(np.asarray(pulse.electric_field(t)))
    rate = np.asarray(rate)

    fig, ax_e = plt.subplots(figsize=(7.5, 3.4))
    ax_e.plot(t_fs, E_t, color=C_FIELD, lw=1.4, label=r"$E(t)$")
    ax_e.set_xlabel("Time $t$ (fs)")
    ax_e.set_ylabel(r"$E(t)$ (a.u.)", color=C_FIELD)
    ax_e.tick_params(axis="y", labelcolor=C_FIELD)
    ax_e.set_xlim(-10, 10)

    ax_r = ax_e.twinx()
    ax_r.plot(t_fs, rate * 1e3, color=C1, lw=1.8, label=r"$\Gamma(t)$")
    ax_r.set_ylabel(r"$\Gamma(t)$ ($10^{-3}$ a.u.)", color=C1)
    ax_r.tick_params(axis="y", labelcolor=C1)
    ax_r.set_ylim(bottom=0.0)
    ax_r.grid(False)

    ax_e.set_title(
        rf"H (H_diabatic), 800 nm, $10^{{14}}$ W/cm$^2$, 2-cycle:   "
        rf"$P = {float(P):.3e}$"
    )
    fig.tight_layout()
    fig.savefig(OUT / "gs_rate_vs_field.png")
    plt.close(fig)
    print(f"rate_vs_field: max rate {rate.max():.6e} a.u., P = {float(P):.6e}")


# ---------------------------------------------------------------------------
# 2. Sensitivity of the rate and probability to the sampled field
# ---------------------------------------------------------------------------


def fig_drate_dfield():
    base = create_pulse(800.0, 1e14, 0.0, 2.0)
    t0, t1 = base.time_interval()
    t_s = jnp.linspace(t0, t1, 1185)
    E_s = jnp.asarray(base.electric_field(t_s))
    grid = Grid(t_min=float(t0), t_max=float(t1), dt=2.0, dT=0.25)

    def probability_of(E_samples):
        fields = prepare(DataPulse(t_s, E=E_samples), grid)
        return ionization_probability(fields, grid, PARAMS)

    def rate_at_maximum(E_samples):
        fields = prepare(DataPulse(t_s, E=E_samples), grid)
        i_max = int(np.argmin(np.abs(np.asarray(grid.t_grid))))
        return ionization_rate(fields, grid, PARAMS)[i_max]

    dP_dE = np.squeeze(np.asarray(jax.grad(probability_of)(E_s)))
    dG_dE = np.squeeze(np.asarray(jax.grad(rate_at_maximum)(E_s)))
    assert np.isfinite(dP_dE).all() and np.isfinite(dG_dE).all()

    # The raw per-sample gradient carries a period-4 comb from the Simpson
    # weights of E -> A and the Hermite interpolation stencil; the physical
    # functional derivative is its smooth part.  Contract with a narrow
    # Gaussian bump (sigma = 5 a.u. ~ 1/20 optical cycle, unit area), i.e.
    # plot the response of P to a smooth, narrow field perturbation at t'.
    dt_s = float(t_s[1] - t_s[0])
    sigma = 5.0  # a.u. of time
    half = int(6 * sigma / dt_s)
    kern = np.exp(-0.5 * (np.arange(-half, half + 1) * dt_s / sigma) ** 2)
    kern /= kern.sum() * dt_s  # unit time-integral: response per unit (E x t)
    dP_dE = np.convolve(dP_dE, kern, mode="same")
    dG_dE = np.convolve(dG_dE, kern, mode="same")

    t_fs = np.asarray(AtomicUnits.au_to_fs(t_s))
    fig, (ax_e, ax_p, ax_g) = plt.subplots(
        3, 1, figsize=(7.5, 6.2), sharex=True, height_ratios=[1, 1, 1]
    )
    ax_e.plot(t_fs, np.squeeze(np.asarray(E_s)), color=C_FIELD, lw=1.4)
    ax_e.set_ylabel(r"$E(t')$ (a.u.)")

    ax_p.plot(t_fs, dP_dE, color=C1, lw=1.6)
    ax_p.set_ylabel(r"$\partial P/\partial E(t')$")

    ax_g.plot(t_fs, dG_dE, color=C2, lw=1.6)
    ax_g.axvline(0.0, color="0.35", lw=0.9, ls=":")
    ax_g.annotate(
        r"rate evaluated at $t=0$",
        xy=(0.0, 0.82),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=9,
        color="0.25",
    )
    ax_g.set_ylabel(r"$\partial \Gamma(0)/\partial E(t')$")
    ax_g.set_xlabel("Sample time $t'$ (fs)")
    ax_g.set_xlim(-10, 10)

    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(OUT / "gs_drate_dfield.png")
    plt.close(fig)
    print(
        f"drate_dfield: max|dP/dE| = {np.abs(dP_dE).max():.4e}, "
        f"max|dGamma(0)/dE| = {np.abs(dG_dE).max():.4e}, all finite"
    )


# ---------------------------------------------------------------------------
# 3. TIPTOE: delta P(tau) tracks the probe field
# ---------------------------------------------------------------------------


def fig_tiptoe():
    pump = create_pulse(800.0, 1e14, 0.0, 2.0)
    probe = create_pulse(800.0, 1e10, 0.0, 4.0)

    tiptoe = TIPTOE(pump, probe)
    # The full Nyquist delay array samples against E_g and spans the whole
    # overlap window (3399 delays here).  For the figure, the central probe
    # oscillations are the story: restrict to |tau| <= 400 a.u. and stride to
    # ~85 samples per probe period, which keeps the memory footprint and the
    # kernel work small.  (PumpProbe.precompute chunks the delay axis against
    # the memory budget either way.)
    delays = tiptoe.return_delay_array(params=PARAMS, oversample=8.0)
    delays = delays[np.abs(delays) <= 400.0][::4]
    signal = np.asarray(tiptoe.signal(PARAMS, delays))

    # The probe field at the pump maximum, as a function of delay: E_probe(-tau).
    E_probe = np.squeeze(np.asarray(probe.electric_field(jnp.asarray(-delays))))

    d_fs = np.asarray(AtomicUnits.au_to_fs(delays))
    fig, ax_s = plt.subplots(figsize=(7.5, 3.4))
    ax_s.plot(d_fs, signal * 1e5, color=C1, lw=1.8, label=r"$\Delta P(\tau)$")
    ax_s.set_xlabel(r"Pump--probe delay $\tau$ (fs)")
    ax_s.set_ylabel(r"$\Delta P(\tau)$ ($10^{-5}$)", color=C1)
    ax_s.tick_params(axis="y", labelcolor=C1)

    ax_e = ax_s.twinx()
    ax_e.plot(
        d_fs, E_probe * 1e5, color=C_FIELD, lw=1.2, ls="--", label=r"$E_{\rm probe}$"
    )
    ax_e.set_ylabel(r"$E_{\rm probe}(-\tau)$ ($10^{-5}$ a.u.)", color=C_FIELD)
    ax_e.tick_params(axis="y", labelcolor=C_FIELD)
    ax_e.grid(False)

    ax_s.set_title("TIPTOE: differential yield vs the probe waveform")
    fig.tight_layout()
    fig.savefig(OUT / "gs_tiptoe.png")
    plt.close(fig)
    print(
        f"tiptoe: {len(delays)} delays, max|signal| = {np.abs(signal).max():.4e}, "
        f"max|E_probe| = {np.abs(E_probe).max():.4e}"
    )


# ---------------------------------------------------------------------------
# 4. Polarization: ellipses and their rates
# ---------------------------------------------------------------------------


def fig_polarization():
    p_lin = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 1, 0])
    p_ell = create_elliptical_pulse(
        wavelength_nm=800.0,
        intensity_Wcm2=1.2e14,
        cep=0.0,
        fwhm_cycles=2.0,
        ellipticity=0.3,
        angle_deg=45.0,
    )
    p_cir = create_circular_pulse(800.0, 1.2e14, 0.0, 2.0, handedness="right")

    cases = [
        ("linear [110]", p_lin, C1, "-"),
        (r"elliptical $\epsilon=0.3$", p_ell, C2, "--"),
        ("circular", p_cir, C3, "-."),
    ]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 3.6), width_ratios=[1, 1.6])
    for name, pulse, color, ls in cases:
        t_grid = jnp.linspace(*pulse.time_interval(), 2000)
        E = np.asarray(pulse.electric_field(t_grid))
        ax_l.plot(
            E[:, 0],
            E[:, 1] if E.shape[1] > 1 else 0 * E[:, 0],
            color=color,
            lw=1.1,
            ls=ls,
        )

        t, rate = pulse.ionization_rate(PARAMS, return_time=True)
        P = pulse.ionization_probability(PARAMS)
        ax_r.plot(
            np.asarray(AtomicUnits.au_to_fs(t)),
            np.asarray(rate) * 1e3,
            color=color,
            ls=ls,
            lw=1.6,
            label=f"{name}:  $P$ = {float(P):.2e}",
        )
        print(f"polarization {name}: P = {float(P):.6e}")

    ax_l.set_xlabel(r"$E_x$ (a.u.)")
    ax_l.set_ylabel(r"$E_y$ (a.u.)")
    ax_l.set_aspect("equal")
    ax_l.set_title("Field trace")

    ax_r.set_xlabel("Time $t$ (fs)")
    ax_r.set_ylabel(r"$\Gamma(t)$ ($10^{-3}$ a.u.)")
    ax_r.set_xlim(-10, 10)
    ax_r.set_title("Sub-cycle rate (H_diabatic)")
    ax_r.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "gs_polarization.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_rate_vs_field()
    fig_drate_dfield()
    fig_tiptoe()
    fig_polarization()
    print("figures written to", OUT)
