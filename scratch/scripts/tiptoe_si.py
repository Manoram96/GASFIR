"""TIPTOE in silicon: a 1000 nm single-cycle pump gate sampling long-wave probes.

    python scratch/scripts/tiptoe_si.py

Pump: 1000 nm, 0.3 V/A, one-cycle (intensity FWHM), cos^8, CEP 0.
Probe: 2000 and 4000 nm, one cycle each, same envelope and CEP.

One figure per probe amplitude -- 1e-2, 1e-4 and 1e-6 V/A, each a hundredth of
the one before.  Everything else is identical between the three, so what the set
shows is whether the trace shape is already in the perturbative limit at 1e-2
V/A or still carries a response nonlinear in the probe.

The delay trace is the yield modulation

    S(tau) = P(pump + probe@tau) - P(pump alone),

which to first order in the weak probe tracks E_probe(-tau); with a CEP-0 cos^8
pulse E_probe is even in tau, so it should track E_probe(tau) itself.

Four panels each:

* the two normalised traces against the (single, scale-free) probe waveform,
  the delay axis in units of each probe's own optical cycle;
* the pump-only ionisation rate, which is the sampling gate;
* the differential rate ``r(pump+probe@tau) - r(pump)`` at tau = 0;
* the same at tau = T_pump/2, where the probe crest sits on the pump's first
  secondary (negative) half cycle.

The two differential panels are the point of the figure: the gate is not a
single burst but one strong half cycle plus two weaker ones of opposite sign,
and those contribute to S(tau) with opposite sign.  How completely they cancel
is what decides whether the trace reproduces the probe waveform.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

import jax

jax.config.update("jax_enable_x64", True)

from gasfir_jax import create_pulse  # noqa: E402
from gasfir_jax.grids import Grid, dT_for_pulses  # noqa: E402
from gasfir_jax.kernel import KernelParams  # noqa: E402
from gasfir_jax.observables import (  # noqa: E402
    ionization_probability,
    ionization_rate,
    prepare,
)
from gasfir_jax.pulses import DelayedPulse, SumOfPulses  # noqa: E402
from gasfir_jax.units import AtomicUnits as AU  # noqa: E402

OUT = _REPO / "scratch" / "tiptoe_si"
OUT.mkdir(parents=True, exist_ok=True)

# --- the pulses ------------------------------------------------------------
PUMP_NM = 1000.0
PUMP_VA = 0.3
PROBE_NM = (2000.0, 4000.0)
#: One figure per amplitude, each 1/100 of the previous one.
PROBE_VA = (1e-2, 1e-4, 1e-6)
FWHM_CYCLES = 1.0  # both pump and probe, intensity FWHM
N_DELAY = 51  # "around 50 delay points"
DELAY_CYCLES = 1.5  # scanned to +-this many probe cycles

#: The window is the pump's support widened by this.  Ionisation happens where
#: the pump is, so the pump-only yield is already converged at 1 -- but the
#: window also caps the excursion half-time T, and the slowly varying probe
#: needs the long-T tail.  Measured on S(tau) at 2000 and 8000 nm: scale 1 is
#: 1.5 % off at 8000 nm, scale 1.6 and above agree to ~1 %, and halving dT
#: moves nothing.
WINDOW_SCALE = 2.0

#: Si, TBmBJ.  The legacy Si_TBmBJ retrieval result (a0 15353.94 per 8-atom
#: cell -> per atom here, the convention of gasfir_jax.parameter_sets); a4, a5,
#: a6 were not fitted and keep their defaults.  The stored ``Si_TBmBJ`` entry in
#: parameter_sets carries only E_g and a0 and is flagged unverified, so it
#: cannot be used on its own.  a0 is an overall factor: it sets the vertical
#: scale of the rate panel and cancels from every normalised trace.
#: m_eff = 0.104 matters here -- Data/results/Si_TBmBJ/fit.py records that below
#: ~0.08 this model's slow-field (TIPTOE) response changes sign, so 0.104 sits
#: not far above that crossing.
SI = KernelParams(
    E_g=0.104, m_eff=0.104, a0=15353.94 / 8.0, a1=18.57, a2=0.82, a3=9.084
)

# --- palette (dataviz reference instance, slots 1-2; validated all-pairs) ---
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
GREY = "#a8a7a0"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3de"


def _field_pulse(wavelength_nm: float, amplitude_VA: float):
    """A one-cycle cos^8 pulse of the given *carrier field* amplitude."""
    intensity = float(AU.field_au_to_intensity_Wcm2(AU.VA_to_au(amplitude_VA)))
    return create_pulse(wavelength_nm, intensity, 0.0, FWHM_CYCLES)


def _E(pulse, t):
    """E(t) = -dA/dt on a time array, first polarization component."""
    E = jax.vmap(jax.jacfwd(pulse.vector_potential))(np.asarray(t, dtype=float))
    return -np.asarray(E)[:, 0]


def _norm(y):
    """Scale to unit peak, keeping the sign."""
    m = np.max(np.abs(y))
    return y / m if m > 0 else y


def _slug(amplitude_VA: float) -> str:
    return f"{amplitude_VA:.0e}".replace("e-0", "e-")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--probes", type=float, nargs="+", default=list(PROBE_NM), metavar="NM",
        help="probe wavelengths in nm (default: %(default)s)",
    )
    p.add_argument(
        "--probe-va", type=float, nargs="+", default=list(PROBE_VA), metavar="VA",
        help="probe field amplitudes in V/A, one figure each "
             "(default: %(default)s)",
    )
    p.add_argument(
        "--m-eff", type=float, default=SI.m_eff,
        help="effective mass; the one parameter the slow-field response is "
             "sensitive to (default: %(default)s)",
    )
    p.add_argument(
        "--tag", default="", metavar="TEXT",
        help="appended to every output filename, so a non-default run does not "
             "overwrite the standard set",
    )
    return p.parse_args(argv)


def _dress(ax, xlabel, ylabel, title):
    ax.axhline(0.0, color=GRID, lw=1.0, zorder=0)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, pad=7)


def figure(probe_VA, probe_nm, params, stem, cycles, traces, E_shape, t_au,
           r_pump, E_pump_t, P_pump, d_rates, delay_labels, T_pump):
    """One four-panel figure for a single probe amplitude."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "axes.titlecolor": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(12.0, 7.4))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.45, 1.0], hspace=0.58, wspace=0.27,
        left=0.065, right=0.955, top=0.875, bottom=0.085,
    )
    ax_tr = fig.add_subplot(gs[0, 0])
    ax_rate = fig.add_subplot(gs[0, 1])
    ax_d0 = fig.add_subplot(gs[1, 0])
    ax_d1 = fig.add_subplot(gs[1, 1])

    # (1) the traces
    ax_tr.plot(
        cycles, E_shape, color=GREY, lw=2.2, zorder=1,
        label="probe E-field (normalised)",
    )
    ends = []
    for nm, colour in zip(probe_nm, SERIES):
        y = _norm(traces[nm])
        r = np.corrcoef(y, E_shape)[0, 1]
        ax_tr.plot(cycles, y, color=colour, lw=1.8, zorder=3)
        ax_tr.plot(
            cycles, y, "o", ms=3.4, color=colour, mec="white", mew=0.6, zorder=4,
            label=f"{nm:.0f} nm probe  (r = {r:+.2f})",
        )
        ends.append([y[-1], f"{nm:.0f} nm", colour])
    # direct labels (the relief a low-contrast series obliges), pushed apart so
    # traces that end at nearly the same height stay readable.
    ends.sort(key=lambda e: e[0])
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.13)
    for y_lab, text, colour in ends:
        ax_tr.annotate(
            text, (cycles[-1], y_lab), xytext=(6, 0),
            textcoords="offset points", color=colour, fontsize=8.5,
            va="center", fontweight="bold", annotation_clip=False,
        )
    _dress(
        ax_tr,
        "pump–probe delay τ  (probe optical cycles)",
        "normalised signal",
        f"TIPTOE trace  S(τ) = P(pump+probe) − P(pump),  P(pump) = {P_pump:.3e}",
    )
    ax_tr.set_xlim(cycles[0], cycles[-1] + 0.22)
    ax_tr.set_ylim(-1.25, 1.25)
    ax_tr.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=4,
                 bbox_to_anchor=(0.0, -0.16), columnspacing=1.6,
                 handletextpad=0.5)

    # (2) the gate
    ax_rate.plot(t_au / T_pump, r_pump, color=INK, lw=1.8)
    ax_rate.fill_between(t_au / T_pump, 0, r_pump, color=INK, alpha=0.08, lw=0)
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        ax_rate.axvline(frac, color=GRID, lw=0.9, ls=(0, (4, 3)), zorder=0)
    _dress(
        ax_rate,
        "time  (pump optical cycles)",
        "ionisation rate  (a.u., per atom)",
        "pump-only rate — the sampling gate",
    )
    ax_rate.set_xlim(-1.3, 1.3)
    ax_rate.margins(y=0.22)
    i_main = int(np.argmax(r_pump))
    ax_rate.annotate(
        "main half cycle\n(sampled at τ = 0)",
        (t_au[i_main] / T_pump, r_pump[i_main]),
        xytext=(-16, 4), textcoords="offset points", ha="right", va="bottom",
        fontsize=8.5, color=INK2,
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
    )
    mask = (t_au / T_pump > 0.25) & (t_au / T_pump < 0.8)
    j = int(np.argmax(np.where(mask, r_pump, -np.inf)))
    ax_rate.annotate(
        "secondary\n(sampled at τ = T/2)", (t_au[j] / T_pump, r_pump[j]),
        xytext=(14, 26), textcoords="offset points", ha="left",
        fontsize=8.5, color=INK2,
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
    )

    # (3,4) the differential rates
    for ax, (tau, title) in zip((ax_d0, ax_d1), delay_labels):
        ax.plot(
            t_au / T_pump, _norm(E_pump_t), color=GREY, lw=1.6, zorder=1,
            label="pump E-field (normalised)",
        )
        for nm, colour in zip(probe_nm, SERIES):
            ax.plot(t_au / T_pump, _norm(d_rates[tau][nm]), color=colour,
                    lw=1.8, zorder=3, label=f"{nm:.0f} nm")
        _dress(ax, "time  (pump optical cycles)", "normalised Δ rate", title)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.45, 1.45)
    ax_d0.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2,
                 columnspacing=1.2, handletextpad=0.5)

    probe_list = " / ".join(f"{nm:.0f}" for nm in probe_nm)
    fig.suptitle(
        f"TIPTOE in Si (TBmBJ GASFIR):  {PUMP_NM:.0f} nm, {PUMP_VA} V/Å "
        f"single-cycle pump  ·  {probe_list} nm, {probe_VA:g} V/Å "
        f"single-cycle probes  ·  m_eff = {params.m_eff:g}",
        x=0.065, ha="left", fontsize=11.5, y=0.972,
    )
    fig.text(
        0.065, 0.922,
        "Δ rate = r(pump+probe) − r(pump).  Every curve is scaled to unit peak "
        "with its sign kept, so a trace running against the grey reference is a "
        "genuine sign inversion, not a plotting choice.",
        ha="left", fontsize=8.5, color=INK2,
    )

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=170)
    plt.close(fig)
    return OUT / f"{stem}.png"


def main(argv=None) -> None:
    args = parse_args(argv)
    probe_nm = tuple(args.probes)
    probe_va = tuple(args.probe_va)
    params = SI._replace(m_eff=args.m_eff)
    tag = f"_{args.tag}" if args.tag else ""

    pump = _field_pulse(PUMP_NM, PUMP_VA)
    T_pump = 2.0 * np.pi / float(AU.wavelength_nm_to_omega_au(PUMP_NM))
    T_probe = {
        nm: 2.0 * np.pi / float(AU.wavelength_nm_to_omega_au(nm)) for nm in probe_nm
    }

    # The grid is shared by all three amplitudes: dT is set by the spectrum,
    # which the amplitude does not touch, so everything compiles once.
    dt = 2.0
    dT = dT_for_pulses(
        [pump, *(_field_pulse(nm, probe_va[0]) for nm in probe_nm)], dt
    )
    t_min, t_max = (WINDOW_SCALE * x for x in pump.time_interval())
    grid = Grid(t_min=t_min, t_max=t_max, dt=dt, dT=dT, exact_window=True)
    print(
        f"grid: dT={dT:g}  n_t={grid.n_t}  n_T={grid.n_T}  "
        f"kernel={grid.n_t * grid.n_T / 1e6:.2f} M elements",
        flush=True,
    )

    t_au = np.asarray(grid.t_grid)
    E_pump_t = _E(pump, t_au)

    # --- pump alone, once --------------------------------------------------
    f_pump = prepare(pump, grid)
    P_pump = float(ionization_probability(f_pump, grid, params))
    r_pump = np.asarray(ionization_rate(f_pump, grid, params))
    print(f"pump alone: P = {P_pump:.8e}  (peak rate {r_pump.max():.3e} a.u.)\n")

    def P_at(probe, delay):
        combined = SumOfPulses([pump, DelayedPulse(probe, float(delay))])
        return float(ionization_probability(prepare(combined, grid), grid, params))

    def rate_at(probe, delay):
        combined = SumOfPulses([pump, DelayedPulse(probe, float(delay))])
        return np.asarray(ionization_rate(prepare(combined, grid), grid, params))

    cycles = np.linspace(-DELAY_CYCLES, DELAY_CYCLES, N_DELAY)
    delay_labels = (
        (0.0, "Δ rate at τ = 0\nprobe crest on the main half cycle"),
        (
            0.5 * T_pump,
            "Δ rate at τ = T_pump/2\nprobe crest on a secondary half cycle",
        ),
    )
    summary = {}

    for probe_VA in probe_va:
        probes = {nm: _field_pulse(nm, probe_VA) for nm in probe_nm}
        print(f"--- probe {probe_VA:g} V/A " + "-" * 40, flush=True)
        t_start = time.time()

        traces, delays_au = {}, {}
        for nm in probe_nm:
            taus = cycles * T_probe[nm]
            S = np.array([P_at(probes[nm], tau) - P_pump for tau in taus])
            traces[nm], delays_au[nm] = S, taus
            peak = float(np.max(np.abs(S)))
            r = float(np.corrcoef(_norm(S), _norm(_E(probes[nm], taus)))[0, 1])
            summary[(probe_VA, nm)] = (peak, r)
            print(
                f"{nm:6.0f} nm: |S|max = {peak:.4e} "
                f"({peak / P_pump * 100:7.4f} % of P_pump), "
                f"|S|max / E_probe = {peak / probe_VA:.4e},  r = {r:+.4f}",
                flush=True,
            )

        E_shape = _norm(_E(probes[probe_nm[0]], cycles * T_probe[probe_nm[0]]))
        d_rates = {
            tau: {nm: rate_at(probes[nm], tau) - r_pump for nm in probe_nm}
            for tau, _ in delay_labels
        }

        np.savez(
            OUT / f"tiptoe_si_probe{_slug(probe_VA)}{tag}.npz",
            probe_VA=probe_VA,
            cycles=cycles,
            t_au=t_au,
            r_pump=r_pump,
            E_pump=E_pump_t,
            P_pump=P_pump,
            **{f"S_{int(nm)}": traces[nm] for nm in probe_nm},
            **{f"tau_au_{int(nm)}": delays_au[nm] for nm in probe_nm},
            **{
                f"drate_{int(round(tau))}_{int(nm)}": d_rates[tau][nm]
                for tau, _ in delay_labels
                for nm in probe_nm
            },
        )
        stem = f"tiptoe_si_probe{_slug(probe_VA)}{tag}"
        png = figure(probe_VA, probe_nm, params, stem, cycles, traces, E_shape,
                     t_au, r_pump, E_pump_t, P_pump, d_rates, delay_labels,
                     T_pump)
        n_eval = N_DELAY * len(probe_nm) + 2 * len(probe_nm)
        print(f"{n_eval} evaluations in {time.time() - t_start:.1f} s -> {png}\n")

    # --- is the response linear in the probe yet? --------------------------
    print("linearity:  |S|max / E_probe should be amplitude-independent")
    for nm in probe_nm:
        row = "  ".join(
            f"{v:g} V/A: {summary[(v, nm)][0] / v:.4e} (r {summary[(v, nm)][1]:+.3f})"
            for v in probe_va
        )
        print(f"{nm:6.0f} nm   {row}")


if __name__ == "__main__":
    main()
