import os

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gasfir import (
    SumOfPulses,
    create_pulse,
    get_parameters,
    ionization_probability_batch,
    prepare_batch,
)


def main():
    t_start = time.perf_counter()

    # 1. Diagonal crystal effective mass tensor in the crystal frame (a.u.)
    # Strong in-plane anisotropy: m_x = 0.5 a.u. (inv_m = 2.0), m_y = 1.5 a.u. (inv_m = 0.67)
    m_crystal_inv = np.diag([2.0, 0.67, 1.0])
    params = get_parameters("SiO2_TBmBJ").to_kernel_params()

    print("Crystal frame inverse effective mass tensor (strictly DIAGONAL):")
    print(m_crystal_inv)
    print()

    delays_fs = np.linspace(-12.0, 12.0, 61)
    delays_au = delays_fs * 41.341374575751

    # Orientation angles of the orthogonal pulse pair relative to the crystal axes
    angles_deg = [0, 15, 30, 45]
    results = {}
    effective_tensors = {}

    for alpha_deg in angles_deg:
        alpha = np.deg2rad(alpha_deg)
        # Two mutually orthogonal pulses: e1 . e2 = 0
        e1 = [np.cos(alpha), np.sin(alpha), 0.0]
        e2 = [-np.sin(alpha), np.cos(alpha), 0.0]

        pump = create_pulse(800.0, 2.5e13, 0.0, 2.0, polarization=e1)
        probe = create_pulse(800.0, 2.5e12, 0.0, 2.0, polarization=e2)

        pulses = [pump, probe] + [
            SumOfPulses([pump, probe], delays=[0.0, tau]) for tau in delays_au
        ]

        t0 = time.perf_counter()
        # prepare_batch receives the (3, 3) crystal tensor and automatically projects
        # it into the 2D joint polarization frame of the pulses
        fields_batch, grid = prepare_batch(
            pulses, inv_mass=m_crystal_inv, dt=2.0, dT=0.0625, refine=1
        )
        t_prep = time.perf_counter() - t0

        # The effective mass tensor for the sum of pulses (index 2 in batch)
        m_eff_sop = np.asarray(fields_batch.inv_mass[2])
        effective_tensors[alpha_deg] = m_eff_sop

        t0 = time.perf_counter()
        p = ionization_probability_batch(fields_batch, grid, params, chunk_size="auto")
        p.block_until_ready()
        t_eval = time.perf_counter() - t0

        results[alpha_deg] = np.asarray(p)
        print(f"Alpha = {alpha_deg:2d} deg:")
        print(f"  Projected M_eff^-1 =\n{np.round(m_eff_sop, 4)}")
        print(f"  Off-diagonal element M_12^-1 = {m_eff_sop[0, 1]:.4f} a.u.")
        print(f"  Prep: {t_prep:.2f} s, Eval: {t_eval:.2f} s")
        print()

    # Plot results
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    colors = {0: "#1f77b4", 15: "#ff7f0e", 30: "#2ca02c", 45: "#d62728"}
    for alpha_deg in angles_deg:
        p = results[alpha_deg]
        p_pump = p[0]
        delta_p = p[2:] - p_pump
        m_off = effective_tensors[alpha_deg][0, 1]
        label = f"$\\alpha = {alpha_deg}^\\circ$ ($M_{{12}}^{{-1}} = {m_off:.3f}$ a.u.)"
        ax.plot(delays_fs, delta_p * 1e5, label=label, color=colors[alpha_deg], lw=2)

    ax.set_xlabel(r"Pump-Probe Delay $\tau$ (fs)", fontsize=11)
    ax.set_ylabel(r"$\Delta P(\tau) \times 10^5$", fontsize=11)
    ax.set_title(
        r"Emergence of Off-Diagonal Mass Tensor from Orthogonal Pulses Tilted in Anisotropic Crystal",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    os.makedirs("docs/_static", exist_ok=True)
    out_path = "docs/_static/nps_orthogonal_pulses_crystal_tilt.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved plot to {out_path}")
    print(f"Total time elapsed: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
