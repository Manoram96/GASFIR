import os

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gasfir import (
    SumOfPulses,
    contract_medium,
    create_pulse,
    get_parameters,
    ionization_probability_batch,
    prepare_batch,
)


def main():
    t_start = time.perf_counter()

    # Fixed anisotropic crystal effective mass tensor:
    # m_x = 0.5 a.u. (inv_m_xx = 2.0), m_y = 1.5 a.u. (inv_m_yy = 0.67)
    m_aniso = np.diag([2.0, 0.67, 1.0])
    params = get_parameters("SiO2_TBmBJ").to_kernel_params()

    # Fixed pump along crystal X axis [1, 0, 0]
    pump = create_pulse(800.0, 2.5e13, 0.0, 2.0, polarization=[1, 0, 0])

    delays_fs = np.linspace(-12.0, 12.0, 61)
    delays_au = delays_fs * 41.341374575751

    probe_angles_deg = [90, 60, 45, 0]
    results = {}

    print("Running probe polarization angle scan in anisotropic SiO2...")
    for phi_deg in probe_angles_deg:
        phi = np.deg2rad(phi_deg)
        pol = [np.cos(phi), np.sin(phi), 0.0]
        probe = create_pulse(800.0, 2.5e12, 0.0, 2.0, polarization=pol)

        pulses = [pump, probe] + [
            SumOfPulses([pump, probe], delays=[0.0, tau]) for tau in delays_au
        ]

        # Prepare batch for this polarization angle
        t0 = time.perf_counter()
        raw_fields, grid = prepare_batch(pulses, dt=2.0, dT=0.0625, refine=1)
        f_contracted = contract_medium(raw_fields, m_aniso)

        p = ionization_probability_batch(f_contracted, grid, params, chunk_size="auto")
        p.block_until_ready()
        results[phi_deg] = (np.asarray(p), grid)
        print(
            f"  phi = {phi_deg:2d} deg: evaluated {len(pulses)} pulses in {time.perf_counter() - t0:.2f} s"
        )

    # Plotting
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    colors = {90: "#1f77b4", 60: "#ff7f0e", 45: "#2ca02c", 0: "#d62728"}
    for phi_deg in probe_angles_deg:
        p, _ = results[phi_deg]
        p_pump = p[0]
        delta_p = p[2:] - p_pump
        label = (
            f"$\\phi = {phi_deg}^\\circ$ ("
            + (
                "orthogonal"
                if phi_deg == 90
                else "parallel" if phi_deg == 0 else f"{phi_deg}° to pump"
            )
            + ")"
        )
        ax.plot(delays_fs, delta_p * 1e5, label=label, color=colors[phi_deg], lw=2)

    ax.set_xlabel(r"Pump-Probe Delay $\tau$ (fs)", fontsize=11)
    ax.set_ylabel(r"$\Delta P(\tau) \times 10^5$", fontsize=11)
    ax.set_title(
        r"Anisotropic Medium: Varying Probe Polarization Angle $\phi$ Relative to Crystal Axis",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    os.makedirs("docs/_static", exist_ok=True)
    out_path = "docs/_static/nps_probe_polarization_scan.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved plot to {out_path}")
    print(f"Total time elapsed: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
