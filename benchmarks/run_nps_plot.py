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

    # 1. Setup Orthogonal Pump and Probe Pulses
    # Pump polarized along X [1, 0, 0], Probe polarized along Y [0, 1, 0]
    pump = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 0, 0])
    probe = create_pulse(800.0, 3e12, 0.0, 2.0, polarization=[0, 1, 0])

    delays_fs = np.linspace(-15.0, 15.0, 61)
    delays_au = delays_fs * 41.341374575751

    # Entire batch in one pass: pump alone, probe alone, followed by sum of pulses at each delay
    pulses = [pump, probe] + [
        SumOfPulses([pump, probe], delays=[0.0, tau]) for tau in delays_au
    ]

    print(f"1. Precomputing fields for {len(pulses)} pulses in batch...")
    t0 = time.perf_counter()
    raw_fields, grid = prepare_batch(pulses, dt=2.0, dT=0.25, refine=1)
    t_prep = time.perf_counter() - t0
    print(f"   Done in {t_prep:.2f} s (shared grid: n_t={grid.n_t}, n_T={grid.n_T})")

    params = get_parameters("SiO2_TBmBJ").to_kernel_params()

    # 2. Define Mass Tensors
    # Isotropic: m_eff = 0.5 a.u. (inv_m = 2.0 * I)
    # Anisotropic A: pump sees light mass (inv_m_xx=2.0), probe sees heavy mass (inv_m_yy=0.67)
    # Anisotropic B: pump sees heavy mass (inv_m_xx=0.67), probe sees light mass (inv_m_yy=2.0)
    m_iso = np.diag([2.0, 2.0, 2.0])
    m_aniso_A = np.diag([2.0, 0.67, 1.0])
    m_aniso_B = np.diag([0.67, 2.0, 1.0])

    print("2. Contracting medium tensors (Layer 2)...")
    t0 = time.perf_counter()
    f_iso = contract_medium(raw_fields, m_iso)
    f_aniso_A = contract_medium(raw_fields, m_aniso_A)
    f_aniso_B = contract_medium(raw_fields, m_aniso_B)
    print(f"   Done in {time.perf_counter() - t0:.3f} s")

    print("3. Evaluating ionization probabilities with automatic chunking...")
    t0 = time.perf_counter()
    p_iso = ionization_probability_batch(f_iso, grid, params, chunk_size="auto")
    p_aniso_A = ionization_probability_batch(f_aniso_A, grid, params, chunk_size="auto")
    p_aniso_B = ionization_probability_batch(f_aniso_B, grid, params, chunk_size="auto")
    # Block for accurate timing
    p_iso.block_until_ready()
    p_aniso_A.block_until_ready()
    p_aniso_B.block_until_ready()
    t_eval = time.perf_counter() - t0
    print(
        f"   Evaluated 3 x {len(pulses)} = {3*len(pulses)} pulses in {t_eval:.2f} s ({t_eval/(3*len(pulses))*1e3:.1f} ms/pulse)"
    )

    # 4. Extract Signals
    p_pump_iso = float(p_iso[0])
    delta_p_iso = np.asarray(p_iso[2:]) - p_pump_iso

    p_pump_A = float(p_aniso_A[0])
    delta_p_A = np.asarray(p_aniso_A[2:]) - p_pump_A

    p_pump_B = float(p_aniso_B[0])
    delta_p_B = np.asarray(p_aniso_B[2:]) - p_pump_B

    # 5. Plot Results
    print("4. Plotting results...")
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    ax.plot(
        delays_fs,
        delta_p_iso,
        label=r"Isotropic ($m_{xx}^{-1}=2.0, m_{yy}^{-1}=2.0$ a.u.)",
        color="#1f77b4",
        lw=2,
    )
    ax.plot(
        delays_fs,
        delta_p_A,
        label=r"Anisotropic A ($m_{xx}^{-1}=2.0, m_{yy}^{-1}=0.67$ a.u.)",
        color="#2ca02c",
        lw=2,
    )
    ax.plot(
        delays_fs,
        delta_p_B,
        label=r"Anisotropic B ($m_{xx}^{-1}=0.67, m_{yy}^{-1}=2.0$ a.u.)",
        color="#d62728",
        lw=2,
        ls="--",
    )

    ax.set_xlabel(r"Pump-Probe Delay $\tau$ (fs)", fontsize=11)
    ax.set_ylabel(
        r"$\Delta P(\tau) = P_{\mathrm{pump+probe}}(\tau) - P_{\mathrm{pump}}$",
        fontsize=11,
    )
    ax.set_title(
        r"Orthogonal Polarization Transient Ionization (NPS-like) in $\mathrm{SiO}_2$",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3, ls=":")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    os.makedirs("docs/_static", exist_ok=True)
    out_path = "docs/_static/nps_sumofpulses_delta_p.png"
    fig.savefig(out_path, dpi=200)
    print(f"   Successfully saved plot to {out_path}")
    print(f"Total time elapsed: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
