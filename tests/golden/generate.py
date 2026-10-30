"""Generate golden reference data from **legacy** GASFIR.

Run this in an environment where the legacy ``gasfir`` package (numba build) is
importable -- *not* in the gasfir_jax env.  It is not part of CI; the ``.npz``
files it writes are committed so equivalence tests stay fast and hermetic.

    conda activate gasfir
    PYTHONPATH=/path/to/legacy/src python tests/golden/generate.py

The reference implementation is pinned to legacy commit 0416be5 (v1.0.2).
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import numpy as np

import gasfir
from gasfir.kernels import Kernel_jit, KernelParams
from gasfir.pulse import create_pulse
from gasfir.utils import integrate_oscillating_function_jit as IOF

HERE = Path(__file__).parent

# (label, wavelength_nm, intensity_Wcm2, cep, fwhm_cycles)
PULSES = [
    ("w800_i1e14_cep0_fw1", 800, 1e14, 0.0, 1.0),
    ("w800_i1e14_cep0_fw2", 800, 1e14, 0.0, 2.0),
    ("w800_i5e13_cepPi4_fw1", 800, 5e13, np.pi / 4, 1.0),
    ("w400_i1e14_cep0_fw2", 400, 1e14, 0.0, 2.0),
    ("w2000_i1e14_cep0_fw1", 2000, 1e14, 0.0, 1.0),
]

# Parameter sets exercised.  H_SFA/H_diabatic are atomic (m_eff == 1);
# SiO2_Ulmic is a solid and is the only path that touches m_eff != 1.
PARAM_SETS = {
    "H_SFA": dict(
        a0=3.376633520215513,
        a1=3.5,
        a2=2.035789354025642,
        E_g=0.5,
        a3=0.27574597131861167,
        a4=0.0,
    ),
    "H_diabatic": dict(
        a0=6.5145636716865285,
        a1=3.5,
        a2=3.412961064100051,
        E_g=0.5,
        a3=3.1901975961759295,
        a4=-0.5,
    ),
    "custom_a4pos": dict(
        a0=1.0, a1=1.0, a2=1.0, E_g=0.5, a3=0.0, a4=1.0, a5=1.0, a6=1.0
    ),
    "SiO2_like": dict(
        a0=0.0194, a1=1.5, a2=0.8, E_g=0.347, a3=-5.68, a4=0.0, m_eff=0.235
    ),
    "with_alphaPol": dict(
        a0=3.376633520215513,
        a1=3.5,
        a2=2.035789354025642,
        E_g=0.5,
        a3=0.27574597131861167,
        a4=0.0,
        αPol=0.7,
    ),
}

DT, DTT = 2.0, 0.25


def _grid(pulse, dt=DT, dT=DTT):
    """Reproduce the grid legacy builds internally, so we can compare arrays."""
    t_min, t_max = pulse.get_time_interval()
    a1_inj = int(max(abs(t_min), abs(t_max))) + 1
    t_grid = np.ascontiguousarray(np.arange(int(t_min), int(t_max) + dt, dt))
    T_grid = np.ascontiguousarray(np.arange(0, a1_inj + dT, dT, dtype=np.float64))
    return t_grid, T_grid


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)

    fields, kernels, rates, probs = {}, {}, {}, {}

    for label, wl, inten, cep, fw in PULSES:
        pulse = create_pulse(wavel=wl, intens=inten, cep=cep, fwhmCyc=fw)
        t_grid, T_grid = _grid(pulse)

        # --- dense field grid, exactly as Kernel_jit builds it ---
        t_min, t_max = pulse.get_time_interval()
        a1_inj = int(max(abs(t_min), abs(t_max))) + 1
        N = int(a1_inj // DTT) + 1
        tAr = np.arange(-N, N + 1, 1.0) * DTT

        fields[f"{label}/t_dense"] = tAr
        fields[f"{label}/A"] = pulse.get_vector_potential(tAr)
        fields[f"{label}/E"] = pulse.get_electric_field(tAr)
        fields[f"{label}/intA"] = pulse.get_cummulative_vector_potential(tAr)
        fields[f"{label}/intA2"] = pulse.get_cummulative_vector_potential_squared(tAr)
        fields[f"{label}/intE2"] = pulse.get_cummulative_electric_field_squared(tAr)
        fields[f"{label}/t_grid"] = t_grid
        fields[f"{label}/T_grid"] = T_grid
        fields[f"{label}/tau"] = np.array(pulse.tau)
        fields[f"{label}/w0"] = np.array(pulse.w0)
        fields[f"{label}/A0"] = np.array(pulse.A0)

        for pname, pdict in PARAM_SETS.items():
            key = f"{label}/{pname}"
            f0, phase0 = Kernel_jit(t_grid, T_grid, pulse, pdict, kernel_type="GASFIR")
            kernels[f"{key}/f0"] = f0
            kernels[f"{key}/phase0"] = phase0

            rate = 2.0 * np.real(IOF(T_grid, f0, phase0))
            rates[key] = rate

            p = gasfir.get_diabatic_ionization_probability(
                pulse=pulse, param_dict=pdict, dt=DT, dT=DTT
            )
            probs[key] = np.array(float(p))
            print(f"{key:44s} P = {float(p):.12e}")

    np.savez_compressed(HERE / "fields.npz", **fields)
    np.savez_compressed(HERE / "kernel_matrices.npz", **kernels)
    np.savez_compressed(HERE / "rates.npz", **rates)
    np.savez_compressed(HERE / "probabilities.npz", **probs)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(gasfir.__file__).parents[2],
            text=True,
        ).strip()
    except Exception:
        commit = "unknown"

    manifest = {
        "legacy_version": getattr(gasfir, "__version__", "unknown"),
        "legacy_commit": commit,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dt": DT,
        "dT": DTT,
        "pulses": [list(p) for p in PULSES],
        "param_sets": {
            k: {kk: float(vv) for kk, vv in v.items()} for k, v in PARAM_SETS.items()
        },
    }
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote golden data to {HERE}")


if __name__ == "__main__":
    main()
