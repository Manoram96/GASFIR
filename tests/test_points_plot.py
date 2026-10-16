"""scan_curves and generate_points_plot: the data-and-fit figure for scans."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gasfir_jax.datasets import build_dataset
from gasfir_jax.kernel import KernelParams
from gasfir_jax.normalization import Cell
from gasfir_jax.observables import ionization_probability_batch
from gasfir_jax.retrieval import generate_points_plot, scan_curves
from gasfir_jax.units import AtomicUnits

VALUES = dict(E_g=0.366, a0=3.33, a1=1.0, a2=4.0, a3=-3.0, a4=0.0, m_eff=0.26)


def _intens(e0):
    return float(AtomicUnits.field_au_to_intensity_Wcm2(AtomicUnits.VA_to_au(e0)))


def test_scan_curves_matches_the_kernel_pulse_by_pulse():
    fields, wl = [0.7, 1.0], [600.0, 800.0, 1000.0]
    curves = scan_curves(VALUES, fields, wl, n_buckets=2)
    assert curves.shape == (2, 3)
    # One pulse evaluated directly, on a converged grid.  Not the default one:
    # for a 1-cycle pulse the default dT is 0.3 % off here, while the curves'
    # shared grids take the finer dT of their shortest wavelength.
    one = pd.DataFrame(
        [dict(wavel=800.0, intens=_intens(1.0), cep=0.0, FWHM_OC=1.0, Y=0.0)]
    )
    ds = build_dataset(one, dT_target=1e-5)
    p = KernelParams(**VALUES)
    direct = float(
        ionization_probability_batch(
            ds.fields, ds.grid, p, return_electron_density=True
        )[0]
    )
    assert curves[1, 1] == pytest.approx(direct, rel=1e-3)
    assert np.all(curves[1] > curves[0])  # stronger field, more n_e


def test_points_plot_writes_a_file(tmp_path):
    pytest.importorskip("matplotlib")
    pts = pd.DataFrame(dict(wavel=[600, 800, 1000], E0=[0.7, 0.7, 1.0], Y=[1e-4] * 3))
    curves = dict(
        fields_VA=[0.7, 1.0],
        wavelengths_nm=[600, 800, 1000],
        Y=np.array([[1e-4, 2e-4, 0.0], [3e-4, 4e-4, 5e-4]]),  # a 0 must not break it
    )
    cell = Cell.cubic(10.26, 8)
    out = tmp_path / "points.png"
    generate_points_plot(
        pts,
        out,
        held_out=pts.iloc[:1],
        excluded=pts.iloc[1:2],
        curves=curves,
        cell=cell,
        title="test",
    )
    assert out.stat().st_size > 0
    bare = tmp_path / "bare.png"
    generate_points_plot(pts, bare)  # fit points only, Y per atom
    assert bare.stat().st_size > 0


# --- MCMC walker batches (retrieval._walker_chunk) ---------------------------


def _gpu(budget_bytes):
    from gasfir_jax.resources import SystemProfile

    return SystemProfile("gpu", 1, 1, 18, int(budget_bytes), "test")


def test_walker_batch_fits_the_budget_on_an_accelerator():
    from gasfir_jax.resources import get_bytes_per_element
    from gasfir_jax.retrieval import RetrievalConfig, _walker_chunk

    per_walker = 26_900_000  # Si's largest bucket: pulses x n_T x n_t
    budget = 3.5 * per_walker * get_bytes_per_element()
    cfg = RetrievalConfig(max_batch_elements=per_walker)
    assert _walker_chunk(cfg, 32, profile=_gpu(budget)) == 3


def test_walker_batch_never_exceeds_the_walker_count():
    from gasfir_jax.retrieval import RetrievalConfig, _walker_chunk

    cfg = RetrievalConfig(max_batch_elements=10)
    assert _walker_chunk(cfg, 32, profile=_gpu(1e12)) == 32


def test_walkers_go_one_at_a_time_without_a_size():
    """The old behaviour planned a walker as costing nothing and batched all
    32 -- 32 x the residual's working set, out of device memory."""
    from gasfir_jax.retrieval import RetrievalConfig, _walker_chunk

    assert _walker_chunk(RetrievalConfig(), 32, profile=_gpu(1e12)) == 1


def test_walkers_go_one_at_a_time_on_a_cpu():
    from gasfir_jax.resources import SystemProfile
    from gasfir_jax.retrieval import RetrievalConfig, _walker_chunk

    cpu = SystemProfile("cpu", 1, 1, 12, int(1e12), "test")
    cfg = RetrievalConfig(max_batch_elements=10)
    assert _walker_chunk(cfg, 32, profile=cpu) == 1
