"""Tests for pulse classes, diagnostics, and PumpProbe / TIPTOE / NPS."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gasfir.grids import Grid
from gasfir.observables import prepare, prepare_batch, probability_from_pulse
from gasfir.parameter_sets import get_parameters
from gasfir.pulses import (
    NPS,
    TIPTOE,
    DataPulse,
    FlatFrequencyPulse,
    FlatTopPulse,
    PolarizedPulse,
    PumpProbe,
    SincPulse,
    SumOfPulses,
    create_flattop_pulse,
    create_pulse,
    flatTopPulse,
)


def test_cosn_pulse_diagnostics_and_keldysh():
    pulse = create_pulse(800.0, 1e14, 0.0, 4.0)
    assert pulse.central_wavelength_nm() == pytest.approx(800.0, rel=1e-6)
    assert pulse.peak_intensity_Wcm2() == pytest.approx(1e14, rel=1e-2)
    gamma_num = pulse.keldysh_parameter(0.5)
    gamma_str = pulse.keldysh_parameter("H_TDSE_diabatic")
    assert gamma_num == pytest.approx(gamma_str, rel=1e-12)
    assert 1.0 < gamma_num < 1.15
    p1 = float(probability_from_pulse(pulse, "H_diabatic"))
    p2 = float(probability_from_pulse(pulse, get_parameters("H_diabatic")))
    p3 = float(pulse.ionization_probability("H_diabatic"))
    assert p1 == pytest.approx(p2, rel=1e-12)
    assert p1 == pytest.approx(p3, rel=1e-12)
    assert 0.0 < p1 < 1.0
    t_arr, r_arr = pulse.ionization_rate("H_diabatic", return_time=True)
    assert t_arr.shape == r_arr.shape
    assert float(jnp.max(r_arr)) > 0.0


def test_flattop_pulse_and_alias():
    assert flatTopPulse is FlatTopPulse
    p1 = create_flattop_pulse(800.0, 1e14, 0.0, rise_fall_cycles=1.0, flat_cycles=3.0)
    p2 = FlatTopPulse(
        central_wavelength=800.0,
        peak_intensity=1e14,
        cep=0.0,
        rise_fall_time=float(p1.rise_fall_time),
        flat_time=float(p1.flat_time),
    )
    t = jnp.linspace(p1.time_interval()[0], p1.time_interval()[1], 201)
    np.testing.assert_allclose(
        p1.get_vector_potential(t), p2.get_vector_potential(t), rtol=1e-12, atol=1e-12
    )
    # E(t) = -dA/dt must be finite everywhere, including t = 0
    e_field = p1.get_electric_field(t)
    assert np.all(np.isfinite(np.asarray(e_field)))
    # Outside the support window A(t) is identically zero
    lo, hi = p1.time_interval()
    assert float(p1.vector_potential(jnp.asarray(lo - 10.0))[0]) == 0.0
    assert float(p1.vector_potential(jnp.asarray(hi + 10.0))[0]) == 0.0


def test_flat_frequency_pulse_and_sinc_alias():
    assert SincPulse is FlatFrequencyPulse
    p = SincPulse(
        peak_intensity=1e13,
        bandwidth_au=0.1,
        time_window_au=200.0,
        taper_fraction=0.2,
        cep=0.25,
    )
    lo, hi = p.time_interval()
    assert (lo, hi) == (-100.0, 100.0)
    t = jnp.linspace(lo, hi, 201)
    a_vals = p.get_vector_potential(t)
    e_vals = p.get_electric_field(t)
    assert np.all(np.isfinite(np.asarray(a_vals)))
    assert np.all(np.isfinite(np.asarray(e_vals)))
    # Vanishes at both endpoints (no net momentum kick)
    assert abs(float(a_vals[0])) < 1e-10
    assert abs(float(a_vals[-1])) < 1e-6


def test_sum_of_pulses_validation():
    with pytest.raises(ValueError, match="at least one pulse"):
        SumOfPulses([])

    # Combining two 1D linear pulses along orthogonal axes [1, 0, 0] and [0, 1, 0]
    # automatically promotes to n_pol=2 in the xy plane
    p1 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 0, 0])
    p2 = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[0, 1, 0])
    assert p1.n_pol == 1
    assert p2.n_pol == 1
    summed = SumOfPulses([p1, p2])
    assert summed.n_pol == 2
    v = np.asarray(summed.vector_potential(jnp.asarray(5.0)))
    assert v.shape == (2,)
    assert v[0] == pytest.approx(
        float(p1.vector_potential(jnp.asarray(5.0))[0]), rel=1e-12
    )
    assert v[1] == pytest.approx(
        float(p2.vector_potential(jnp.asarray(5.0))[0]), rel=1e-12
    )


def test_data_pulse_warns_on_nonzero_boundary():
    t = np.linspace(-50.0, 50.0, 101)
    # Non-zero at boundaries -> should warn
    a_bad = np.ones_like(t)
    with pytest.warns(UserWarning, match="vanish at window boundaries"):
        DataPulse(t, A=a_bad)

    # Zero at boundaries -> no warning
    a_good = np.sin(np.pi * t / 50.0) ** 2 * np.sin(0.1 * t)
    dp = DataPulse(t, A=a_good)
    assert dp.n_pol == 1


def test_polarized_pulse_embeds_1d_into_2d():
    p1 = create_pulse(800.0, 1e14, 0.0, 2.0, n_pol=1)
    px = PolarizedPulse(p1, [1.0, 0.0])
    py = PolarizedPulse(p1, [0.0, 1.0])
    assert px.n_pol == 2 and py.n_pol == 2
    v_x = np.asarray(px.vector_potential(jnp.asarray(5.0)))
    v_y = np.asarray(py.vector_potential(jnp.asarray(5.0)))
    assert v_x[1] == 0.0 and v_y[0] == 0.0
    assert v_x[0] == pytest.approx(v_y[1], rel=1e-12)


def test_pump_probe_delay_array_uses_max_of_pump_probe_and_eg():
    pump = create_pulse(1000.0, 1e13, 0.0, 1.0)
    probe = create_pulse(2000.0, 1e10, 0.0, 1.0)
    pp = PumpProbe(pump, probe)

    # Without E_g: step set by pump (1000 nm -> w = 0.04556 a.u.)
    d_no_eg = pp.return_delay_array(delay_min=-100.0, delay_max=100.0, oversample=4)
    # With E_g = 0.5 a.u. (Hydrogen, > w_pump): step must be finer!
    d_with_eg = pp.return_delay_array(
        delay_min=-100.0, delay_max=100.0, oversample=4, E_g=0.5
    )
    assert len(d_with_eg) > len(d_no_eg)
    expected_dt = (2.0 * np.pi / 0.5) / 4.0
    actual_dt = d_with_eg[1] - d_with_eg[0]
    assert actual_dt == pytest.approx(expected_dt, rel=5e-2)


def test_pump_probe_window_follows_the_pulse_durations():
    from gasfir.pulses import PUMP_PROBE_MARGIN_AU

    # An off-centre pump: a window scaled about t = 0 would land in the wrong
    # place, one built from the durations follows the pump.
    pump = create_pulse(800.0, 1e14, 0.0, 2.0, t0=300.0)
    probe = create_pulse(700.0, 1e10, 0.0, 2.0)
    p_lo, p_hi = pump.time_interval()
    r_lo, r_hi = probe.time_interval()
    delays = np.array([-900.0, 0.0, 1200.0])

    weak = TIPTOE(pump, probe)
    assert weak.time_window(delays) == pytest.approx(
        (p_lo - PUMP_PROBE_MARGIN_AU, p_hi + PUMP_PROBE_MARGIN_AU)
    )
    # A strong probe ionizes by itself: the window follows it to both ends
    # of the scan, as the SumOfPulses interval at those delays does.
    lo, hi = weak.time_window(delays, fast=False)
    assert (lo, hi) == pytest.approx((-900.0 + r_lo, 1200.0 + r_hi))
    assert lo == pytest.approx(weak.at_delay(-900.0).time_interval()[0])
    assert hi == pytest.approx(weak.at_delay(1200.0).time_interval()[1])

    batch = weak.precompute(delays[1:2], chunk_size=1)
    g = batch.grid
    assert g.t_grid[0] >= p_lo - PUMP_PROBE_MARGIN_AU - g.dt
    assert g.t_grid[-1] <= p_hi + PUMP_PROBE_MARGIN_AU


def test_fast_delay_array_is_set_by_the_probe_alone():
    pump = create_pulse(800.0, 1e14, 0.0, 2.0)
    probe = create_pulse(700.0, 1e10, 0.0, 2.0)
    window = dict(delay_min=-200.0, delay_max=200.0, oversample=4)
    w_probe = float(probe.get_w0())

    for scanner in (TIPTOE(pump, probe), NPS(pump, probe)):
        assert scanner.fast
        fast = scanner.return_delay_array(**window, E_g=0.5)
        assert fast[1] - fast[0] == pytest.approx(2 * np.pi / w_probe / 4, rel=5e-2)
        # fast=False brings back the band-gap-limited step, several times denser.
        full = scanner.return_delay_array(**window, E_g=0.5, fast=False)
        assert full[1] - full[0] == pytest.approx(2 * np.pi / 0.5 / 4, rel=5e-2)
        assert len(full) > 5 * len(fast)
        # Left to default, the fast step is six samples per probe period.
        auto = scanner.return_delay_array(delay_min=-200.0, delay_max=200.0)
        assert auto[1] - auto[0] == pytest.approx(2 * np.pi / w_probe / 6, rel=5e-2)

    assert not PumpProbe(pump, probe).fast
    assert not TIPTOE(pump, probe, fast=False).fast


def test_fast_delay_samples_determine_the_weak_probe_tiptoe_signal():
    """A weak-probe TIPTOE signal holds the probe's frequencies and a weak
    second harmonic, so samples at the default fast step (6 per probe period)
    rebuild the densely sampled signal by band-limited (sinc) interpolation.

    At 4 per period the second harmonic sits on the Nyquist frequency and the
    error here is ~1.5e-2; at 6 it is ~1e-4.
    """
    params = get_parameters("H_diabatic").to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 1.0)
    probe = create_pulse(700.0, 1e10, 0.0, 1.0)
    scanner = TIPTOE(pump, probe)

    h = 2 * np.pi / float(probe.get_w0()) / 6  # the default fast step
    k = 4  # dense samples per fast sample
    # +/-45 fast steps (~720 a.u.) covers the whole overlap, so the signal has
    # died away at both ends and the finite sinc sum is not truncated there.
    dense = np.arange(-45 * k, 45 * k + 1) * (h / k)
    fast = dense[::k]
    grid = Grid(t_min=-500.0, t_max=500.0, dt=4.0, dT=0.5, exact_window=True)
    batch = scanner.precompute(dense, grid=grid, refine=1)
    sig = np.asarray(scanner.signal(params, batch=batch))

    rebuilt = np.sinc((dense[:, None] - fast[None, :]) / h) @ sig[::k]
    centre = np.abs(dense) <= 0.5 * dense.max()
    err = np.abs(rebuilt - sig)[centre].max() / np.abs(sig).max()
    assert err < 1e-3, err


def test_tiptoe_signal_tracks_weak_probe_and_vanishes_for_zero_probe():
    params = get_parameters("H_TDSE_diabatic").to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 1.0)
    zero_probe = create_pulse(800.0, 0.0, 0.0, 1.0)

    scanner = TIPTOE(pump, zero_probe)
    assert scanner.mode == "tiptoe"
    assert scanner.direction == "collinear"
    delays = np.array([-20.0, 0.0, 20.0])
    grid = Grid(t_min=-120.0, t_max=120.0, dt=4.0, dT=0.5, exact_window=True)
    batch = scanner.precompute(delays, grid=grid, refine=1)
    sig = np.asarray(scanner.signal(params, batch=batch))
    np.testing.assert_allclose(sig, 0.0, atol=1e-14)


def test_pump_probe_precompute_chunking_matches_single_vmap():
    """Chunked delay precompute must be bit-compatible with the one-shot vmap.

    The delay axis of ``PumpProbe.precompute`` is chunked against the memory
    budget by default (an unchunked multi-thousand-delay scan was observed to
    OOM-kill the whole machine); the chunking must not change the numbers.
    """
    params = get_parameters("H_TDSE_diabatic").to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 1.0)
    probe = create_pulse(800.0, 1e10, 0.0, 1.0)
    scanner = TIPTOE(pump, probe)

    delays = np.linspace(-40.0, 40.0, 7)
    grid = Grid(t_min=-120.0, t_max=120.0, dt=4.0, dT=0.5, exact_window=True)

    one_shot = scanner.precompute(delays, grid=grid, refine=1, chunk_size=None)
    chunked = scanner.precompute(delays, grid=grid, refine=1, chunk_size=3)
    # jit(vmap) and lax.map fuse differently, so the last bit may move;
    # anything beyond that is a real chunking error.
    for a, b in zip(
        jax.tree_util.tree_leaves(one_shot.fields_batch),
        jax.tree_util.tree_leaves(chunked.fields_batch),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-9, atol=1e-15)

    sig_one = np.asarray(scanner.signal(params, batch=one_shot))
    sig_chunk = np.asarray(scanner.signal(params, batch=chunked))
    np.testing.assert_allclose(sig_chunk, sig_one, rtol=1e-9, atol=1e-15)


def test_plan_delay_chunk_respects_budget_and_bounds():
    from gasfir.resources import SystemProfile, plan_delay_chunk

    profile = SystemProfile(
        platform="cpu",
        n_devices=1,
        n_processes=1,
        cores=8,
        memory_bytes=2_000_000_000,
        source="test",
    )
    chunk = plan_delay_chunk(37953, 4, 1, 3399, profile=profile)
    assert 1 <= chunk <= 3399
    # 2 GB over ~44 MB per delay: must chunk far below the full scan.
    assert chunk < 100
    # A tiny scan is never split below its own length's needs.
    assert plan_delay_chunk(100, 1, 1, 5, profile=profile) == 5


def test_nps_orthogonal_drift_current_and_custom_inverse_mass():
    params = get_parameters("SiO2_Ulmic").to_kernel_params()
    pump = create_pulse(800.0, 1e14, 0.0, 1.0)
    probe = create_pulse(1600.0, 1e11, 0.0, 1.0)

    nps = NPS(pump, probe)
    assert nps.mode == "nps"
    assert nps.direction == "orthogonal"
    assert nps.n_pol == 2

    delays = np.array([-30.0, 0.0, 30.0])
    grid = Grid(t_min=-120.0, t_max=120.0, dt=4.0, dT=0.5, n_pol=2, exact_window=True)
    batch = nps.precompute(delays, grid=grid, refine=1)

    # Isotropic default M^-1 = I / m_eff
    j_iso = np.asarray(nps.drift_current(params, batch=batch, gate_only=True))
    assert j_iso.shape == (3, 2)
    assert np.all(np.isfinite(j_iso))

    # Custom anisotropic inverse mass tensor M^-1: scaling row 1 by 2x scales J_1 by 2x
    m_inv_aniso = np.diag([1.0 / params.m_eff, 2.0 / params.m_eff])
    j_aniso = np.asarray(
        nps.drift_current(params, batch=batch, inv_mass=m_inv_aniso, gate_only=True)
    )
    np.testing.assert_allclose(j_aniso[:, 1], 2.0 * j_iso[:, 1], rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(nps.signal(params, batch=batch, gate_only=True)),
        j_iso[:, 1],
        rtol=1e-12,
    )


def test_sum_of_pulses_delays_and_cep_shifts():
    from gasfir import SumOfPulses

    p1 = create_pulse(800.0, 1e14, 0.1, 2.0)
    p2 = create_pulse(400.0, 2e13, 0.3, 2.0)
    delay2 = 15.0
    dcep2 = 0.7

    summed = SumOfPulses([p1, p2], delays=[0.0, delay2], cep_shifts=[0.0, dcep2])
    p2_explicit = create_pulse(400.0, 2e13, 0.3 + dcep2, 2.0, t0=delay2)
    summed_explicit = SumOfPulses([p1, p2_explicit])

    t = jnp.linspace(-200.0, 200.0, 201)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(summed.vector_potential)(t)),
        np.asarray(jax.vmap(summed_explicit.vector_potential)(t)),
        atol=1e-13,
    )
    assert summed.time_interval() == pytest.approx(summed_explicit.time_interval())

    # Differentiable w.r.t. both delays and cep_shifts
    grad_delay = jax.grad(
        lambda tau: SumOfPulses(
            [p1, p2], delays=jnp.stack([0.0, tau])
        ).vector_potential(5.0)[0]
    )(jnp.asarray(delay2))
    grad_cep = jax.grad(
        lambda dphi: SumOfPulses(
            [p1, p2], cep_shifts=jnp.stack([0.0, dphi])
        ).vector_potential(5.0)[0]
    )(jnp.asarray(dcep2))
    assert np.isfinite(float(grad_delay)) and abs(float(grad_delay)) > 0.0
    assert np.isfinite(float(grad_cep)) and abs(float(grad_cep)) > 0.0


def test_arbitrary_pulse_batch_rates_and_probabilities():
    from gasfir import (
        SincPulse,
        create_flattop_pulse,
        ionization_probability,
        ionization_probability_batch,
        ionization_rate,
        ionization_rate_batch,
        prepare,
        prepare_batch,
    )
    from gasfir.datasets import build_dataset

    pulses = [
        create_pulse(800.0, 1e14, 0.0, 1.5),
        create_flattop_pulse(800.0, 5e13, 0.2, 1.0, 1.5),
        SincPulse(8e13, bandwidth_au=0.06, time_window_au=240.0),
    ]
    grid = Grid(t_min=-180.0, t_max=180.0, dt=4.0, dT=0.5, exact_window=True)

    # Direct batch call with explicit grid
    t_b, rates_b = ionization_rate_batch(
        pulses, grid, "H_diabatic", refine=1, return_time=True
    )
    probs_b = ionization_probability_batch(pulses, grid, "H_diabatic", refine=1)
    assert rates_b.shape == (len(pulses), grid.n_t)
    assert t_b.shape == (grid.n_t,)
    assert probs_b.shape == (len(pulses),)

    # Must match individual prepare + ionization_rate / ionization_probability on the same grid
    for idx, p in enumerate(pulses):
        f_i = prepare(p, grid, refine=1)
        r_i = ionization_rate(f_i, grid, "H_diabatic")
        p_i = ionization_probability(f_i, grid, "H_diabatic")
        np.testing.assert_allclose(
            np.asarray(rates_b[idx]), np.asarray(r_i), rtol=1e-12, atol=1e-15
        )
        np.testing.assert_allclose(
            float(probs_b[idx]), float(p_i), rtol=1e-12, atol=1e-15
        )

    # Precomputed prepare_batch with automatic grid and mixed n_pol (1-D + 2-D)
    mixed_pulses = [
        create_pulse(800.0, 1e14, 0.0, 1.0, n_pol=1),
        create_pulse(800.0, 1e14, 0.0, 1.0, n_pol=2, ellipticity=0.5),
    ]
    fields_batch, auto_grid = prepare_batch(mixed_pulses, dt=4.0, dT=0.5, refine=1)
    assert auto_grid.n_pol == 2
    probs_mixed = ionization_probability_batch(fields_batch, auto_grid, "H_diabatic")
    assert probs_mixed.shape == (2,)
    assert np.all(np.isfinite(np.asarray(probs_mixed)))

    # build_dataset from arbitrary pulse list
    ds = build_dataset(pulses, target=[0.01, 0.005, 0.008], grid=grid, refine=1)
    assert len(ds) == 3
    np.testing.assert_allclose(
        np.asarray(ionization_probability_batch(ds.fields, ds.grid, "H_diabatic")),
        np.asarray(probs_b),
        rtol=1e-12,
    )


def test_crystallographic_polarization_and_minimal_n_pol():
    from gasfir import Cell, ionization_probability, prepare

    # 1. Minimal dimension rules: linear along any direction is 1D (scalar kernel),
    # elliptical/circular is 2D.
    p_100 = create_pulse(800.0, 1e14, 0.0, 1.5, polarization=[1, 0, 0])
    p_110 = create_pulse(800.0, 1e14, 0.0, 1.5, polarization=[1, 1, 0])
    p_111 = create_pulse(800.0, 1e14, 0.0, 1.5, polarization=[1, 1, 1])
    p_circ = create_pulse(
        800.0, 1e14, 0.0, 1.5, polarization=[1, 0, 0], ellipticity=1.0
    )

    assert p_100.n_pol == 1
    assert p_110.n_pol == 1
    assert p_111.n_pol == 1
    assert p_circ.n_pol == 2

    # In an isotropic medium, linear polarization along [1, 0, 0], [1, 1, 0], and [1, 1, 1]
    # all run as 1D scalar kernel and give the exact same ionization probability
    lo, hi = p_100.time_interval()
    g1 = Grid(t_min=lo, t_max=hi, dt=4.0, dT=0.5, n_pol=1, exact_window=True)

    prob_100 = float(
        ionization_probability(prepare(p_100, g1, refine=1), g1, "H_diabatic")
    )
    prob_110 = float(
        ionization_probability(prepare(p_110, g1, refine=1), g1, "H_diabatic")
    )
    prob_111 = float(
        ionization_probability(prepare(p_111, g1, refine=1), g1, "H_diabatic")
    )
    assert prob_110 == pytest.approx(prob_100, rel=1e-12)
    assert prob_111 == pytest.approx(prob_100, rel=1e-12)

    # 2. Non-cubic crystal cell: orthorhombic SiO2 [1, 1, 0] weights x and y by lattice edges (a, b)
    p_sio2_110 = create_pulse(
        800.0, 1e14, 0.0, 1.5, polarization=[1, 1, 0], cell="SiO2_TBmBJ"
    )
    assert p_sio2_110.n_pol == 1
    sio2_cell = get_parameters("SiO2_TBmBJ").cell
    a, b, _ = sio2_cell.lattice_constants_au
    ratio = float(p_sio2_110.basis[1, 0] / p_sio2_110.basis[0, 0])
    assert ratio == pytest.approx(b / a, rel=1e-12)

    # Hexagonal cell (gamma = 120 deg): [0, 1, 0] is (-1/2, sqrt(3)/2, 0) in crystal Cartesian frame
    hex_cell = Cell((9.0, 9.0, 10.0), n_atoms=9, angles_deg=(90.0, 90.0, 120.0))
    ex, ey, ez = hex_cell.direction_to_cartesian([0, 1, 0])
    assert ex == pytest.approx(-0.5, abs=1e-12)
    assert ey == pytest.approx(np.sqrt(3.0) / 2.0, abs=1e-12)
    assert ez == pytest.approx(0.0, abs=1e-12)

    # 3. 3x3 anisotropic inverse-mass tensor projects into 1D scalar for linear pulses
    inv_mass_3x3 = np.diag([1.0 / 0.25, 1.0 / 0.50, 1.0 / 0.80])
    f_100_aniso = prepare(p_100, g1, inv_mass=inv_mass_3x3, refine=1)
    assert f_100_aniso.inv_mass.shape == (1, 1)
    assert float(f_100_aniso.inv_mass[0, 0]) == pytest.approx(4.0, rel=1e-12)

    f_111_aniso = prepare(p_111, g1, inv_mass=inv_mass_3x3, refine=1)
    assert f_111_aniso.inv_mass.shape == (1, 1)
    expected_111_mass = (1.0 / 0.25 + 1.0 / 0.50 + 1.0 / 0.80) / 3.0
    assert float(f_111_aniso.inv_mass[0, 0]) == pytest.approx(
        expected_111_mass, rel=1e-12
    )


def test_create_elliptical_and_circular_pulse_helpers():
    from gasfir import create_circular_pulse, create_elliptical_pulse

    # Elliptical pulse
    p_ellip = create_elliptical_pulse(
        800.0, 1e14, 0.0, 2.0, ellipticity=0.3, angle_deg=30.0
    )
    assert p_ellip.n_pol == 2
    assert p_ellip.basis.shape == (3, 2)
    # Check that major axis is rotated by 30 deg
    th = np.deg2rad(30.0)
    assert p_ellip.basis[0, 0] == pytest.approx(np.cos(th), rel=1e-6)
    assert p_ellip.basis[1, 0] == pytest.approx(np.sin(th), rel=1e-6)

    # Circular pulse: right-handed (ellipticity = +1)
    p_circ_r = create_circular_pulse(800.0, 1e14, 0.0, 2.0, handedness="right")
    assert p_circ_r.n_pol == 2
    # B0 amplitude should match A0 amplitude
    assert float(p_circ_r.B0[1]) == pytest.approx(float(p_circ_r.A0[0]), rel=1e-12)

    # Circular pulse: left-handed (ellipticity = -1)
    p_circ_l = create_circular_pulse(800.0, 1e14, 0.0, 2.0, handedness="left")
    assert p_circ_l.n_pol == 2
    assert float(p_circ_l.B0[1]) == pytest.approx(-float(p_circ_l.A0[0]), rel=1e-12)


def test_automatic_grid_and_prepare_without_n_pol():
    from gasfir import Grid, create_circular_pulse, create_pulse, prepare

    p_lin = create_pulse(800.0, 1.2e14, 0.0, 1.5, polarization=[1, 1, 1])
    p_circ = create_circular_pulse(800.0, 1.2e14, 0.0, 1.5)

    # Grid.from_pulse
    g_lin = Grid.from_pulse(p_lin, dt=2.0, dT=0.25)
    assert g_lin.n_pol == 1
    g_circ = Grid.from_pulse(p_circ, dt=2.0, dT=0.25)
    assert g_circ.n_pol == 2

    # prepare() without grid argument
    f_lin = prepare(p_lin, dt=2.0, dT=0.25, refine=1)
    assert f_lin.A.shape[-1] == 1

    f_circ = prepare(p_circ, dt=2.0, dT=0.25, refine=1)
    assert f_circ.A.shape[-1] == 2

    # pulse.prepare() convenience method
    f_lin_method = p_lin.prepare(dt=2.0, dT=0.25, refine=1)
    assert f_lin_method.A.shape[-1] == 1

    # End-to-end probability and rate without manual grid or n_pol configuration
    prob_lin = float(p_lin.ionization_probability("H_diabatic", dt=4.0, dT=0.5))
    prob_circ = float(p_circ.ionization_probability("H_diabatic", dt=4.0, dT=0.5))
    assert prob_lin > 0.0
    assert prob_circ > 0.0
    assert prob_lin != prob_circ

    t, rate = p_lin.ionization_rate("H_diabatic", dt=4.0, dT=0.5, return_time=True)
    assert len(t) == len(rate)
    assert np.max(rate) > 1e-4


def test_orthogonal_pulses_crystal_anisotropy_off_diagonal():
    """Two orthogonal pulses tilted relative to an anisotropic crystal automatically project to an off-diagonal effective mass tensor."""
    theta = np.deg2rad(30.0)
    e1 = [np.cos(theta), np.sin(theta), 0.0]
    e2 = [-np.sin(theta), np.cos(theta), 0.0]
    pump = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=e1)
    probe = create_pulse(800.0, 1e12, 0.0, 2.0, polarization=e2)
    sop = SumOfPulses([pump, probe])

    # Purely diagonal in crystal Cartesian coordinates
    m_crystal_inv = np.diag([2.0, 0.67, 1.0])

    # 1. Single SumOfPulses projection
    f_sop = prepare(sop, inv_mass=m_crystal_inv, dt=2.0, dT=0.25, refine=1)
    assert f_sop.inv_mass.shape == (2, 2)
    # Expected analytical projection:
    # m_11 = 2.0*cos^2(30) + 0.67*sin^2(30) = 1.6675
    # m_22 = 2.0*sin^2(30) + 0.67*cos^2(30) = 1.0025
    # |m_12| = 0.5 * (2.0 - 0.67) * sin(60) = 0.57590689
    assert np.isclose(f_sop.inv_mass[0, 0], 1.6675, atol=1e-4)
    assert np.isclose(f_sop.inv_mass[1, 1], 1.0025, atol=1e-4)
    assert np.isclose(abs(f_sop.inv_mass[0, 1]), 0.5759, atol=1e-3)
    assert np.isclose(f_sop.inv_mass[0, 1], f_sop.inv_mass[1, 0])

    # 2. Batch projection via prepare_batch
    pulses = [pump, probe, sop]
    f_batch, grid = prepare_batch(
        pulses, inv_mass=m_crystal_inv, dt=2.0, dT=0.25, refine=1
    )
    assert f_batch.inv_mass.shape == (3, 2, 2)
    # pump projection
    assert np.isclose(f_batch.inv_mass[0, 0, 0], 1.6675, atol=1e-4)
    # probe projection
    assert np.isclose(f_batch.inv_mass[1, 0, 0], 1.0025, atol=1e-4)
    # sop projection
    assert np.allclose(f_batch.inv_mass[2], f_sop.inv_mass)


def test_matrix_m_eff_and_alpha_in_kernel_params_and_parameter_set():
    """ParameterSet / KernelParams matrix m_eff and alpha_pol automatically project into pulse frames."""
    from gasfir import (
        KernelParams,
        create_pulse,
        ionization_probability,
        ionization_probability_batch,
    )
    from gasfir.parameter_sets import ParameterSet
    from gasfir.pulses import project_tensor, pulse_basis

    m_eff_3x3 = np.diag([0.25, 0.50, 0.80])
    inv_mass_3x3 = np.linalg.inv(m_eff_3x3)
    alpha_3x3 = np.diag([0.4, 0.2, 0.1])

    base = dict(a0=6.5, a1=3.5, a2=3.4, E_g=0.5, a3=3.2, a4=-0.5)
    pset = ParameterSet(values={**base, "m_eff": m_eff_3x3, "alpha_pol": alpha_3x3})
    kp_matrix = pset.to_kernel_params()
    kp_scalar_unit = KernelParams(**base)

    # 1. Single tilted 1-D pulse along [1, 1, 1]
    p_111 = create_pulse(800.0, 1.2e14, 0.0, 2.0, polarization=[1, 1, 1])
    b_111 = pulse_basis(p_111)
    inv_m_111 = project_tensor(inv_mass_3x3, b_111)
    a_111 = project_tensor(alpha_3x3, b_111)
    f_explicit = prepare(
        p_111, inv_mass=inv_m_111, alpha=inv_m_111 @ a_111, dt=4.0, dT=0.5
    )
    f_auto = prepare(p_111, dt=4.0, dT=0.5)
    g_lin = Grid.from_pulse(p_111, dt=4.0, dT=0.5)

    p_ref = float(ionization_probability(f_explicit, g_lin, kp_scalar_unit))
    p_from_kp = float(ionization_probability(f_auto, g_lin, kp_matrix))
    p_from_pulse = float(p_111.ionization_probability(pset, dt=4.0, dT=0.5))
    assert p_from_kp == pytest.approx(p_ref, rel=1e-12)
    assert p_from_pulse == pytest.approx(p_ref, rel=1e-12)

    # 2. Tilted orthogonal SumOfPulses & prepare_batch
    theta = np.deg2rad(30.0)
    e1 = [np.cos(theta), np.sin(theta), 0.0]
    e2 = [-np.sin(theta), np.cos(theta), 0.0]
    pump = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=e1)
    probe = create_pulse(800.0, 1e12, 0.0, 2.0, polarization=e2)
    sop = SumOfPulses([pump, probe])

    pulses = [pump, sop]
    # Note: both pump and sop lie in the xy-plane (invariant subspace of diagonal tensors)
    alpha_contracted_3x3 = 0.5 * (inv_mass_3x3 @ alpha_3x3 + alpha_3x3 @ inv_mass_3x3)
    fb_explicit, gb = prepare_batch(
        pulses,
        inv_mass=inv_mass_3x3,
        alpha=alpha_contracted_3x3,
        dt=4.0,
        dT=0.5,
        refine=1,
    )
    fb_auto, _ = prepare_batch(pulses, dt=4.0, dT=0.5, refine=1)

    probs_ref = np.asarray(
        ionization_probability_batch(fb_explicit, gb, kp_scalar_unit)
    )
    probs_kp = np.asarray(ionization_probability_batch(fb_auto, gb, kp_matrix))
    assert np.allclose(probs_kp, probs_ref, rtol=1e-12, atol=0.0)

    # 3. Override with inv_mass= in ParameterSet.to_kernel_params
    kp_from_inv = ParameterSet(values=base).to_kernel_params(
        inv_mass=inv_mass_3x3, alpha_pol=alpha_3x3
    )
    probs_inv = np.asarray(ionization_probability_batch(fb_auto, gb, kp_from_inv))
    assert np.allclose(probs_inv, probs_ref, rtol=1e-12, atol=0.0)


def test_contract_medium_projects_crystal_tensor_into_tilted_frame():
    """A (3, 3) tensor handed to contract_medium is projected, not sliced."""
    from gasfir.pulses import contract_medium, project_tensor

    pulse = create_pulse(800.0, 1e14, 0.0, 2.0, polarization=[1, 1, 1])
    grid = Grid.from_pulse(pulse, dt=2.0, dT=0.5)
    fields = prepare(pulse, grid)
    assert fields.n_pol == 1
    inv_mass = jnp.diag(jnp.array([1.0, 2.0, 4.0]))
    alpha = jnp.diag(jnp.array([0.5, 0.0, 3.0]))
    got = contract_medium(fields, inv_mass, alpha)
    ref = contract_medium(
        fields,
        project_tensor(inv_mass, fields.basis),
        project_tensor(alpha, fields.basis),
    )
    # e^T M^-1 e for e = [1, 1, 1]/sqrt(3) is the mean of the diagonal.
    np.testing.assert_allclose(got.inv_mass, [[7.0 / 3.0]], rtol=1e-12)
    np.testing.assert_allclose(got.intA2_eff, ref.intA2_eff, rtol=1e-12)
    np.testing.assert_allclose(got.intE2_eff, ref.intE2_eff, rtol=1e-12)


def test_ponderomotive_energy_is_the_cycle_average_for_any_ellipticity():
    """Up = <|A|^2>/2: max|A|^2/4 for linear, max|A|^2/2 for circular."""
    from gasfir.pulses import create_circular_pulse, create_elliptical_pulse

    def max_a2(p):
        t = jnp.linspace(*p.time_interval(), 4001)
        A = jax.vmap(p.vector_potential)(t)
        return float(jnp.max(jnp.sum(A * A, axis=-1)))

    lin = create_pulse(800.0, 1e14, 0.0, 8.0)
    circ = create_circular_pulse(800.0, 1e14, 0.0, 8.0)
    assert lin.ponderomotive_energy() == pytest.approx(max_a2(lin) / 4, rel=1e-4)
    assert circ.ponderomotive_energy() == pytest.approx(max_a2(circ) / 2, rel=2e-3)
    # rotating the ellipse inside its plane does not change Up
    e0 = create_elliptical_pulse(800.0, 1e14, 0.0, 8.0, ellipticity=0.5)
    e30 = create_elliptical_pulse(
        800.0, 1e14, 0.0, 8.0, ellipticity=0.5, angle_deg=30.0
    )
    assert e30.ponderomotive_energy() == pytest.approx(
        e0.ponderomotive_energy(), rel=2e-3
    )


def test_pump_probe_signals_accept_a_medium_name():
    """``tiptoe.signal("H_diabatic", delays)`` as the README and user guide show.

    The pump--probe methods had their own parameter converter without the
    medium-name branch, so every documented pump--probe example raised
    TypeError.  A name must give the same signal as the parameter set.
    """
    from gasfir import NPS, TIPTOE
    from gasfir.pulses import _ensure_kernel_params

    assert _ensure_kernel_params("H_diabatic") == (
        get_parameters("H_diabatic").to_kernel_params()
    )

    pump = create_pulse(400.0, 1e14, 0.0, 1.0)
    probe = create_pulse(400.0, 1e10, 0.0, 1.0)
    delays = np.array([-20.0, 20.0])
    tiptoe = TIPTOE(pump, probe)
    by_name = tiptoe.signal("H_diabatic", delays)
    by_set = tiptoe.signal(get_parameters("H_diabatic"), delays)
    np.testing.assert_array_equal(np.asarray(by_name), np.asarray(by_set))

    nps = NPS(pump, probe)
    by_name = nps.signal("SiO2_Ulmic", delays, gate_only=True)
    by_set = nps.signal(get_parameters("SiO2_Ulmic"), delays, gate_only=True)
    np.testing.assert_array_equal(np.asarray(by_name), np.asarray(by_set))


@pytest.mark.parametrize("fwhm_cycles", [2.0, 6.0])
def test_data_pulse_cep_shift_matches_closed_form(fwhm_cycles):
    """A CEP shift on sampled data must rotate the carrier, not be dropped."""
    ref = create_pulse(800.0, 1e14, 0.3, fwhm_cycles)
    lo, hi = ref.time_interval()
    t = np.linspace(lo, hi, 4001)
    A = np.asarray(jax.vmap(ref.vector_potential)(jnp.asarray(t)))[:, 0]
    dp = DataPulse(t, A=A)
    tt = jnp.linspace(0.6 * lo, 0.6 * hi, 201)
    for shift in (0.7, np.pi / 2):
        want = jax.vmap(
            create_pulse(800.0, 1e14, 0.3 + shift, fwhm_cycles).vector_potential
        )(tt)
        got = jax.vmap(lambda x: dp.vector_potential(x, cep_shift=shift))(tt)
        assert float(jnp.max(jnp.abs(got - want))) < 1e-6 * float(
            jnp.max(jnp.abs(want))
        )
    summed = SumOfPulses([dp], cep_shifts=[0.7])
    assert jnp.allclose(summed.vector_potential(5.0), dp.vector_potential(5.0, 0.7))
