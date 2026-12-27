"""The (T, t) grid: index arithmetic, lattice exactness, spectral dT.

This is where an off-by-one is invisible and expensive.  The grid gathers field
samples by *integer offset* from the ionization moment, so a floor that rounds
the wrong way shifts every gathered sample one dT away from where ``t_grid``
says it is -- the kernel still runs, the answer is quietly wrong.  That bug was
real (``dT = 1/3`` gave ``nmin = -1021`` instead of ``-1020``, because ``//`` was
applied to a float ratio landing a hair below an integer) and several tests here
exist to keep it fixed.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir.grids import Grid, dT_for_pulses, spectral_wavelength_nm
from gasfir.pulses import create_pulse


def _grid(**kw):
    base = dict(t_min=-100.0, t_max=100.0, dt=2.0, dT=0.25)
    base.update(kw)
    return Grid(**base)


# --- validation ------------------------------------------------------------


def test_dt_must_be_a_multiple_of_dT():
    """The kernel gathers at integer offsets; a non-integer ratio has no
    meaning."""
    with pytest.raises(ValueError, match="integer multiple"):
        _grid(dt=2.0, dT=0.3)


@pytest.mark.parametrize("dT", [0.25, 0.125, 0.5, 1.0, 2.0])
def test_commensurate_ratios_are_accepted(dT):
    assert _grid(dT=dT).n == round(2.0 / dT)


@pytest.mark.parametrize("n_pol", [0, 4, -1])
def test_n_pol_must_be_1_2_or_3(n_pol):
    with pytest.raises(ValueError, match="n_pol"):
        _grid(n_pol=n_pol)


def test_window_must_be_non_empty():
    with pytest.raises(ValueError):
        _grid(t_min=10.0, t_max=10.0)


# --- index arithmetic ------------------------------------------------------


def test_n_is_the_step_ratio():
    """n is how many dT steps separate consecutive ionization moments."""
    assert _grid(dt=2.0, dT=0.25).n == 8
    assert _grid(dt=2.0, dT=0.125).n == 16


def test_t_grid_starts_on_the_lattice():
    g = _grid()
    t = g.t_grid
    assert np.allclose(np.diff(t), g.dt)
    # Every ionization moment must be an exact integer number of dT from origin.
    idx = t / g.dT
    assert np.allclose(idx, np.round(idx), atol=1e-9)


def test_T_grid_starts_at_zero_and_is_uniform():
    g = _grid()
    T = g.T_grid
    assert T[0] == 0.0
    assert np.allclose(np.diff(T), g.dT)
    assert g.n_T == len(T)


def test_nmin_floor_uses_round_not_floor():
    """Regression: dT = 1/3 gives -340/dT = -1020.0000000000001.

    ``int(x // 1)`` on that returns -1021, shifting every gathered field sample
    one dT away from the ionization moment ``t_grid`` reports.  The kernel does
    not fail; it silently evaluates the wrong integrand.
    """
    g = Grid(t_min=-340.0, t_max=340.0, dt=2.0, dT=1.0 / 3.0)
    assert g.nmin == -1020, f"nmin drifted to {g.nmin}"
    # And the first ionization moment must land back on -340.
    assert g.t_grid[0] == pytest.approx(-340.0, abs=1e-9)


def test_indices_are_within_the_field_array():
    """tp/tm index the dense field grid; out of range is a silent wrap."""
    g = _grid()
    tp, tm, valid = g.indices()
    n_dense = len(g.t_dense)
    assert tp.shape == tm.shape == valid.shape == (g.n_T, g.n_t)
    assert tp.min() >= 0 and tp.max() < n_dense
    assert tm.min() >= 0 and tm.max() < n_dense


def test_indices_bracket_the_ionization_moment_where_valid():
    """tp and tm are t +/- T, so their midpoint is the ionization moment.

    Only where ``valid``: out-of-window entries are *clipped* to stay inside the
    field array rather than wrapping, and a clipped pair no longer brackets
    anything.  That is precisely what the mask is for, and a test that ignored it
    would be asserting something the kernel never relies on.
    """
    g = _grid()
    tp, tm, valid = g.indices()
    mid = 0.5 * (g.t_dense[tp] + g.t_dense[tm])
    expected = np.broadcast_to(g.t_grid, mid.shape)
    assert np.allclose(mid[valid], expected[valid], atol=1e-9)
    assert not valid.all(), "expected some clipped entries in this window"


def test_valid_mask_marks_excursions_inside_the_window():
    g = _grid()
    _, _, valid = g.indices()
    # T = 0 is always valid; the largest T is valid only near the middle.
    assert valid[0].all()
    assert valid[-1].sum() < valid[0].sum()


def test_grid_is_hashable_and_usable_as_a_static_argument():
    """It is passed as a jit static arg, so it must hash by value."""
    a, b = _grid(), _grid()
    assert a == b and hash(a) == hash(b)
    assert _grid(dT=0.5) != a


# --- exact window ----------------------------------------------------------


def test_exact_window_allows_off_lattice_dT():
    """Spectral dT need not sit on the integer lattice, which is what
    exact_window exists for."""
    g = Grid(t_min=-100.0, t_max=100.0, dt=2.0, dT=2.0 / 7.0, exact_window=True)
    assert g.n_T > 0
    assert np.isfinite(g.T_grid).all()


def test_exact_window_snaps_to_the_nearest_lattice_point():
    """It rounds rather than expanding, so the window can shrink by up to dT/2.

    ``start = round(t_min / dT)``, which is what makes every ionization moment an
    exact integer multiple of dT -- the property the gather depends on.  The
    price is that the realised window may sit slightly *inside* the requested
    one.  Harmless for a pulse whose field has decayed at the edges, and worth
    knowing before asking for a window that has not.
    """
    g = Grid(t_min=-101.3, t_max=97.7, dt=2.0, dT=0.25, exact_window=True)
    assert abs(g.t_grid[0] - (-101.3)) <= g.dT / 2 + 1e-12
    assert g.t_grid[-1] <= 97.7 + 1e-9
    idx = g.t_grid / g.dT
    assert np.allclose(idx, np.round(idx), atol=1e-9)


# --- covering several pulses ----------------------------------------------


def test_covering_spans_every_interval():
    """One shared grid per bucket, so it must contain every pulse's window."""
    pulses = [create_pulse(wl, 1e14, 0.0, 2.0) for wl in (400.0, 800.0, 1200.0)]
    intervals = [p.time_interval() for p in pulses]
    g = Grid.covering(intervals, dt=2.0, dT=0.25)
    for lo, hi in intervals:
        assert g.t_min <= lo + 1e-9
        assert g.t_max >= hi - 1e-9
    # And it is the *smallest* such window.
    assert g.t_min == pytest.approx(min(a for a, _ in intervals))
    assert g.t_max == pytest.approx(max(b for _, b in intervals))


def test_covering_rejects_an_empty_set():
    with pytest.raises(ValueError, match="at least one"):
        Grid.covering([], dt=2.0, dT=0.25)


# --- spectral dT -----------------------------------------------------------


def test_spectral_wavelength_tracks_the_carrier():
    """For a clean single-colour pulse the p90 spectral wavelength should sit
    near the carrier, not orders away."""
    for wl in (400.0, 800.0):
        p = create_pulse(wl, 1e14, 0.0, 4.0)
        got = float(spectral_wavelength_nm(p))
        assert 0.25 * wl < got < 2.0 * wl, (wl, got)


def test_dT_for_pulses_is_finer_for_shorter_wavelengths():
    """Bluer light oscillates faster, so it needs a finer excursion grid."""
    blue = [create_pulse(200.0, 1e14, 0.0, 2.0)]
    red = [create_pulse(1200.0, 1e14, 0.0, 2.0)]
    # a tight target keeps both below the DT_MAX ceiling, where the law decides
    dT_blue = dT_for_pulses(blue, dt=2.0, target=1e-5)
    dT_red = dT_for_pulses(red, dt=2.0, target=1e-5)
    assert dT_blue < dT_red


def test_dT_for_pulses_never_exceeds_the_ceiling():
    """The law grows with wavelength; the kernel's own requirement (set by a1) does not."""
    from gasfir.grids import DT_MAX

    for wl in (800.0, 1500.0, 3600.0):
        assert (
            dT_for_pulses([create_pulse(wl, 1e13, 0.0, 1.0)], dt=2.0, target=1e-2)
            <= DT_MAX
        )


def test_dT_for_pulses_stays_commensurate_with_dt():
    """Whatever it picks must still divide dt, or Grid rejects it."""
    for wl in (200.0, 500.0, 800.0, 1200.0):
        dT = dT_for_pulses([create_pulse(wl, 1e14, 0.0, 2.0)], dt=2.0)
        ratio = 2.0 / dT
        assert abs(ratio - round(ratio)) < 1e-8, (wl, dT, ratio)
        Grid(t_min=-50.0, t_max=50.0, dt=2.0, dT=dT, exact_window=True)


def test_a_tighter_target_asks_for_a_finer_grid():
    pulses = [create_pulse(800.0, 1e14, 0.0, 2.0)]
    coarse = dT_for_pulses(pulses, dt=2.0, target=1e-2)
    fine = dT_for_pulses(pulses, dt=2.0, target=1e-5)
    assert fine <= coarse


def test_mixed_wavelengths_take_the_shortest():
    """One grid serves the whole bucket, so it must satisfy the bluest pulse."""
    mixed = [create_pulse(200.0, 1e14, 0.0, 2.0), create_pulse(1200.0, 1e14, 0.0, 2.0)]
    only_red = [create_pulse(1200.0, 1e14, 0.0, 2.0)]
    assert dT_for_pulses(mixed, dt=2.0) <= dT_for_pulses(only_red, dt=2.0)


def test_dT_for_pulses_never_coarser_than_target_or_ceiling():
    """Snapping to dt/m rounds dT down, never up past the law or DT_MAX."""
    from gasfir.grids import DT_LAW_A, DT_LAW_B, DT_MAX, DT_SAFETY

    for wl in (300.0, 800.0, 2000.0):
        pulse = create_pulse(wl, 1e14, 0.0, 2.0)
        lam = spectral_wavelength_nm(pulse)
        want = min(DT_SAFETY * DT_LAW_A * lam**DT_LAW_B, DT_MAX)
        for dt in (2.0, 2.1, 1.3):
            dT = dT_for_pulses([pulse], dt=dt)
            assert dT <= want * (1 + 1e-12)
            assert dT <= DT_MAX * (1 + 1e-12)
            assert abs(dt / dT - round(dt / dT)) < 1e-9
            # and it is the coarsest such step
            assert dt / (round(dt / dT) - 1) > want if round(dt / dT) > 1 else True


def test_auto_dT_is_the_same_inside_and_outside_jax_grad():
    """A traced pulse cannot be inspected, so auto dT must fall back to the
    value it gives an optical pulse anyway, keeping probability_from_pulse
    differentiable with its default grid."""
    import jax

    from gasfir.grids import DT_MAX, Grid
    from gasfir.observables import probability_from_pulse
    from gasfir.pulses import create_pulse

    seen = []

    def f(cep):
        pulse = create_pulse(800.0, 1e14, cep, 2.0)
        seen.append(Grid.from_pulse(pulse, dt=2.0, dT="auto").dT)
        return probability_from_pulse(pulse, "H_QS")

    concrete = Grid.from_pulse(
        create_pulse(800.0, 1e14, 0.3, 2.0), dt=2.0, dT="auto"
    ).dT
    g = float(jax.grad(f)(0.3))
    assert seen[0] == concrete == DT_MAX
    h = 1e-4
    fd = (float(f(0.3 + h)) - float(f(0.3 - h))) / (2 * h)
    assert g == pytest.approx(fd, rel=1e-6)
