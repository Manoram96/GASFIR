"""a0 normalization, the E_g window, and the lattice-constant trap.

The invariance test is the one that matters: the whole point of normalizing
per atom is that running the same material in a supercell must not change the
published number.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir.normalization import (
    A0_PER_ATOM_BOUNDS,
    BOHR_PER_ANGSTROM,
    GAP_WINDOW_EV,
    HARTREE_EV,
    Cell,
    convert_units,
    gap_bounds,
)
from gasfir.retrieval import setup_parameters

# The SALMON alpha-quartz cell, from SiO2_TBmBJ/run_retrieval.py.
SIO2 = Cell.orthorhombic(
    (9.28489985, 16.08192007, 10.21426262), 18, name="SiO2", source="SALMON TBmBJ"
)


# --- the invariance that justifies the whole thing -------------------------


@pytest.mark.parametrize("reps", [1, 2, 4, 8])
def test_per_atom_is_supercell_invariant(reps):
    """A supercell multiplies V, N and a0 alike, so a0 per atom cannot move."""
    prim = Cell.from_volume(1525.2, 18)
    super_ = Cell.from_volume(1525.2 * reps, 18 * reps)
    a0_prim = 60.0
    a0_super = a0_prim * reps  # SALMON would report this many n_e per cell
    assert super_.to_per_atom(a0_super) == pytest.approx(prim.to_per_atom(a0_prim))


@pytest.mark.parametrize("reps", [1, 2, 4])
def test_density_is_also_invariant_but_not_comparable_to_an_atom(reps):
    prim = Cell.from_volume(1525.2, 18)
    super_ = Cell.from_volume(1525.2 * reps, 18 * reps)
    assert super_.density(60.0 * reps) == pytest.approx(prim.density(60.0))
    # ...and it is a *different* number from the per-atom one, which is why
    # one bound cannot serve both conventions.
    assert prim.density(60.0) != pytest.approx(prim.to_per_atom(60.0))


@pytest.mark.parametrize("reps", [1, 3])
def test_n_e_per_cell_and_per_volume_give_the_same_per_atom_y(reps):
    """The two ways a user can hold n_e convert to one per-atom Y."""
    cell = Cell.from_volume(1525.2 * reps, 18 * reps)
    n_e_cell = 0.6 * reps
    per_atom = convert_units(n_e_cell, cell, "per_cell", "per_atom")
    per_bohr3 = n_e_cell / cell.volume_au3
    assert per_atom == pytest.approx(0.6 / 18)
    assert convert_units(per_bohr3, cell, "per_bohr3", "per_atom") == pytest.approx(
        per_atom
    )


def test_round_trip():
    assert SIO2.from_per_atom(SIO2.to_per_atom(60.0)) == pytest.approx(60.0)


# --- the published values land where the module claims ---------------------


def test_published_solids_land_in_the_default_box():
    """The 0.82-16.4 range the default bound is built from."""
    lo, hi = A0_PER_ATOM_BOUNDS
    cases = {
        "SiO2_Ulmic": (SIO2, 0.0194 * SIO2.volume_au3),
        "SiO2_TBmBJ": (SIO2, 0.03934 * SIO2.volume_au3),
        "Diamond": (Cell.cubic(6.74, 8), 0.35 * 6.74**3),
    }
    for name, (cell, a0_cell) in cases.items():
        per_atom = cell.to_per_atom(a0_cell)
        assert lo < per_atom < hi, f"{name}: {per_atom}"
        assert 0.8 < per_atom < 17.0, f"{name}: {per_atom}"


def test_si_is_the_documented_outlier_but_inside_the_default_box():
    """Guards the module docstring: Si is ~100x the other solids per atom,
    yet the default box must still let a retrieval reach it."""
    si = Cell.cubic(10.21, 8)
    per_atom = si.to_per_atom(15353.94)  # its v1 retrieval result
    assert per_atom > 100 * 16.4
    assert A0_PER_ATOM_BOUNDS[0] < per_atom < A0_PER_ATOM_BOUNDS[1]
    assert A0_PER_ATOM_BOUNDS[0] < 3379.2549287 < A0_PER_ATOM_BOUNDS[1]


def test_omega_ws_is_volume_over_atoms():
    assert SIO2.omega_ws == pytest.approx(SIO2.volume_au3 / 18)
    assert Cell.cubic(10.0, 8).omega_ws == pytest.approx(125.0)


def test_atomic_cell_is_the_identity():
    c = Cell.atomic()
    assert c.to_per_atom(6.5146) == pytest.approx(6.5146)
    assert c.from_per_atom(6.5146) == pytest.approx(6.5146)


# --- constructors ----------------------------------------------------------


def test_orthorhombic_matches_the_salmon_cell():
    assert SIO2.volume_au3 == pytest.approx(1525.2, rel=1e-3)


def test_cubic_and_orthorhombic_agree_on_a_cube():
    assert Cell.cubic(3.0, 4).volume_au3 == pytest.approx(
        Cell.orthorhombic((3.0, 3.0, 3.0), 4).volume_au3
    )


def test_nonpositive_volume_rejected():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="volume_au3"):
            Cell.from_volume(bad, 1)


def test_nonpositive_lattice_constant_rejected():
    with pytest.raises(ValueError, match="lattice constants must be positive"):
        Cell((-1.0,), 1)


def test_zero_atoms_rejected():
    with pytest.raises(ValueError, match="n_atoms"):
        Cell((1.0,), 0)


def test_wrong_number_of_edges_rejected():
    with pytest.raises(ValueError, match="1 edge .cubic. or 3"):
        Cell((1.0, 2.0), 4)


def test_bad_angles_rejected():
    for bad in ((0.0, 90.0, 90.0), (90.0, 90.0, 180.0)):
        with pytest.raises(ValueError, match="angles_deg"):
            Cell((1.0, 1.0, 1.0), 1, bad)


# --- non-orthogonal cells --------------------------------------------------


def test_hexagonal_volume_matches_the_orthorhombic_supercell():
    """alpha-quartz: the 9-atom hexagonal primitive and the 18-atom SALMON box
    are the same material, so Omega_WS must agree.  This is an independent
    check on the triclinic volume formula."""
    a = 4.913 * BOHR_PER_ANGSTROM
    c = 5.405 * BOHR_PER_ANGSTROM
    hexa = Cell((a, a, c), 9, (90.0, 90.0, 120.0), "SiO2")
    assert hexa.omega_ws == pytest.approx(SIO2.omega_ws, rel=1e-3)


def test_a_box_is_the_degenerate_triclinic_case():
    assert Cell((2.0, 3.0, 4.0), 1).volume_au3 == pytest.approx(24.0)


# --- persistence -----------------------------------------------------------


def test_cell_round_trips_through_a_dict():
    assert Cell.from_dict(SIO2.to_dict()) == SIO2


def test_to_dict_is_json_safe_and_carries_the_derived_numbers():
    import json

    d = SIO2.to_dict()
    json.dumps(d)
    assert d["volume_au3"] == pytest.approx(SIO2.volume_au3)
    assert d["omega_ws_au3"] == pytest.approx(SIO2.omega_ws)
    assert d["source"] == "SALMON TBmBJ"


def test_describe_states_the_per_atom_conversion():
    text = SIO2.describe()
    assert "per atom" in text and "18 atoms" in text
    assert "Omega_WS" in text
    assert "n_e per cell / 18" in text
    assert "simulation ran at" in text


# --- the lattice-constant trap ---------------------------------------------


def test_experimental_cell_passes_validation():
    """Si at its experimental lattice constant must not warn."""
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM, 8, name="Si")
    assert si.validate() is None


def test_a_supercell_of_the_right_material_does_not_warn():
    """Validation compares volume *per atom*, so repetition is invisible."""
    a = 5.431 * BOHR_PER_ANGSTROM
    assert Cell.cubic(2 * a, 64, name="Si").validate() is None


def test_a_wrong_lattice_constant_warns_with_both_numbers():
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM * 1.10, 8, name="Si")  # 10% off
    msg = si.validate()
    assert msg is not None
    assert "Si" in msg and "%" in msg
    # It must say which cell to use, not merely that something differs.
    assert "simulation actually ran at" in msg


def test_small_deviations_are_tolerated():
    """A relaxed DFT geometry is routinely ~1% off and is not an error."""
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM * 1.01, 8, name="Si")
    assert si.validate() is None


def test_tolerance_is_adjustable():
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM * 1.01, 8, name="Si")
    assert si.validate(tol=0.001) is not None


def test_unknown_material_says_nothing():
    assert Cell.cubic(7.0, 8, name="Unobtainium").validate() is None
    assert Cell.cubic(7.0, 8).validate() is None


def test_warn_if_unexpected_emits_a_warning():
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM * 1.5, 8, name="Si")
    with pytest.warns(UserWarning, match="simulation actually ran at"):
        si.warn_if_unexpected()


def test_warn_if_unexpected_is_silent_when_fine():
    si = Cell.cubic(5.431 * BOHR_PER_ANGSTROM, 8, name="Si")
    with warnings_as_errors():
        si.warn_if_unexpected()


class warnings_as_errors:
    def __enter__(self):
        import warnings as w

        self._c = w.catch_warnings()
        self._c.__enter__()
        w.simplefilter("error")
        return self

    def __exit__(self, *a):
        return self._c.__exit__(*a)


def test_sio2_salmon_cell_matches_experimental_quartz():
    """The SALMON cell is 2x the 9-atom hexagonal primitive; it should pass."""
    assert SIO2.validate() is None


# --- the E_g window --------------------------------------------------------


def test_gap_window_is_plus_minus_three_ev():
    eg = 0.366  # SiO2_TBmBJ
    lo, hi = gap_bounds(eg)
    assert hi - eg == pytest.approx(GAP_WINDOW_EV / HARTREE_EV)
    assert eg - lo == pytest.approx(GAP_WINDOW_EV / HARTREE_EV)


def test_gap_window_stays_positive():
    """3 eV below a 0.108 Ha (2.9 eV) gap is negative; it must be floored."""
    lo, hi = gap_bounds(0.108)  # Si_TBmBJ
    assert lo > 0.0
    assert hi == pytest.approx(0.108 + GAP_WINDOW_EV / HARTREE_EV)


def test_gap_window_width_is_adjustable():
    lo, hi = gap_bounds(0.5, window_ev=1.0)
    assert hi - lo == pytest.approx(2.0 / HARTREE_EV)


def test_gap_window_rejects_a_nonpositive_gap():
    for bad in (0.0, -0.1):
        with pytest.raises(ValueError, match="E_g must be positive"):
            gap_bounds(bad)


def test_gap_window_is_narrower_than_the_multiplicative_rule():
    """The point of the change: [E_g/5, 5 E_g] is enormous for a known gap."""
    eg = 0.366
    lo, hi = gap_bounds(eg)
    assert (hi - lo) < (5 * eg - eg / 5) / 3


# --- a0 bounds -------------------------------------------------------------


def test_a0_box_brackets_the_published_sio2_value_per_atom():
    lo, hi = A0_PER_ATOM_BOUNDS
    assert lo < 60.0 / 18 < hi


def test_a0_box_is_far_tighter_than_the_old_eight_decades():
    lo, hi = A0_PER_ATOM_BOUNDS
    assert np.log10(hi / lo) <= 5.0 + 1e-12  # was 1e-6..1e2, i.e. 8 decades


def test_crystal_a0_box_is_the_per_atom_box_whatever_the_cell():
    """The box does not scale with the cell: a0 and Y are both per atom."""
    start = dict(E_g=0.366, a0=60.0 / 18, a1=1.0, a2=1.0, a3=1.0)
    for cell in (SIO2, Cell.from_volume(SIO2.volume_au3 * 3, 54)):
        p = setup_parameters(start, is_crystal=True, cell=cell)
        assert (p["a0"].min, p["a0"].max) == A0_PER_ATOM_BOUNDS
        assert p["a0"].value == pytest.approx(60.0 / 18)


@pytest.mark.parametrize("key", ["a0_per_au3", "lattice_constant_au"])
def test_legacy_per_volume_input_is_refused(key):
    """a0 enters per atom only; legacy per-volume input must be converted."""
    with pytest.raises(ValueError, match="per atom"):
        setup_parameters(
            {"E_g": 0.235, "a0": 13.4, key: 0.35, "a1": 14.0},
            is_crystal=True,
            cell=Cell.cubic(6.72, 8),
        )


def test_legacy_per_cell_a0_enters_per_atom():
    p = setup_parameters(
        dict(E_g=0.366, a0=60.0, a1=1.0, a2=1.0, a3=1.0),
        is_crystal=True,
        cell=SIO2,
        a0_units="per_cell",
    )
    assert p["a0"].value == pytest.approx(60.0 / 18)


# --- lattice constants alone are not enough --------------------------------


def test_same_crystal_described_two_ways_agrees():
    """Lattice constants alone cannot give a per-atom number: the basis is
    needed too.  Conventional (a^3, 8 atoms) and primitive FCC (a^3/4, 2) are
    the same Si, and must give the same Wigner-Seitz volume."""
    a = 5.431 * BOHR_PER_ANGSTROM
    conventional = Cell.cubic(a, 8, name="Si")
    primitive = Cell.from_volume(a**3 / 4, 2, name="Si")
    assert conventional.omega_ws == pytest.approx(primitive.omega_ws)
    assert conventional.validate() is None and primitive.validate() is None


def test_mismatched_volume_and_atom_count_is_caught():
    """The classic error: conventional cell volume, primitive atom count.

    Off by exactly the 4 lattice points of the FCC conventional cell, which
    would rescale a published a0 per atom by 4.
    """
    a = 5.431 * BOHR_PER_ANGSTROM
    good = Cell.cubic(a, 8, name="Si")
    mismatched = Cell.cubic(a, 2, name="Si")
    assert mismatched.omega_ws == pytest.approx(4 * good.omega_ws)
    assert mismatched.to_per_atom(1.0) == pytest.approx(4 * good.to_per_atom(1.0))
    msg = mismatched.validate()
    assert msg is not None and "simulation actually ran at" in msg


def test_cold_start_box_keeps_sio2_scale_but_excludes_negative_a3():
    """The stored SiO2 TBmBJ a0 and a1 stay reachable.  Its a3 = -30 does not:
    negative a3 turns the damping into growth, and every such SiO2 fit diverged
    beyond ~2 um at 1.7 V/A, so the default box is a3 >= 0."""
    from gasfir.parameter_sets import get_parameters
    from gasfir.retrieval import cold_start_params

    stored = get_parameters("SiO2_TBmBJ").values
    _, bounds = cold_start_params(stored, cell=SIO2)
    for k in ("a0", "a1"):
        lo, hi = bounds[k]
        assert lo <= stored[k] <= hi, k
    assert bounds["a3"][0] == 0.0 and stored["a3"] < bounds["a3"][0]
