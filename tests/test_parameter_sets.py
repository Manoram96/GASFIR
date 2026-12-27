"""The published sets, and that their a0 really is one comparable quantity.

The spread test is the load-bearing one: the whole case for per-atom
normalization is that it puts atoms and solids on one scale, and if a future
edit breaks that, the default a0 bound stops being defensible.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir.normalization import A0_PER_ATOM_BOUNDS, Cell, convert_units
from gasfir.parameter_sets import (
    PARAMETER_SETS,
    ParameterSet,
    get_parameters,
    list_parameters,
)

# --- the invariant the default bound rests on ------------------------------


def test_every_verified_set_is_inside_the_default_box():
    lo, hi = A0_PER_ATOM_BOUNDS
    for name, ps in PARAMETER_SETS.items():
        if ps.verified:
            assert lo < ps.a0_in("per_atom") < hi, name


def test_verified_sets_span_a_factor_of_twenty():
    """0.82-16.4, atoms and solids together -- the measurement the whole
    per-atom choice was made on."""
    vals = [p.a0_in("per_atom") for p in PARAMETER_SETS.values() if p.verified]
    assert max(vals) / min(vals) == pytest.approx(20.0, rel=0.05)
    assert min(vals) == pytest.approx(0.82, rel=1e-3)
    assert max(vals) == pytest.approx(16.4, rel=1e-3)


def test_si_is_the_only_unverified_set_and_says_why():
    unverified = [k for k, v in PARAMETER_SETS.items() if not v.verified]
    assert unverified == ["Si_TBmBJ"]
    note = PARAMETER_SETS["Si_TBmBJ"].note
    assert "UNVERIFIED" in note and "15353.94" in note


def test_si_is_an_outlier_yet_inside_the_default_box():
    """Si is ~200x the other solids per atom, but a default retrieval can reach it."""
    lo, hi = A0_PER_ATOM_BOUNDS
    si = PARAMETER_SETS["Si_TBmBJ"].a0_in("per_atom")
    assert si > 100 * 16.4
    assert lo < si < hi


# --- the legacy values are reproduced, not reinvented ----------------------


@pytest.mark.parametrize(
    "name,per_bohr3,per_cell,cell_ratio",
    [
        ("SiO2_Ulmic", 0.0194, 29.59, 1.0),
        ("SiO2_TBmBJ", 0.03934, 60.0, 1.0),  # per_bohr3 is legacy's rounded value
        # Legacy divided by 6.74 / 10.21 bohr; the cells are now SALMON's
        # 6.72 / 10.26, so only per-bohr^3 moves, by (a_legacy / a_salmon)^3.
        ("Diamond_TBmBJ", 0.35, 107.2, (6.74 / 6.72) ** 3),
        ("Si_TBmBJ", 25.4, 27033.0, (10.21 / 10.26) ** 3),
    ],
)
def test_solid_conversions_match_legacy(name, per_bohr3, per_cell, cell_ratio):
    """Legacy's per-cell figure is reproduced exactly; its a0_per_au3 up to the
    change of cell volume."""
    ps = PARAMETER_SETS[name]
    assert ps.a0_in("per_cell") == pytest.approx(per_cell, rel=1e-3)
    assert ps.a0_in("per_bohr3") == pytest.approx(per_bohr3 * cell_ratio, rel=1e-3)


@pytest.mark.parametrize("name,a", [("Diamond_TBmBJ", 6.72), ("Si_TBmBJ", 10.26)])
def test_cubic_cells_are_salmons(name, a):
    """The cell must be the one the SALMON data's n_e is counted over."""
    cell = PARAMETER_SETS[name].cell
    assert cell.n_atoms == 8
    assert cell.volume_au3 == pytest.approx(a**3)


def test_sio2_tbmbj_is_the_documented_sixty_per_cell():
    assert PARAMETER_SETS["SiO2_TBmBJ"].a0_in("per_cell") == pytest.approx(60.0)


@pytest.mark.parametrize(
    "name,a0", [("H_diabatic", 6.5146), ("Ar_SAE", 16.4), ("He_Hacc5", 0.82)]
)
def test_atomic_values_are_unchanged(name, a0):
    """Atoms were already per atom; normalization must not have touched them."""
    assert PARAMETER_SETS[name].values["a0"] == pytest.approx(a0)
    assert PARAMETER_SETS[name].a0_in("per_atom") == pytest.approx(a0)


# --- unit handling ---------------------------------------------------------


@pytest.mark.parametrize("units", ["per_atom", "per_cell", "per_bohr3", "per_cm3"])
def test_round_trip_through_every_unit(units):
    ps = PARAMETER_SETS["SiO2_TBmBJ"]
    back = convert_units(ps.a0_in(units), ps.cell, units, "per_atom")
    assert back == pytest.approx(ps.a0_in("per_atom"))


def test_atomic_sets_refuse_solid_units():
    for units in ("per_cell", "per_bohr3", "per_cm3"):
        with pytest.raises(ValueError, match="needs a cell"):
            PARAMETER_SETS["H_diabatic"].a0_in(units)


def test_atomic_sets_allow_per_atom():
    assert PARAMETER_SETS["H_diabatic"].a0_in("per_atom") == pytest.approx(6.5146)


def test_unknown_unit_rejected():
    with pytest.raises(ValueError, match="must be one of"):
        PARAMETER_SETS["SiO2_TBmBJ"].a0_in("per_furlong")


# --- the store itself ------------------------------------------------------


def test_every_solid_carries_a_cell_and_every_atom_does_not():
    for name, ps in PARAMETER_SETS.items():
        has_cell = ps.cell is not None
        assert has_cell == ps.is_crystal()
        assert has_cell == ("SiO2" in name or "Diamond" in name or name == "Si_TBmBJ")


def test_every_set_has_a0_and_a_note():
    for name, ps in PARAMETER_SETS.items():
        assert "a0" in ps.values, name
        assert ps.note, name


def test_every_set_has_a_positive_gap():
    for name, ps in PARAMETER_SETS.items():
        assert ps.values["E_g"] > 0, name


def test_get_parameters_without_a_name_lists_the_materials():
    """v1 behaviour: no argument returns the available materials."""
    catalogue = get_parameters()
    assert isinstance(catalogue, dict)
    assert "H_diabatic" in catalogue and "SiO2_Ulmic" in catalogue
    assert catalogue["H_diabatic"] == "hydrogen, diabatic TDSE"
    assert list(catalogue) == sorted(catalogue)


def test_get_parameters_names_the_alternatives_on_a_typo():
    with pytest.raises(KeyError, match="no parameter set"):
        get_parameters("SiO2_TBmBj")
    try:
        get_parameters("nope")
    except KeyError as e:
        assert "SiO2_TBmBJ" in str(e)


def test_list_parameters_filters_to_crystals():
    crystals = list_parameters(crystals_only=True)
    assert set(crystals) == {"SiO2_Ulmic", "SiO2_TBmBJ", "Diamond_TBmBJ", "Si_TBmBJ"}
    assert len(list_parameters()) == len(PARAMETER_SETS)


def test_list_parameters_returns_a_copy():
    list_parameters()["H_diabatic"] = None
    assert PARAMETER_SETS["H_diabatic"] is not None


def test_parameter_set_is_constructible_directly():
    ps = ParameterSet(values={"a0": 2.0, "E_g": 0.3}, cell=Cell.cubic(5.0, 4))
    assert ps.a0_in("per_cell") == pytest.approx(8.0)
    assert ps.is_crystal()


def test_every_set_converts_to_kernel_params_and_evaluates(small_case):
    """Regression: 9 of 12 sets originally omitted a1 and a2, which are
    required positional fields on KernelParams."""
    from gasfir.kernel import KernelParams
    from gasfir.observables import ionization_probability

    _, grid, fields, _ = small_case
    for name, ps in PARAMETER_SETS.items():
        kp = ps.to_kernel_params()
        assert isinstance(kp, KernelParams), name
        assert ps.kernel_params == kp
        assert kp.E_g == pytest.approx(ps.values["E_g"])
        assert kp.a0 == pytest.approx(ps.values["a0"])
        assert kp.a1 > 0.0, f"{name}: a1 must be positive"
        # Evaluate the kernel on a small pulse to ensure all parameters are finite
        prob = float(ionization_probability(fields, grid, kp))
        assert prob == prob, f"{name}: ionization_probability returned NaN"


def test_to_kernel_params_accepts_overrides():
    kp = get_parameters("Ar_SAE").to_kernel_params(alpha_pol=0.7, a4=-0.2)
    assert kp.alpha_pol == pytest.approx(0.7)
    assert kp.a4 == pytest.approx(-0.2)
    assert kp.a0 == pytest.approx(16.4)


@pytest.mark.parametrize(
    "alias,target",
    [
        ("Hydrogen", "H_diabatic"),
        ("Hydrogen_diabatic", "H_diabatic"),
        ("H_TDSE", "H_diabatic"),
        ("Hydrogen_SFA", "H_SFA"),
        ("Hydrogen_QS", "H_QS"),
    ],
)
def test_aliases_resolve_to_canonical_sets(alias, target):
    assert get_parameters(alias) == get_parameters(target)


def test_solid_sets_return_the_electron_density():
    """Solid sets are fitted to n_e, so the probability calls return n_e."""
    from gasfir import (
        create_pulse,
        get_parameters,
        ionization_probability,
        ionization_probability_batch,
        probability_from_pulse,
    )

    pulse = create_pulse(800.0, 2e14, 0.0, 2.0)
    n_e = float(
        probability_from_pulse(pulse, "SiO2_Ulmic", return_electron_density=True)
    )
    P = float(
        probability_from_pulse(pulse, "SiO2_Ulmic", return_electron_density=False)
    )
    assert abs(P - (1.0 - np.exp(-n_e))) < 1e-12 * max(P, 1.0)
    assert n_e > P  # the two must differ here, or the test proves nothing
    solid = get_parameters("SiO2_Ulmic")
    for got in (
        probability_from_pulse(pulse, "SiO2_Ulmic"),
        probability_from_pulse(pulse, solid),
        ionization_probability(pulse, solid),
        pulse.ionization_probability("SiO2_Ulmic"),
        ionization_probability_batch([pulse], "SiO2_Ulmic")[0],
    ):
        assert float(got) == pytest.approx(n_e, rel=1e-12)
    # A bare KernelParams carries no cell, so it stays a probability.
    assert float(
        probability_from_pulse(pulse, solid.to_kernel_params())
    ) == pytest.approx(P, rel=1e-12)


def test_atomic_sets_return_the_probability():
    from gasfir import create_pulse, probability_from_pulse

    pulse = create_pulse(800.0, 1e14, 0.0, 2.0)
    P = float(probability_from_pulse(pulse, "H_diabatic"))
    n_e = float(
        probability_from_pulse(pulse, "H_diabatic", return_electron_density=True)
    )
    assert P == pytest.approx(1.0 - np.exp(-n_e), rel=1e-12)
