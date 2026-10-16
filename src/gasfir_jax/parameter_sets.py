r"""Published parameter sets, with the cell each solid's ``a0`` refers to.

``a0`` here is **per atom** for every entry, atoms and solids alike -- see
:mod:`gasfir_jax.normalization`.  That is what makes the numbers in this file
comparable to each other, and it is why each solid carries a
:class:`~gasfir_jax.normalization.Cell`: without one, ``a0`` cannot be turned
back into the per-cell or per-cm^3 figure an experiment or a plot wants.

Legacy stores ``a0_per_au3`` plus ``lattice_constant_au`` and reconstructs
``a0 = a0_per_au3 * lattice_constant_au**3``.  That form is not used here.  It
cannot express a non-cubic cell -- the SALMON alpha-quartz cell is
9.285 x 16.082 x 10.214 bohr -- and its meaning is not consistent across
entries: SiO2 sets ``lattice_constant_au = 1`` because the Ulmic data was
already converted, while Si and Diamond use a real lattice constant.  Each
entry below records where its number came from, so the conversion can be
checked rather than trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .normalization import Cell, convert_units

__all__ = ["ParameterSet", "PARAMETER_SETS", "get_parameters", "list_parameters"]

# The SALMON alpha-quartz cell, from legacy SiO2_TBmBJ/run_retrieval.py:
# 9.28489985 x 16.08192007 x 10.21426262 bohr, 18 atoms.  Cross-checked against
# the 9-atom hexagonal primitive (a = 4.913 A, c = 5.405 A, gamma = 120 deg),
# which gives the same Wigner-Seitz volume to 1e-3.
_SIO2_CELL = Cell.orthorhombic(
    (9.28489985, 16.08192007, 10.21426262),
    18,
    name="SiO2",
    source="SALMON, alpha-quartz",
)
# The 8-atom conventional cubic cells SALMON simulates (config/diamond.yaml and
# config/silicon.yaml, al in bohr), so n_e "per cell" in the data and a0 per
# cell here count over the same 8 atoms.
_DIAMOND_CELL = Cell.cubic(
    6.72, 8, name="Diamond", source="SALMON config/diamond.yaml, cubic, 8 atoms"
)
_SI_CELL = Cell.cubic(
    10.26, 8, name="Si", source="SALMON config/silicon.yaml, cubic, 8 atoms"
)

# The lattice constants legacy divided by to get its a0_per_au3.  They differ
# from SALMON's (diamond 6.74 vs 6.72, Si 10.21 vs 10.26 bohr), so per-atom a0
# is reconstructed with *these*: the fitted quantity is per cell, and using the
# SALMON cell here would shift it by (a_legacy / a_salmon)^3 -- +0.9 % for
# diamond, -1.5 % for Si -- for no physical reason.  Only the per-bohr^3
# figure changes with the cell.
_LEGACY_DIAMOND_A, _LEGACY_SI_A = 6.74, 10.21


@dataclass(frozen=True)
class ParameterSet:
    """A published set, and what its ``a0`` is counted over.

    Attributes:
        values: ``{name: value}``, with ``a0`` **per atom**.
        cell: The cell for a solid; ``None`` for an atomic target, where
            per-atom is the only unit there is.
        note: Provenance -- the data, the method, and anything that makes the
            numbers less than trustworthy.
        verified: ``False`` marks a set this package has reason to doubt.
    """

    values: Dict[str, float]
    cell: Optional[Cell] = None
    note: str = ""
    verified: bool = True
    _extras: Dict[str, float] = field(default_factory=dict, repr=False)

    def a0_in(self, units: str) -> float:
        """``a0`` expressed in ``units`` (see
        :data:`~gasfir_jax.normalization.A0_UNITS`).

        Raises:
            ValueError: For a solid unit on an atomic set, which has no cell.
        """
        a0 = self.values["a0"]
        if units == "per_atom":
            return a0
        if self.cell is None:
            raise ValueError(
                f"{units!r} needs a cell, and this is an atomic set where "
                f"per_atom is the only meaningful unit."
            )
        return convert_units(a0, self.cell, "per_atom", units)

    def is_crystal(self) -> bool:
        return self.cell is not None


def _atom(note: str, **values: float) -> ParameterSet:
    return ParameterSet(values=values, cell=None, note=note)


PARAMETER_SETS: Dict[str, ParameterSet] = {
    # --- atoms: a0 is already per atom, carried over unchanged -----------
    "H_diabatic": _atom(
        "hydrogen, diabatic TDSE",
        E_g=0.5,
        a0=6.5146,
        a1=3.5,
        a2=3.4130,
        a3=3.1902,
        a4=-0.5,
    ),
    "H_SFA": _atom("hydrogen, SFA", E_g=0.5, a0=3.3766, a1=1e-9, a4=0.0),
    "H_QS": _atom("hydrogen, quasi-static", E_g=0.5, a0=2.837),
    "Ar_SAE": _atom("argon, single-active-electron", E_g=0.57915, a0=16.4),
    "He_Hacc5": _atom("helium, haCC(5)", E_g=0.90356, a0=0.82),
    "Ne_Hacc4_QS": _atom("neon, haCC(4), quasi-static", E_g=0.79246, a0=0.93168),
    "Cs_QS": _atom("caesium, quasi-static", E_g=0.1431, a0=1.1012),
    "K_QS": _atom("potassium, quasi-static", E_g=0.15952, a0=0.82829),
    "Rb_QS": _atom("rubidium, quasi-static", E_g=0.15351, a0=0.83824),
    # --- solids: a0 converted from legacy's per-bohr^3 to per atom -------
    "SiO2_Ulmic": ParameterSet(
        values=dict(
            E_g=0.347,
            # legacy a0_per_au3 = 0.0194, x Omega_WS 84.73 bohr^3/atom
            a0=0.0194 * _SIO2_CELL.omega_ws,
            a1=1.015,
            m_eff=0.26,
        ),
        cell=_SIO2_CELL,
        note=(
            "alpha-quartz, Ulmic data. Legacy stored a0_per_au3 = 0.0194 with "
            "lattice_constant_au = 1, i.e. already a density, because that "
            "data had n_e converted before fitting. Converted here with the "
            "SALMON cell's Wigner-Seitz volume, which assumes the two "
            "describe the same material density."
        ),
    ),
    "SiO2_TBmBJ": ParameterSet(
        values=dict(
            E_g=0.366,
            # 60 per 18-atom cell is the primary number; legacy's stored
            # a0_per_au3 = 0.03934 is that divided by V and rounded, so
            # deriving from it instead would reintroduce the rounding.
            a0=60.0 / 18,
            a1=1.015,
            m_eff=0.26,
            a2=4.0,
            a3=-30.0,
        ),
        cell=_SIO2_CELL,
        note=(
            "alpha-quartz, SALMON TBmBJ TDDFT, n_e per 18-atom cell "
            "(a0 = 60 per cell). Acos8 1-cycle pulses, 0.7-1.7 V/A, "
            "420-1400 nm; legacy reports red-chi2 0.47 at 5% errors."
        ),
    ),
    "Diamond_TBmBJ": ParameterSet(
        values=dict(E_g=0.235, a0=0.35 * _LEGACY_DIAMOND_A**3 / 8, a1=14.0),
        cell=_DIAMOND_CELL,
        note=(
            "diamond, TBmBJ. Legacy a0_per_au3 = 0.35 at lattice constant "
            "6.74 bohr; per bohr^3 it is 0.353 in the SALMON 6.72 bohr cell."
        ),
    ),
    "Si_TBmBJ": ParameterSet(
        values=dict(E_g=0.108, a0=25.4 * _LEGACY_SI_A**3 / 8),
        cell=_SI_CELL,
        note=(
            "UNVERIFIED. Legacy a0_per_au3 = 25.4 gives 3380 per atom, against "
            "1.6-13.4 for the other solids and 0.82-16.4 for every atom -- "
            "three orders out under every normalization, so not a unit slip. "
            "Legacy's own Si_TBmBJ_retrieval_result.json also disagrees with "
            "the stored value: a0 = 15353.94 per cell is 14.4 per bohr^3, not "
            "25.4. Either Si's Y means something different from the other "
            "sets, or this entry needs refitting."
        ),
        verified=False,
    ),
}


def get_parameters(name: str) -> ParameterSet:
    """Look up a published set by name.

    Raises:
        KeyError: Naming the available sets, because a typo here otherwise
            surfaces much later as a strange fit.
    """
    try:
        return PARAMETER_SETS[name]
    except KeyError:
        raise KeyError(
            f"no parameter set {name!r}; available: "
            f"{', '.join(sorted(PARAMETER_SETS))}"
        ) from None


def list_parameters(crystals_only: bool = False) -> Dict[str, ParameterSet]:
    """Every set, or only the solids."""
    if not crystals_only:
        return dict(PARAMETER_SETS)
    return {k: v for k, v in PARAMETER_SETS.items() if v.is_crystal()}
