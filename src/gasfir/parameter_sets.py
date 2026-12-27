r"""Published parameter sets, with the cell each solid's ``a0`` refers to.

``a0`` here is **per atom** for every entry, atoms and solids alike -- see
:mod:`gasfir.normalization`.  That is what makes the numbers in this file
comparable to each other, and it is why each solid carries a
:class:`~gasfir.normalization.Cell`: without one, ``a0`` cannot be turned
back into the per-cell or per-cm^3 figure an experiment or a plot wants.

v1 stored ``a0_per_au3`` plus ``lattice_constant_au`` and reconstructed
``a0 = a0_per_au3 * lattice_constant_au**3``, which is per cell.  That form is
not used here: it cannot express a non-cubic cell -- the SALMON alpha-quartz
cell is 9.285 x 16.082 x 10.214 bohr -- and its meaning was not consistent
across entries (SiO2 set ``lattice_constant_au = 1`` because the Ulmic data was
already a density; Si and Diamond used a real lattice constant).  Each v1
value was converted **once** to the per-atom number stored below, and the
comment beside it records the conversion, so it can be checked rather than
trusted.  The cells are the ones the TBmBJ simulations ran at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp

from .kernel import KernelParams
from .normalization import Cell, convert_units

__all__ = [
    "ParameterSet",
    "PARAMETER_SETS",
    "PARAMETER_ALIASES",
    "get_parameters",
    "list_parameters",
]

# The SALMON alpha-quartz cell, from v1 SiO2_TBmBJ/run_retrieval.py:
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

    values: Dict[str, Any]
    cell: Optional[Cell] = None
    note: str = ""
    verified: bool = True
    _extras: Dict[str, float] = field(default_factory=dict, repr=False)

    def a0_in(self, units: str) -> float:
        """``a0`` expressed in ``units`` (see
        :data:`~gasfir.normalization.A0_UNITS`).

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

    def to_kernel_params(self, **overrides: Any) -> KernelParams:
        """Build a :class:`~gasfir.kernel.KernelParams` from this set.

        Scalar entries are stored as floats, while vector/matrix entries for
        ``m_eff`` (or ``inv_mass``) and ``alpha_pol`` are preserved as
        ``float64`` JAX arrays.

        Args:
            **overrides: Optional parameter values to override on the returned
                :class:`~gasfir.kernel.KernelParams` (e.g. ``alpha_pol=0.7`` or
                a ``(3, 3)`` ``m_eff`` / ``inv_mass`` tensor).

        Returns:
            A :class:`~gasfir.kernel.KernelParams` ready for kernel
            evaluation or differentiation.
        """
        merged = dict(self.values)
        merged.update(overrides)
        kw: Dict[str, Any] = {}
        for k, v in merged.items():
            if k in KernelParams._fields:
                arr = jnp.asarray(v, dtype=jnp.float64)
                kw[k] = (
                    float(v) if arr.ndim == 0 and not isinstance(v, jax.Array) else arr
                )
        if (
            "inv_mass" in merged
            and "m_eff" not in overrides
            and "m_eff" not in self.values
        ):
            kw["m_eff"] = jnp.linalg.inv(
                jnp.asarray(merged["inv_mass"], dtype=jnp.float64)
            )
        if "inv_mass" in overrides and "m_eff" not in overrides:
            kw["m_eff"] = jnp.linalg.inv(
                jnp.asarray(overrides["inv_mass"], dtype=jnp.float64)
            )
        return KernelParams(**kw)

    @property
    def kernel_params(self) -> KernelParams:
        """This parameter set as a :class:`~gasfir.kernel.KernelParams`."""
        return self.to_kernel_params()

    @property
    def E_g(self) -> float:
        """Bandgap / ionization potential ``E_g`` in atomic units (Hartree)."""
        return float(self.values["E_g"])


def _atom(note: str, **values: float) -> ParameterSet:
    return ParameterSet(values=values, cell=None, note=note)


#: The published parameter sets, keyed by name.  See :func:`get_parameters`.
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
    "H_SFA": _atom(
        "hydrogen, SFA",
        E_g=0.5,
        a0=3.3766,
        a1=3.5,
        a2=2.0358,
        a3=0.2757,
        a4=0.0,
    ),
    "H_QS": _atom(
        "hydrogen, quasi-static",
        E_g=0.5,
        a0=2.837,
        a1=3.5,
        a2=3.8752,
        a4=-0.5,
    ),
    "Ar_SAE": _atom(
        "argon, single-active-electron",
        E_g=0.57915,
        a0=16.4,
        a1=4.4,
        a2=2.8,
        a3=2.6,
    ),
    "He_Hacc5": _atom(
        "helium, haCC(5)",
        E_g=0.90356,
        a0=0.82,
        a1=2.0,
        a2=3.26,
        a3=0.38,
    ),
    "Ne_Hacc4_QS": _atom(
        "neon, haCC(4), quasi-static",
        E_g=0.79246,
        a0=0.93168,
        a1=1.9131,
        a2=4.1697,
        a4=-0.02901,
    ),
    "Cs_QS": _atom(
        "caesium, quasi-static",
        E_g=0.1431,
        a0=1.1012,
        a1=10.1019,
        a2=6.0,
        a4=-2.7408,
    ),
    "K_QS": _atom(
        "potassium, quasi-static",
        E_g=0.15952,
        a0=0.82829,
        a1=8.1432,
        a2=6.0,
        a4=-2.7671,
    ),
    "Rb_QS": _atom(
        "rubidium, quasi-static",
        E_g=0.15351,
        a0=0.83824,
        a1=8.5494,
        a2=6.0,
        a4=-2.7973,
    ),
    "Fr_QS": _atom(
        "francium, quasi-static",
        E_g=0.14967,
        a0=1.0073,
        a1=9.2829,
        a2=6.0,
        a4=-2.7418,
    ),
    # --- solids: a0 converted from v1's per-bohr^3 to per atom -------
    "SiO2_Ulmic": ParameterSet(
        values=dict(
            E_g=0.347,
            # v1 a0_per_au3 0.0194 x Omega_WS 84.73 bohr^3/atom (SALMON cell)
            a0=1.6438090518,
            a1=1.5,
            a2=0.8,
            a3=-5.68,
            m_eff=0.235,
        ),
        cell=_SIO2_CELL,
        note=(
            "alpha-quartz, Ulmic data. v1 stored a0_per_au3 = 0.0194 with "
            "lattice_constant_au = 1, i.e. already a density, because that "
            "data had n_e converted before fitting. Converted here with the "
            "SALMON cell's Wigner-Seitz volume, which assumes the two "
            "describe the same material density."
        ),
    ),
    "SiO2_TBmBJ": ParameterSet(
        values=dict(
            E_g=0.366,
            # 60 per 18-atom cell / 18.  Not from v1's a0_per_au3 0.03934,
            # which is that 60 divided by V and rounded.
            a0=3.3333333333,
            a1=1.015,
            m_eff=0.26,
            a2=4.0,
            a3=-30.0,
        ),
        cell=_SIO2_CELL,
        note=(
            "alpha-quartz, SALMON TBmBJ TDDFT, n_e per 18-atom cell "
            "(a0 = 60 per cell). Acos8 1-cycle pulses, 0.7-1.7 V/A, "
            "420-1400 nm; v1 reports red-chi2 0.47 at 5% errors."
        ),
    ),
    "Diamond_TBmBJ": ParameterSet(
        # v1 a0_per_au3 0.35 x 6.74^3 bohr^3 (its lattice constant) = 107.16
        # per 8-atom cell, / 8
        values=dict(
            E_g=0.235,
            a0=13.39546355,
            a1=14.0,
            a2=1.7,
            a3=-3.0,
            m_eff=0.115,
        ),
        cell=_DIAMOND_CELL,
        note=(
            "diamond, TBmBJ. v1 a0_per_au3 = 0.35 at lattice constant "
            "6.74 bohr = 107.16 per cell; per bohr^3 it is 0.353 in the "
            "SALMON 6.72 bohr cell."
        ),
    ),
    "Si_TBmBJ": ParameterSet(
        # v1 a0_per_au3 25.4 x 10.21^3 bohr^3 (its lattice constant) =
        # 27034 per 8-atom cell, / 8
        values=dict(
            E_g=0.108,
            a0=3379.2549287,
            a1=25.7,
            a2=-0.32,
            a3=7.7,
            m_eff=0.080,
        ),
        cell=_SI_CELL,
        note=(
            "UNVERIFIED. v1 a0_per_au3 = 25.4 gives 3380 per atom, against "
            "1.6-13.4 for the other solids and 0.82-16.4 for every atom -- "
            "three orders out under every normalization, so not a unit slip. "
            "v1's own Si_TBmBJ_retrieval_result.json also disagrees with "
            "the stored value: a0 = 15353.94 per cell is 14.4 per bohr^3, not "
            "25.4. Either Si's Y means something different from the other "
            "sets, or this entry needs refitting."
        ),
        verified=False,
    ),
}

#: Maps common and v1 names to the canonical keys of ``PARAMETER_SETS``.
PARAMETER_ALIASES: Dict[str, str] = {
    "Hydrogen": "H_diabatic",
    "Hydrogen_diabatic": "H_diabatic",
    "H_TDSE": "H_diabatic",
    "H_TDSE_diabatic": "H_diabatic",
    "Hydrogen_SFA": "H_SFA",
    "Hydrogen_QS": "H_QS",
    "Argon": "Ar_SAE",
    "Argon_SAE": "Ar_SAE",
    "Helium_Hacc5": "He_Hacc5",
    "Neon_Hacc4_QS": "Ne_Hacc4_QS",
}


def get_parameters(name: Optional[str] = None):
    """Look up a published set by name (or standard alias).

    Called with **no argument** it returns ``{name: note}`` for every set,
    sorted by name:

    >>> get_parameters()  # doctest: +ELLIPSIS
    {'Ar_SAE': 'argon, single-active-electron', 'Cs_QS': 'caesium, quasi-static', ...}

    Raises:
        KeyError: Naming the available sets, because a typo here otherwise
            surfaces much later as a strange fit.
    """
    if name is None:
        return {k: PARAMETER_SETS[k].note for k in sorted(PARAMETER_SETS)}
    canonical = PARAMETER_ALIASES.get(name, name)
    try:
        return PARAMETER_SETS[canonical]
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
