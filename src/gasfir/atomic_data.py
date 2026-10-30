"""First ionization potentials and static dipole polarizabilities.

Atomic ionization potentials for all 118 elements come from the NIST Atomic
Spectra Database (ASD), https://physics.nist.gov/PhysRefData/ASD/ionEnergy.html.
Values are stored in electronvolts and converted to atomic units (Hartree)
via :class:`~gasfir.units.AtomicUnits`.

To integrate coherently with the rest of GASFIR:

* :func:`get_ionization_potential` resolves published
  :mod:`~gasfir.parameter_sets` names/aliases first (returning their exact
  stored ``E_g``), then periodic-table symbols or English element names, and
  finally dataset target keys (:data:`IP_EV`).
* :data:`IP_EV` and :data:`ALPHA_POL` provide the single source of truth used
  by :mod:`~gasfir.datasets`.
"""

from __future__ import annotations

from typing import Optional

from .units import AtomicUnits

__all__ = [
    "ALPHA_POL",
    "IONIZATION_POTENTIALS_EV",
    "IONIZATION_POTENTIALS_eV",
    "IP_EV",
    "get_ionization_potential",
    "get_polarizability",
    "list_elements",
]

#: NIST first ionization potentials for elements Z = 1..118 (symbol -> eV).
IONIZATION_POTENTIALS_EV: dict[str, float] = {
    "H": 13.5984,
    "He": 24.5874,
    "Li": 5.3917,
    "Be": 9.3227,
    "B": 8.2980,
    "C": 11.2603,
    "N": 14.5341,
    "O": 13.6181,
    "F": 17.4228,
    "Ne": 21.5645,
    "Na": 5.1391,
    "Mg": 7.6462,
    "Al": 5.9858,
    "Si": 8.1517,
    "P": 10.4867,
    "S": 10.3600,
    "Cl": 12.9676,
    "Ar": 15.7596,
    "K": 4.3407,
    "Ca": 6.1132,
    "Sc": 6.5615,
    "Ti": 6.8281,
    "V": 6.7462,
    "Cr": 6.7665,
    "Mn": 7.4340,
    "Fe": 7.9024,
    "Co": 7.8810,
    "Ni": 7.6398,
    "Cu": 7.7264,
    "Zn": 9.3942,
    "Ga": 5.9993,
    "Ge": 7.8994,
    "As": 9.7886,
    "Se": 9.7524,
    "Br": 11.8138,
    "Kr": 13.9996,
    "Rb": 4.1771,
    "Sr": 5.6949,
    "Y": 6.2173,
    "Zr": 6.6339,
    "Nb": 6.7589,
    "Mo": 7.0924,
    "Tc": 7.28,
    "Ru": 7.3605,
    "Rh": 7.4589,
    "Pd": 8.3369,
    "Ag": 7.5762,
    "Cd": 8.9938,
    "In": 5.7864,
    "Sn": 7.3439,
    "Sb": 8.6084,
    "Te": 9.0096,
    "I": 10.4513,
    "Xe": 12.1298,
    "Cs": 3.8939,
    "Ba": 5.2117,
    "La": 5.5769,
    "Ce": 5.5387,
    "Pr": 5.473,
    "Nd": 5.5250,
    "Pm": 5.582,
    "Sm": 5.6437,
    "Eu": 5.6704,
    "Gd": 6.1498,
    "Tb": 5.8638,
    "Dy": 5.9389,
    "Ho": 6.0215,
    "Er": 6.1077,
    "Tm": 6.1843,
    "Yb": 6.2542,
    "Lu": 5.4259,
    "Hf": 6.8251,
    "Ta": 7.5496,
    "W": 7.8640,
    "Re": 7.8335,
    "Os": 8.4382,
    "Ir": 8.9670,
    "Pt": 8.9587,
    "Au": 9.2255,
    "Hg": 10.4375,
    "Tl": 6.1082,
    "Pb": 7.4167,
    "Bi": 7.2856,
    "Po": 8.417,
    "At": 9.318,
    "Rn": 10.7485,
    "Fr": 4.0727,
    "Ra": 5.2784,
    "Ac": 5.17,
    "Th": 6.3067,
    "Pa": 5.89,
    "U": 6.1941,
    "Np": 6.2657,
    "Pu": 6.0262,
    "Am": 5.9738,
    "Cm": 5.9915,
    "Bk": 6.1979,
    "Cf": 6.2817,
    "Es": 6.3676,
    "Fm": 6.50,
    "Md": 6.58,
    "No": 6.65,
    "Lr": 4.96,
    "Rf": 6.02,
    "Db": 6.8,
    "Sg": 7.8,
    "Bh": 7.7,
    "Hs": 7.6,
    "Mt": 8.7,
    "Ds": 9.6,
    "Rg": 10.6,
    "Cn": 11.97,
    "Nh": 6.9,
    "Fl": 8.63,
    "Mc": 6.0,
    "Lv": 8.0,
    "Ts": 7.7,
    "Og": 8.7,
}

#: Alias retained for v1 compatibility.
IONIZATION_POTENTIALS_eV = IONIZATION_POTENTIALS_EV

#: Dataset target ionization potentials / bandgaps in eV, extending the NIST
#: table with the simulation-specific species used in stored TDSE/haCC tables.
IP_EV: dict[str, float] = {
    **IONIZATION_POTENTIALS_EV,
    "H": 13.6057,
    "He": 24.587,
    "He_Hacc5": 24.59,
    "Ne": 21.564,
    "Kr": 14.0,
    "Xe": 12.13,
    "Ar": 15.7596,
    "H2_Hacc5": 15.439,
    "CO_Hacc5": 14.3,
    "N2_Hacc5": 14.531,
    "Rb": 4.1771,
    "Cs": 3.8939,
    "Fr": 4.0727,
    "K": 4.3407,
    "SiO2": 8.96,
}

#: Static dipole polarizabilities in atomic units for common targets.
ALPHA_POL: dict[str, float] = {
    "H": 4.51,
    "He": 1.38,
    "Ne": 2.66,
    "Kr": 16.8,
    "Xe": 27.3,
    "Ar": 11.1,
    "He_Hacc5": 1.38,
    "H2_Hacc5": 0.0,
    "CO_Hacc5": 13.08,
    "N2_Hacc5": 11.5,
    "Rb": 320.0,
    "Cs": 401.0,
    "Fr": 318.0,
    "K": 290.0,
    "SiO2": 6.16,
}

_NAME_TO_SYMBOL: dict[str, str] = {
    "hydrogen": "H",
    "helium": "He",
    "lithium": "Li",
    "beryllium": "Be",
    "boron": "B",
    "carbon": "C",
    "nitrogen": "N",
    "oxygen": "O",
    "fluorine": "F",
    "neon": "Ne",
    "sodium": "Na",
    "magnesium": "Mg",
    "aluminium": "Al",
    "aluminum": "Al",
    "silicon": "Si",
    "phosphorus": "P",
    "sulfur": "S",
    "sulphur": "S",
    "chlorine": "Cl",
    "argon": "Ar",
    "potassium": "K",
    "calcium": "Ca",
    "scandium": "Sc",
    "titanium": "Ti",
    "vanadium": "V",
    "chromium": "Cr",
    "manganese": "Mn",
    "iron": "Fe",
    "cobalt": "Co",
    "nickel": "Ni",
    "copper": "Cu",
    "zinc": "Zn",
    "gallium": "Ga",
    "germanium": "Ge",
    "arsenic": "As",
    "selenium": "Se",
    "bromine": "Br",
    "krypton": "Kr",
    "rubidium": "Rb",
    "strontium": "Sr",
    "yttrium": "Y",
    "zirconium": "Zr",
    "niobium": "Nb",
    "molybdenum": "Mo",
    "technetium": "Tc",
    "ruthenium": "Ru",
    "rhodium": "Rh",
    "palladium": "Pd",
    "silver": "Ag",
    "cadmium": "Cd",
    "indium": "In",
    "tin": "Sn",
    "antimony": "Sb",
    "tellurium": "Te",
    "iodine": "I",
    "xenon": "Xe",
    "caesium": "Cs",
    "cesium": "Cs",
    "barium": "Ba",
    "lanthanum": "La",
    "cerium": "Ce",
    "praseodymium": "Pr",
    "neodymium": "Nd",
    "promethium": "Pm",
    "samarium": "Sm",
    "europium": "Eu",
    "gadolinium": "Gd",
    "terbium": "Tb",
    "dysprosium": "Dy",
    "holm": "Ho",
    "holmium": "Ho",
    "erbium": "Er",
    "thulium": "Tm",
    "ytterbium": "Yb",
    "lutetium": "Lu",
    "hafnium": "Hf",
    "tantalum": "Ta",
    "tungsten": "W",
    "rhenium": "Re",
    "osmium": "Os",
    "iridium": "Ir",
    "platinum": "Pt",
    "gold": "Au",
    "mercury": "Hg",
    "thallium": "Tl",
    "lead": "Pb",
    "bismuth": "Bi",
    "polonium": "Po",
    "astatine": "At",
    "radon": "Rn",
    "francium": "Fr",
    "radium": "Ra",
    "actinium": "Ac",
    "thorium": "Th",
    "protactinium": "Pa",
    "uranium": "U",
    "neptunium": "Np",
    "plutonium": "Pu",
    "americium": "Am",
    "curium": "Cm",
    "berkelium": "Bk",
    "californium": "Cf",
    "einsteinium": "Es",
    "fermium": "Fm",
    "mendelevium": "Md",
    "nobelium": "No",
    "lawrencium": "Lr",
    "rutherfordium": "Rf",
    "dubnium": "Db",
    "seaborgium": "Sg",
    "bohrium": "Bh",
    "hassium": "Hs",
    "meitnerium": "Mt",
    "darmstadtium": "Ds",
    "roentgenium": "Rg",
    "copernicium": "Cn",
    "nihonium": "Nh",
    "flerovium": "Fl",
    "moscovium": "Mc",
    "livermorium": "Lv",
    "tennessine": "Ts",
    "oganesson": "Og",
}


def get_ionization_potential(element: str, *, unit: str = "au") -> Optional[float]:
    """Return the first ionization potential (or bandgap ``E_g``) of a target.

    Resolution order:

    1. Published :mod:`~gasfir.parameter_sets` names or aliases (e.g.
       ``"SiO2_Ulmic"``, ``"Diamond_TBmBJ"``, ``"Ar_SAE"``, ``"H_TDSE_diabatic"``),
       returning their exact stored ``E_g``.
    2. NIST periodic-table element symbol (``"Ar"``, ``"He"``) or full English
       name (``"argon"``, ``"helium"``), case-insensitive.
    3. Simulation-specific dataset keys in :data:`IP_EV` (``"H2_Hacc5"``,
       ``"CO_Hacc5"``, ``"N2_Hacc5"``, ``"SiO2"``).

    Args:
        element: Element symbol, element name, or parameter-set / target key.
        unit: ``"au"`` (default, Hartree) or ``"eV"``.

    Returns:
        Ionization potential / bandgap in the requested unit, or ``None`` if
        ``element`` is not recognised.
    """
    if unit not in ("au", "eV"):
        raise ValueError(f"unit must be 'au' or 'eV'; got {unit!r}")

    key = element.strip()
    if not key:
        return None

    from .parameter_sets import PARAMETER_ALIASES, PARAMETER_SETS

    canonical = PARAMETER_ALIASES.get(key, key)
    if canonical in PARAMETER_SETS:
        eg_au = float(PARAMETER_SETS[canonical].E_g)
        return eg_au if unit == "au" else float(AtomicUnits.au_to_eV(eg_au))

    symbol = key.upper() if len(key) == 1 else key.capitalize()
    if symbol in IONIZATION_POTENTIALS_EV:
        ip_ev = IONIZATION_POTENTIALS_EV[symbol]
        return float(AtomicUnits.eV_to_au(ip_ev)) if unit == "au" else ip_ev

    sym = _NAME_TO_SYMBOL.get(key.lower())
    if sym and sym in IONIZATION_POTENTIALS_EV:
        ip_ev = IONIZATION_POTENTIALS_EV[sym]
        return float(AtomicUnits.eV_to_au(ip_ev)) if unit == "au" else ip_ev

    if key in IP_EV:
        ip_ev = IP_EV[key]
        return float(AtomicUnits.eV_to_au(ip_ev)) if unit == "au" else ip_ev

    return None


def get_polarizability(target: str) -> Optional[float]:
    """Return the static dipole polarizability (a.u.) for ``target``, if known."""
    key = target.strip()
    if key in ALPHA_POL:
        return ALPHA_POL[key]
    symbol = key.upper() if len(key) == 1 else key.capitalize()
    if symbol in ALPHA_POL:
        return ALPHA_POL[symbol]
    sym = _NAME_TO_SYMBOL.get(key.lower())
    if sym and sym in ALPHA_POL:
        return ALPHA_POL[sym]
    return None


def list_elements() -> list[str]:
    """Return all 118 element symbols in atomic-number order."""
    return list(IONIZATION_POTENTIALS_EV.keys())
