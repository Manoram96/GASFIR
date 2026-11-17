r"""Putting ``a0`` in units that mean the same thing for an atom and a solid.

``a0`` is a pure multiplicative prefactor on the observable, so it carries
whatever units the data's ``Y`` carries.  For atoms that is an ionization
probability **per atom**.  For TDDFT solids it is ``n_e`` **per cell** -- and
SALMON reports ``n_e`` for whichever cell was specified, so running the same
material in a supercell multiplies ``a0`` by the number of repetitions.  Two
fits of one material can then disagree by an integer factor that is not physics.

The canonical form here is therefore **per atom**, everywhere: ``a0`` in the
kernel, in a fit and in the parameter store is per atom, and so is the ``Y``
a fit is given.  For a solid the user converts first -- ``n_e`` per cell
divided by the atoms in that cell, or ``n_e`` per volume times the volume per
atom -- with :func:`convert_units`.  The :class:`Cell` is stored alongside the
data and the result so that conversion can be made, and undone, reliably; the
fit itself never rescales ``a0``.

.. math::
    a_0^{\mathrm{atom}} = \frac{a_0^{\mathrm{cell}}}{N_{\mathrm{atoms}}}
                        = \rho_{a_0}\,\Omega_{\mathrm{WS}},
    \qquad
    \Omega_{\mathrm{WS}} = \frac{V_{\mathrm{cell}}}{N_{\mathrm{atoms}}},

with :math:`\Omega_\mathrm{WS}` the Wigner-Seitz volume per atom.
:math:`a_0^{\mathrm{cell}}` and :math:`N_{\mathrm{atoms}}` both scale in
proportion to the supercell, so their ratio does not; :math:`\rho_{a_0}` and
:math:`\Omega_\mathrm{WS}` are each independent of it.

Why per atom rather than per volume or per electron
---------------------------------------------------
Measured over the published parameter sets in :mod:`gasfir.parameter_sets`:
the ten atoms and three of the four solids (``Si_TBmBJ`` is discussed below):

==========================  =====================  ========
normalization               range                  spread
==========================  =====================  ========
per bohr\ :sup:`3`          0.019 -- 14.4          744x
per valence electron        0.117 -- 6.52          56x
**per atom**                **0.82 -- 16.4**       **20x**
==========================  =====================  ========

Per volume is supercell-invariant but is not the same *kind* of quantity as an
atomic ``a0``, so no bound can serve both.  Per atom is invariant, is
dimensionally identical to the atomic value, and is empirically the tightest,
so :data:`A0_PER_ATOM_BOUNDS` can be one default for every medium.

.. warning::
    ``Si_TBmBJ`` does not follow this.  The stored entry is 3379 per atom, and
    its v1 retrieval result (``a0 = 15353.94`` per cell) is 1919 per atom,
    against 1.6--13.4 for the other three solids.  It is two to three orders
    out under *every* normalization, so it is not a unit error in the stored
    value; either its ``Y`` column means something different or the material
    is genuinely extreme.  Treat the stored ``Si_TBmBJ`` entry as unverified.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "HARTREE_EV",
    "BOHR_PER_ANGSTROM",
    "GAP_WINDOW_EV",
    "A0_PER_ATOM_BOUNDS",
    "REFERENCE_CELLS",
    "Cell",
    "CellRequiredError",
    "A0_UNITS",
    "BOHR_CM",
    "convert_units",
    "gap_bounds",
]

HARTREE_EV = 27.211386245988
BOHR_PER_ANGSTROM = 1.8897261246257702

#: Half-width of the ``E_g`` search window for a solid, in eV.
#:
#: The direct gap at :math:`\Gamma` is normally known, at least from the band
#: structure the TDDFT run used, so ``E_g`` does not need a multiplicative range like ``[E_g/5, 5 E_g]``.  Three
#: eV is wide enough to absorb the usual disagreement between an experimental
#: gap and whatever the exchange-correlation functional produced, and narrow
#: enough to keep the global search out of regions the band structure excludes.
GAP_WINDOW_EV = 3.0

#: Default ``(min, max)`` for ``a0`` **per atom**.
#:
#: Everything published except Si sits in 0.82--16.4 (see the table above).
#: The upper end is high enough to include Si TBmBJ: the v1 Si sets, at 1919
#: and 3379 per atom, fit its 101 points at red-chi2 15 and 7, while a cold
#: start capped at 100 per atom pinned a0 at the cap (red-chi2 40).
A0_PER_ATOM_BOUNDS: Tuple[float, float] = (0.1, 1e4)

#: Experimental cells, for the consistency check in :meth:`Cell.validate`.
#: ``(lattice constants in angstrom, atoms per cell, description)``.  These are
#: *experimental* values and exist only to flag a suspicious input -- the cell a
#: fit must use is the one the simulation used.
REFERENCE_CELLS: Dict[str, Tuple[Tuple[float, ...], int, str]] = {
    "Si": ((5.431,), 8, "diamond cubic, conventional cell"),
    "Diamond": ((3.567,), 8, "diamond cubic, conventional cell"),
    "SiO2": ((4.913, 4.913 * 3**0.5, 5.405), 18, "alpha-quartz, orthorhombic"),
}


class CellRequiredError(ValueError):
    """Raised when a solid retrieval is set up without a :class:`Cell`.

    Deliberately not a warning with a fallback.  A missing cell cannot be
    guessed, and a wrong one does not fail loudly -- it rescales the published
    a0 by an integer and everything downstream still looks reasonable.
    """


@dataclass(frozen=True)
class Cell:
    """The simulation cell a solid's data was produced in.

    **Required for any solid**, as metadata: it is what turns the simulation's
    ``n_e`` per cell (or per volume) into the per-atom ``Y`` a fit is given,
    and what turns the per-atom ``a0`` back into other units afterwards -- see
    :func:`convert_units`.  The fit does not use it; storing it with the data
    and the result is what keeps those conversions reliable.  The retrieval
    refuses to run without one rather than guessing, because a wrong cell does
    not fail, it silently rescales every converted number.

    Give the cell **the simulation ran at**.  A relaxed DFT geometry is
    routinely a per cent or two off the experimental lattice constant, and that
    is expected; what corrupts the result is normalising simulated ``Y`` by an
    experimental cell.  :meth:`validate` flags a large discrepancy but cannot
    tell the two apart.

    Attributes:
        lattice_constants_au: One edge (cubic) or three (bohr).
        n_atoms: Atoms in that cell, counting the whole cell including any
            supercell repetition.
        angles_deg: Cell angles; the default is a box.
        name: Material key for :data:`REFERENCE_CELLS`, enabling
            :meth:`validate`.
        source: Free text recorded with the parameters, e.g.
            ``"SALMON relaxed, TBmBJ"``.  Not interpreted.
    """

    lattice_constants_au: Tuple[float, ...]
    n_atoms: int
    angles_deg: Tuple[float, float, float] = (90.0, 90.0, 90.0)
    name: Optional[str] = None
    source: str = ""

    def __post_init__(self) -> None:
        edges = tuple(float(e) for e in self.lattice_constants_au)
        if len(edges) not in (1, 3):
            raise ValueError(
                f"lattice_constants_au needs 1 edge (cubic) or 3, got {len(edges)}"
            )
        if any(e <= 0 for e in edges):
            raise ValueError(f"lattice constants must be positive, got {edges}")
        if self.n_atoms < 1:
            raise ValueError(f"n_atoms must be >= 1, got {self.n_atoms}")
        if any(not (0.0 < a < 180.0) for a in self.angles_deg):
            raise ValueError(f"angles_deg must be in (0, 180), got {self.angles_deg}")
        object.__setattr__(self, "lattice_constants_au", edges)

    # --- constructors ----------------------------------------------------

    @classmethod
    def cubic(cls, lattice_constant_au: float, n_atoms: int, **kw) -> "Cell":
        """A cubic cell of edge ``lattice_constant_au`` bohr."""
        return cls((float(lattice_constant_au),), int(n_atoms), **kw)

    @classmethod
    def orthorhombic(cls, edges_au, n_atoms: int, **kw) -> "Cell":
        """A box cell; ``edges_au`` are its three edges in bohr.

        The SALMON alpha-quartz cell is 9.285 x 16.082 x 10.214 bohr, which no
        single lattice constant can express -- which is why this takes edges
        rather than one number.
        """
        return cls(tuple(float(e) for e in edges_au), int(n_atoms), **kw)

    @classmethod
    def from_volume(cls, volume_au3: float, n_atoms: int, **kw) -> "Cell":
        """When only the volume is known, as an equivalent cube."""
        if not (volume_au3 > 0):
            raise ValueError(f"volume_au3 must be positive, got {volume_au3}")
        return cls((float(volume_au3) ** (1 / 3),), int(n_atoms), **kw)

    @classmethod
    def atomic(cls) -> "Cell":
        """The trivial cell: one atom, so per-atom and as-fitted coincide."""
        return cls((1.0,), 1, name="atom", source="atomic target, no cell")

    # --- derived ---------------------------------------------------------

    @property
    def volume_au3(self) -> float:
        """Cell volume in bohr^3, by the general triclinic formula."""
        e = self.lattice_constants_au
        a, b, c = (e * 3) if len(e) == 1 else e
        al, be, ga = (math.radians(x) for x in self.angles_deg)
        ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
        det = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
        return a * b * c * math.sqrt(max(det, 0.0))

    @property
    def omega_ws(self) -> float:
        """Wigner-Seitz volume per atom, bohr^3."""
        return self.volume_au3 / self.n_atoms

    @property
    def lattice_matrix(self) -> Tuple[Tuple[float, float, float], ...]:
        r"""The :math:`3 \times 3` lattice matrix :math:`\mathbf{L} = [\mathbf{a}_1 \mid \mathbf{a}_2 \mid \mathbf{a}_3]` in bohr.

        Follows the standard crystallographic Cartesian alignment:
        :math:`\mathbf{a}_1` along :math:`\hat{\mathbf{x}}`, :math:`\mathbf{a}_2`
        in the :math:`xy`-plane, and :math:`\mathbf{a}_3` completing the
        right-handed frame.  A Miller direction :math:`[u, v, w]` maps to the
        real-space Cartesian vector :math:`\mathbf{d} = \mathbf{L}\,(u, v, w)^T`.
        """
        e = self.lattice_constants_au
        a, b, c = (e * 3) if len(e) == 1 else e
        al, be, ga = (math.radians(x) for x in self.angles_deg)
        ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
        sg = math.sin(ga)
        det = max(1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg, 0.0)
        c_y = c * (ca - cb * cg) / sg if abs(sg) > 1e-12 else 0.0
        c_z = c * math.sqrt(det) / sg if abs(sg) > 1e-12 else c
        return (
            (a, b * cg, c * cb),
            (0.0, b * sg, c_y),
            (0.0, 0.0, c_z),
        )

    def direction_to_cartesian(self, uvw) -> Tuple[float, float, float]:
        r"""Map a crystallographic direction :math:`[u, v, w]` to a unit Cartesian vector.

        Args:
            uvw: Sequence of 1, 2, or 3 direction indices (e.g. ``[1, 0, 0]``,
                ``[1, 1, 0]``, or ``[1, 1, 1]``).  1-D or 2-D inputs are padded
                with trailing zeros to length 3 before multiplying by
                :attr:`lattice_matrix`.

        Returns:
            Normalized 3-tuple ``(ex, ey, ez)`` in the crystal Cartesian frame.
        """
        raw = [float(x) for x in uvw]
        if not (1 <= len(raw) <= 3):
            raise ValueError(
                f"direction uvw must have 1, 2, or 3 components; got {len(raw)}"
            )
        while len(raw) < 3:
            raw.append(0.0)
        u, v, w = raw
        L = self.lattice_matrix
        dx = L[0][0] * u + L[0][1] * v + L[0][2] * w
        dy = L[1][0] * u + L[1][1] * v + L[1][2] * w
        dz = L[2][0] * u + L[2][1] * v + L[2][2] * w
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm <= 0.0:
            raise ValueError("crystallographic direction vector must be non-zero")
        return (dx / norm, dy / norm, dz / norm)

    # --- persistence -----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe, for storing beside the fitted parameters."""
        return {
            "lattice_constants_au": list(self.lattice_constants_au),
            "n_atoms": self.n_atoms,
            "angles_deg": list(self.angles_deg),
            "name": self.name,
            "source": self.source,
            # Derived, written out so a stored set is readable without
            # recomputing anything.
            "volume_au3": self.volume_au3,
            "omega_ws_au3": self.omega_ws,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Cell":
        """Inverse of :meth:`to_dict`; derived keys are ignored."""
        return cls(
            tuple(d["lattice_constants_au"]),
            int(d["n_atoms"]),
            tuple(d.get("angles_deg", (90.0, 90.0, 90.0))),
            d.get("name"),
            str(d.get("source", "")),
        )

    def describe(self) -> str:
        """What the cell is, and the per-atom conversion it defines.

        Printed when a crystal retrieval starts, so the run log records which
        cell the per-atom ``Y`` and ``a0`` refer to.
        """
        e = self.lattice_constants_au
        edges = (
            f"{e[0]:.4f} bohr (cubic)"
            if len(e) == 1
            else " x ".join(f"{x:.4f}" for x in e) + " bohr"
        )
        ang = (
            ""
            if tuple(self.angles_deg) == (90.0, 90.0, 90.0)
            else f", angles {tuple(self.angles_deg)}"
        )
        who = f" [{self.source}]" if self.source else ""
        return (
            f"  [cell] {self.name or 'unnamed'}{who}: {edges}{ang}, "
            f"{self.n_atoms} atoms\n"
            f"  [cell] V = {self.volume_au3:.4g} bohr^3, "
            f"Omega_WS = {self.omega_ws:.4g} bohr^3/atom\n"
            f"  [cell] Y and a0 are per atom: n_e per cell / {self.n_atoms}, "
            f"or n_e per bohr^3 x {self.omega_ws:.4g}.\n"
            f"  [cell] Use the cell the simulation ran at; converting with "
            f"another one rescales every number."
        )

    def to_per_atom(self, a0_cell: float) -> float:
        """A per-cell quantity (``n_e`` or ``a0``) -> per atom."""
        return float(a0_cell) / self.n_atoms

    def from_per_atom(self, a0_per_atom: float) -> float:
        """A per-atom quantity (``n_e`` or ``a0``) -> per cell."""
        return float(a0_per_atom) * self.n_atoms

    def density(self, a0_cell: float) -> float:
        """``a0`` per bohr^3.  Reported, never fitted -- see the module docstring."""
        return float(a0_cell) / self.volume_au3

    # --- consistency check -----------------------------------------------

    def validate(self, tol: float = 0.02) -> Optional[str]:
        """Warn if this cell looks unlike the experimental one for ``name``.

        A simulated lattice constant is routinely a per cent or two off the
        experimental value -- a relaxed DFT geometry and a measured one simply
        differ -- and that is fine and expected.  What is not fine is using the
        experimental cell to normalise data the simulation produced at its own
        geometry: ``a0`` per atom scales with ``V_cell``, so the error passes
        silently into the published number.

        This cannot tell the two cases apart.  It only says "these differ by
        more than ``tol``, check which one your ``Y`` was counted over".

        ``tol`` is on the **linear** dimension, not the volume, because that is
        the number anyone comparing cells has in mind: a lattice constant 1%
        large is a volume 3% large, and a tolerance quoted on the volume reads
        as three times stricter than it is.

        Returns:
            The warning message, or ``None`` if there was nothing to say.
        """
        if self.name is None or self.name not in REFERENCE_CELLS:
            return None
        edges_ang, n_ref, desc = REFERENCE_CELLS[self.name]
        v_ref = 1.0
        for e in edges_ang:
            v_ref *= e * BOHR_PER_ANGSTROM
        if len(edges_ang) == 1:  # cubic: the single edge, cubed
            v_ref = (edges_ang[0] * BOHR_PER_ANGSTROM) ** 3
        # Per-atom volumes, so a supercell is not itself flagged; then cube
        # roots, so the comparison is in the units a lattice constant is in.
        ref_omega = v_ref / n_ref
        a_eff, a_ref = self.omega_ws ** (1 / 3), ref_omega ** (1 / 3)
        rel = abs(a_eff - a_ref) / a_ref
        if rel <= tol:
            return None
        msg = (
            f"Cell for {self.name!r} works out to {a_eff:.4g} bohr per atom "
            f"(cube root of {self.omega_ws:.4g} bohr^3/atom), {100 * rel:.1f}% "
            f"from the experimental {a_ref:.4g} ({desc}). A simulated lattice "
            f"constant legitimately differs from the experimental one -- but "
            f"a0 per atom scales with the cell volume, so use the cell the "
            f"simulation actually ran at, not the experimental one."
        )
        return msg

    def warn_if_unexpected(self, tol: float = 0.02) -> None:
        """:meth:`validate`, emitted as a ``UserWarning``."""
        msg = self.validate(tol)
        if msg:
            warnings.warn(msg, UserWarning, stacklevel=2)


#: 1 bohr in cm, for the ``per_cm3`` output unit.
BOHR_CM = 5.29177210903e-9

#: Units an ``n_e`` (or ``a0``) can be expressed in.
#:
#: ``per_atom`` is canonical: it is what is fitted and what the parameter store
#: holds, because it is the only one that does not change when the cell does.
#: The others are output conveniences, reached through the stored
#: :class:`Cell`.
A0_UNITS = ("per_atom", "per_cell", "per_bohr3", "per_cm3")


def convert_units(value, cell: "Cell", frm: str = "per_atom", to: str = "per_cell"):
    """Re-express an ``n_e``-like quantity in another unit, via ``cell``.

    This is the reason the cell is stored with the data and the parameters.
    GASFIR works per atom -- ``Y`` in, ``a0`` out -- so a simulation's ``n_e``
    per cell or per volume is converted *to* per atom before a fit, and the
    result can be converted back for an experiment that counts per cell or a
    plot that wants per cm^3.  ``a0`` converts with the same factors, since
    the model is linear in it.

    Args:
        value: Scalar or array in units ``frm``.
        cell: The cell the parameters were stored with.
        frm: Unit of ``value``; one of :data:`A0_UNITS`.
        to: Unit to return; one of :data:`A0_UNITS`.

    Returns:
        ``value`` in units ``to``, same shape.

    Example:
        >>> from gasfir.normalization import Cell, convert_units
        >>> cell = Cell.orthorhombic((9.2849, 16.0819, 10.2143), 18)
        >>> round(convert_units(60 / 18, cell, "per_atom", "per_cell"), 2)
        60.0
    """
    for name, u in (("frm", frm), ("to", to)):
        if u not in A0_UNITS:
            raise ValueError(f"{name} must be one of {A0_UNITS}, got {u!r}")
    # Everything goes through per_atom, so there is one table of factors
    # rather than sixteen pairwise conversions.
    to_atom = {
        "per_atom": 1.0,
        "per_cell": 1.0 / cell.n_atoms,
        "per_bohr3": cell.volume_au3 / cell.n_atoms,  # density -> per atom
        "per_cm3": (cell.volume_au3 * BOHR_CM**3) / cell.n_atoms,
    }
    return value * to_atom[frm] / to_atom[to]


def gap_bounds(
    e_g_hartree: float, window_ev: float = GAP_WINDOW_EV, floor: float = 1e-3
) -> Tuple[float, float]:
    """``E_g`` search window: the direct gap at :math:`\\Gamma`, plus or minus
    ``window_ev``.

    Clamped to stay positive: a negative gap is not a wider search, it is a
    different physical problem, and the kernel's ``sqrt(2 I_p)`` is complex
    there.

    Args:
        e_g_hartree: The direct gap at Gamma, in Hartree.
        window_ev: Half-width in eV.
        floor: Smallest allowed lower bound, in Hartree.

    Returns:
        ``(min, max)`` in Hartree.
    """
    if not (e_g_hartree > 0):
        raise ValueError(f"E_g must be positive, got {e_g_hartree}")
    half = float(window_ev) / HARTREE_EV
    return (max(floor, float(e_g_hartree) - half), float(e_g_hartree) + half)
