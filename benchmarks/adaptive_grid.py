"""Per-bucket T-grid: base step and coarsening onset both scaled to the pulses.

Two measured scalings drive this (see ``probe_coarsen_onset.py`` and
``probe_base_dT.py``):

* **Onset** -- ``a3`` stops influencing the integrand beyond
  ``T_a3 ~ 0.26 * a1_injection`` (constant to +-3 % over 200-990 nm, and
  independent of a0 and a2).  Coarsening before that biases the fit: at 40 a.u.
  the 400 nm pulse, whose T_a3 is 76.5, pulled ``a3`` to 0.61.  ONSET_FACTOR
  carries margin over the measured 0.26.

* **Base step** -- quadrature error goes as ``dT^2 / lambda``, because
  ``integrate_oscillating`` is exact in *linear* phase and longer wavelengths
  turn the phase faster but more smoothly.  Holding error fixed therefore
  allows ``dT ~ sqrt(lambda)``.  Measured: 200-700 nm need 0.125, 990 nm
  tolerates 0.25.

Both steps must land on a dyadic lattice: every schedule step has to be an
integer multiple of the base (``Grid.__post_init__``), and ``dt`` an integer
multiple of the base, or ``Ti_index`` stops indexing the dense field grid.
"""

from __future__ import annotations

import numpy as np

from gasfir_jax.datasets import pulses_from_table
from gasfir_jax.grids import Grid

#: Margin over the measured T_a3 / a1_injection = 0.26.
ONSET_FACTOR = 0.30

#: Base step is calibrated at this wavelength, then scaled as sqrt(lambda).
REF_WAVEL_NM = 200.0
REF_BASE_DT = 0.125

#: Allowed base steps.  Dyadic so `dt` and every schedule step stay integer
#: multiples of the base.
LADDER = (0.0625, 0.125, 0.25, 0.5)

#: Number of doublings in the schedule.
N_STAGES = 4


def _snap(value, dt):
    """Largest ladder step <= value that also divides ``dt`` exactly."""
    ok = [c for c in LADDER
          if c <= value + 1e-12 and abs(dt / c - round(dt / c)) < 1e-8]
    return max(ok) if ok else LADDER[0]


def base_dT_for(wavel_nm, dt):
    """Base step for a bucket, from the sqrt(lambda) error scaling."""
    want = REF_BASE_DT * np.sqrt(float(wavel_nm) / REF_WAVEL_NM)
    return _snap(want, dt)


def schedule_for(a1_injection, base_dT, n_stages=N_STAGES):
    """Geometric schedule starting past the a3-sensitive region.

    Returns ``((T1, dT1), (T2, dT2), ...)`` doubling both T and dT, which keeps
    the point count per stage constant while the amplitude keeps falling.
    """
    onset = ONSET_FACTOR * float(a1_injection)
    return tuple(
        (onset * 2.0**k, base_dT * 2.0 ** (k + 1)) for k in range(n_stages)
    )


def grid_spec_for_bucket(table, dt, n_pol=1):
    """``(base_dT, schedule, a1_injection)`` for one bucket of rows."""
    pulses = pulses_from_table(table, n_pol=n_pol)
    probe = Grid.covering([p.time_interval() for p in pulses], dt=dt, dT=0.5,
                          n_pol=n_pol)
    base = base_dT_for(float(np.median(table.wavel)), dt)
    return base, schedule_for(probe.a1_injection, base), probe.a1_injection
