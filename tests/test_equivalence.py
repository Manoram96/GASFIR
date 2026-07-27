"""Tiers 1, 3 and 4: numerical equivalence with legacy GASFIR.

Bit-identity is not the target and would be the wrong thing to demand: legacy
runs the kernel under aggressive LLVM fast-math (``reassoc``, ``arcp``, ``nsz``
-- legacy kernels.py:54-62), which licenses reassociation that XLA does not
reproduce.  Measured, that sets a floor around 1e-8 relative.  Each tolerance
below is set from that floor plus the physics, not from whatever happened to
pass.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    GOLDEN_PARAMS,
    GOLDEN_PULSES,
    DIVERGENT_PARAMS,
    ILL_CONDITIONED,
    build_case,
    kernel_params,
)

from gasfir_jax.kernel import kernel_matrices
from gasfir_jax.observables import ionization_probability, ionization_rate, prepare
from gasfir_jax.pulses import precompute_fields

pytestmark = pytest.mark.golden

PULSE_IDS = list(GOLDEN_PULSES)
PARAM_IDS = list(GOLDEN_PARAMS)
CASES = [(p, k) for p in PULSE_IDS for k in PARAM_IDS]


def skip_if_divergent(pname):
    """Golden data is stale for parameter sets we deliberately diverge on."""
    if pname in DIVERGENT_PARAMS:
        pytest.xfail(
            f"{pname}: intentional divergence from legacy's Stark convention "
            "(DIVERGENCES.md section 5); covered by test_stark_consistency.py"
        )


def relerr(got, want) -> float:
    got, want = np.asarray(got), np.asarray(want)
    scale = np.max(np.abs(want))
    if scale == 0.0:
        return float(np.max(np.abs(got)))
    return float(np.max(np.abs(got - want)) / scale)


# ---------------------------------------------------------------------------
# Tier 1 -- fields on the dense grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", PULSE_IDS)
def test_grid_matches_legacy(label, golden_fields):
    """The port must reproduce legacy's index convention exactly."""
    _, grid = build_case(label)
    np.testing.assert_allclose(grid.t_dense, golden_fields[f"{label}/t_dense"])
    np.testing.assert_allclose(grid.t_grid, golden_fields[f"{label}/t_grid"])
    np.testing.assert_allclose(grid.T_grid, golden_fields[f"{label}/T_grid"])


@pytest.mark.parametrize("label", PULSE_IDS)
def test_vector_potential(label, golden_fields):
    """Closed form vs closed form -- machine precision or it is a typo."""
    pulse, grid = build_case(label)
    fields = precompute_fields(pulse, grid)
    assert relerr(fields.A[:, 0], golden_fields[f"{label}/A"]) < 1e-13


@pytest.mark.parametrize("label", PULSE_IDS)
def test_electric_field_from_autodiff(label, golden_fields):
    """``E = -dA/dt`` by ``jacfwd`` vs legacy's hand-differentiated expression.

    Machine precision here is the evidence that deriving E is safe -- the
    hand-applied product rule at legacy pulse.py:350 need not be trusted.
    """
    pulse, grid = build_case(label)
    fields = precompute_fields(pulse, grid)
    assert relerr(fields.E[:, 0], golden_fields[f"{label}/E"]) < 1e-13


@pytest.mark.parametrize("label", PULSE_IDS)
@pytest.mark.parametrize("quantity", ["intA", "intA2", "intE2"])
def test_cumulative_integrals_vs_closed_form(label, quantity, golden_fields):
    """Quadrature vs legacy's analytic ``cos8`` integrals.

    This is the gate that lets ``cosN_envelope_analytical.py`` (1073 LOC of
    pole-ridden closed forms) be deleted: if quadrature reproduces it, the
    removable singularities at ``tau = k*pi/w0`` simply never arise.
    """
    pulse, grid = build_case(label)
    fields = precompute_fields(pulse, grid)
    got = {
        "intA": fields.intA[:, 0],
        "intA2": fields.intAA[:, 0, 0],
        "intE2": fields.intEE[:, 0, 0],
    }[quantity]
    assert relerr(got, golden_fields[f"{label}/{quantity}"]) < 1e-10


@pytest.mark.parametrize("label", ["w800_i1e14_cep0_fw1", "w400_i1e14_cep0_fw2"])
def test_quadrature_converges_at_fourth_order(label, golden_fields):
    """Refinement must actually buy accuracy, at the advertised rate."""
    pulse, grid = build_case(label)
    ref = golden_fields[f"{label}/intA"]
    errs = [
        relerr(precompute_fields(pulse, grid, refine=r).intA[:, 0], ref)
        for r in (1, 2, 4)
    ]
    assert errs[0] > errs[1] > errs[2]
    order = np.log2(errs[0] / errs[1])
    assert order > 3.5, f"convergence order {order:.2f}, expected ~4"


# ---------------------------------------------------------------------------
# Tier 3 -- kernel matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label,pname", CASES)
def test_kernel_matrices(label, pname, golden_kernels):
    skip_if_divergent(pname)
    pulse, grid = build_case(label)
    pdict, m_eff, alpha_pol = GOLDEN_PARAMS[pname]
    fields = prepare(pulse, grid, m_eff=m_eff, alpha_pol=alpha_pol)
    f0, phase0 = kernel_matrices(fields, grid, kernel_params(pdict))

    key = f"{label}/{pname}"
    assert relerr(f0, golden_kernels[f"{key}/f0"]) < 1e-8
    assert relerr(phase0, golden_kernels[f"{key}/phase0"]) < 1e-8


# ---------------------------------------------------------------------------
# Tier 4 -- observables
# ---------------------------------------------------------------------------


def cancellation_factor(fields, grid, params) -> float:
    """How many orders the T-integrand exceeds its own integral.

    ``max|f0| * exp(max Re phase0) / max|rate|``.  Any per-element difference
    between two implementations is amplified by roughly this factor in the
    result, so it -- not a flat constant -- is what sets an honest tolerance.
    """
    f0, phase0 = kernel_matrices(fields, grid, params)
    rate = ionization_rate(fields, grid, params)
    peak = float(np.max(np.abs(f0)) * np.exp(np.max(np.asarray(phase0).real)))
    return peak / max(float(np.max(np.abs(np.asarray(rate)))), 1e-300)


# Legacy's own error floor.  Its analytic cos8 integrals are compiled with the
# *unrestricted* `fastmath=True` (legacy cosN_envelope_analytical.py:7), and
# measured against scipy.quad they carry ~7e-12 absolute error where this port
# carries ~1e-13 (see test_quadrature_beats_legacy_closed_form).  That
# difference enters the kernel as a phase error and is then amplified by the
# cancellation factor.
LEGACY_PHASE_FLOOR = 3e-12


def equivalence_tol(fields, grid, params, floor=1e-8) -> float:
    return max(floor, LEGACY_PHASE_FLOOR * cancellation_factor(fields, grid, params))


@pytest.mark.parametrize("label,pname", CASES)
def test_ionization_rate(label, pname, golden_rates):
    skip_if_divergent(pname)
    if (label, pname) in ILL_CONDITIONED:
        pytest.skip("ill-conditioned: ~14 orders of cancellation, both sides noise")
    pulse, grid = build_case(label)
    pdict, m_eff, alpha_pol = GOLDEN_PARAMS[pname]
    fields = prepare(pulse, grid, m_eff=m_eff, alpha_pol=alpha_pol)
    params = kernel_params(pdict)
    rate = ionization_rate(fields, grid, params)
    assert relerr(rate, golden_rates[f"{label}/{pname}"]) < equivalence_tol(
        fields, grid, params
    )


@pytest.mark.parametrize("label,pname", CASES)
def test_ionization_probability(label, pname, golden_probabilities):
    skip_if_divergent(pname)
    if (label, pname) in ILL_CONDITIONED:
        pytest.skip("ill-conditioned: ~14 orders of cancellation, both sides noise")
    pulse, grid = build_case(label)
    pdict, m_eff, alpha_pol = GOLDEN_PARAMS[pname]
    fields = prepare(pulse, grid, m_eff=m_eff, alpha_pol=alpha_pol)
    params = kernel_params(pdict)
    got = float(ionization_probability(fields, grid, params))
    want = float(golden_probabilities[f"{label}/{pname}"])
    assert abs(got - want) <= equivalence_tol(fields, grid, params) * abs(want)


@pytest.mark.parametrize("label", ["w800_i1e14_cep0_fw1", "w2000_i1e14_cep0_fw1"])
def test_quadrature_beats_legacy_closed_form(label, golden_fields):
    """Adjudicate the residual disagreement against an independent reference.

    Where this port and legacy differ on ``int A^2 dt``, one of them is wrong.
    ``scipy.quad`` (adaptive Gauss-Kronrod) is independent of both and settles
    it: the quadrature route is the *more* accurate of the two, because
    legacy's closed form is evaluated under unrestricted fast-math.

    This is the test that justifies deleting the closed forms outright.
    """
    quad = pytest.importorskip("scipy.integrate").quad

    pulse, grid = build_case(label)
    A0 = float(pulse.A0[0])
    w0, tau, cep = float(pulse.w0), float(pulse.tau), float(pulse.cep)

    def A_sq(t):
        if abs(t) > tau:
            return 0.0
        return (A0 * np.cos(0.5 * np.pi * t / tau) ** 8 * np.sin(w0 * t - cep)) ** 2

    t_dense = np.asarray(grid.t_dense)
    mine = np.asarray(precompute_fields(pulse, grid, refine=16).intAA[:, 0, 0])
    legacy = golden_fields[f"{label}/intA2"]

    mine_err, legacy_err = [], []
    for k in [len(t_dense) // 2, int(len(t_dense) * 0.75), len(t_dense) - 1]:
        exact, _ = quad(
            A_sq, t_dense[0], t_dense[k], limit=800, epsabs=1e-15, epsrel=1e-14
        )
        mine_err.append(abs(mine[k] - exact))
        legacy_err.append(abs(legacy[k] - exact))

    assert max(mine_err) < max(legacy_err), (
        f"quadrature ({max(mine_err):.2e}) is no longer more accurate than the "
        f"legacy closed form ({max(legacy_err):.2e})"
    )
    assert max(mine_err) < 1e-11


def test_ill_conditioned_case_is_genuinely_ill_conditioned():
    """Justify the skip above rather than taking it on trust.

    If a future change makes this case well-conditioned, the skip is stale and
    this test says so.
    """
    label, pname = next(iter(ILL_CONDITIONED))
    pulse, grid = build_case(label)
    pdict, m_eff, alpha_pol = GOLDEN_PARAMS[pname]
    fields = prepare(pulse, grid, m_eff=m_eff, alpha_pol=alpha_pol)
    f0, phase0 = kernel_matrices(fields, grid, kernel_params(pdict))
    rate = np.asarray(ionization_rate(fields, grid, kernel_params(pdict)))

    peak = float(np.max(np.abs(f0)) * np.exp(np.max(phase0.real)))
    cancellation = peak / max(float(np.max(np.abs(rate))), 1e-300)
    assert cancellation > 1e10, (
        f"only {cancellation:.1e} of cancellation -- this case may no longer "
        "be ill-conditioned, so the skip in ILL_CONDITIONED should be revisited"
    )
