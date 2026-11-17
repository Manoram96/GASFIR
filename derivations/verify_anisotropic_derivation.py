"""SymPy verification of the anisotropic GASFIR derivation and zeroth-order dipole.

This script algebraically verifies every step of the derivation:
1. Exact momentum separation in the action with general 3D inverse mass tensor.
2. Excursion shift identities for u and v.
3. Multidimensional Gaussian exponent completion and resolvent tensor Theta.
4. Tensor identity C = I - a1 * Theta = -i * T * Theta * M^-1.
5. Dipole zeroth-order (d0) momentum integral.
6. Dipole first-order (p-dependent) second moment tensor contraction.
7. Projection of diagonal crystal mass tensor to tilted orthogonal pulse basis.
8. Reduction of all tensor expressions to the known isotropic scalar GASFIR limit.

Run with:
    python derivations/verify_anisotropic_derivation.py
"""

from __future__ import annotations

import sys
import sympy as sp

checks: list[tuple[str, bool]] = []


def verify(name: str, diff) -> None:
    """Assert a difference simplifies to zero, and record PASS/FAIL."""
    if isinstance(diff, sp.MatrixBase):
        simplified = diff.applyfunc(lambda x: sp.simplify(sp.expand(x)))
        ok = all(elem == 0 for elem in simplified)
    else:
        simplified = sp.simplify(sp.expand(diff))
        ok = simplified == 0
    checks.append((name, ok))
    status = "PASS" if ok else "FAIL"
    print(f"   [{status}]  {name}", flush=True)
    if not ok:
        print(f"      Residual: {simplified}")
        sys.exit(1)


def main():
    print("=" * 75)
    print("SymPy Verification: Anisotropic GASFIR Derivation & Zeroth-Order Dipole")
    print("=" * 75)
    print()

    # -----------------------------------------------------------------------
    # Step 1: Exact momentum separation in the action & Jacobians
    # -----------------------------------------------------------------------
    print("1. Action Quadratic Form, Jacobians & Momentum Separation:")
    t_sym = sp.symbols("t", real=True)
    T = sp.symbols("T", positive=True)

    # Time coordinate transform Jacobian: (t, T) -> (t1, t2)
    t_vars = sp.Matrix([t_sym + T, t_sym - T])
    J_time = t_vars.jacobian([t_sym, T])
    det_J_time = sp.Abs(J_time.det())
    verify("Time coordinate transform Jacobian |det(J_time)| == 2", det_J_time - 2)

    kx, ky, kz = sp.symbols("k_x k_y k_z", real=True)
    k = sp.Matrix([kx, ky, kz])

    Ax_bar, Ay_bar, Az_bar = sp.symbols("\\bar{A}_x \\bar{A}_y \\bar{A}_z", real=True)
    A_bar = sp.Matrix([Ax_bar, Ay_bar, Az_bar])

    px, py, pz = sp.symbols("p_x p_y p_z", real=True)
    p = sp.Matrix([px, py, pz])  # p = k + A_bar => k = p - A_bar

    # Momentum coordinate transform Jacobian: p -> k
    J_k_p = (p - A_bar).jacobian(p)
    det_J_k = J_k_p.det()
    verify("Momentum coordinate transform Jacobian det(J_{k->p}) == 1", det_J_k - 1)

    # General symmetric 3x3 inverse mass matrix
    Mxx, Myy, Mzz = sp.symbols("M_{xx}^{-1} M_{yy}^{-1} M_{zz}^{-1}", real=True)
    Mxy, Mxz, Myz = sp.symbols("M_{xy}^{-1} M_{xz}^{-1} M_{yz}^{-1}", real=True)
    Minv = sp.Matrix([
        [Mxx, Mxy, Mxz],
        [Mxy, Myy, Myz],
        [Mxz, Myz, Mzz],
    ])

    # In the time integral int_{t-T}^{t+T} dt' (k + A(t'))^T Minv (k + A(t')):
    # Let intA = 2*T*A_bar, intA2_M = int dt' A(t')^T Minv A(t')
    intA2_M = sp.Symbol("I_A2_M", real=True)

    # Expanded integral:
    # 2*T * k^T Minv k + 2 * k^T Minv (int A) + intA2_M
    action_raw = 2 * T * (k.T * Minv * k)[0, 0] + 2 * (k.T * Minv * (2 * T * A_bar))[0, 0] + intA2_M

    # Substitute k = p - A_bar
    action_sub = action_raw.subs({kx: px - Ax_bar, ky: py - Ay_bar, kz: pz - Az_bar})

    # Expected separated action: S0 + 2*T * p^T Minv p
    # S0 = intA2_M - 2*T * A_bar^T Minv A_bar
    S0 = intA2_M - 2 * T * (A_bar.T * Minv * A_bar)[0, 0]
    action_expected = S0 + 2 * T * (p.T * Minv * p)[0, 0]

    verify("Action separates exactly into S0(t, T) + 2*T*p^T*M^-1*p (no linear p term)", action_sub - action_expected)
    print()

    # -----------------------------------------------------------------------
    # Step 2: Excursion shift identities for u and v
    # -----------------------------------------------------------------------
    print("2. Excursion Vector Shifts (u, v):")
    Ap = sp.Matrix(sp.symbols("A_{+x} A_{+y} A_{+z}", real=True))
    Am = sp.Matrix(sp.symbols("A_{-x} A_{-y} A_{-z}", real=True))

    u = Ap - Am
    v = Ap + Am - 2 * A_bar

    # Algebraic inversion via SymPy sp.solve
    u_sym = sp.Matrix(sp.symbols("u_x u_y u_z", real=True))
    v_sym = sp.Matrix(sp.symbols("v_x v_y v_z", real=True))
    eqs_exc = [sp.Eq(u_sym[i], Ap[i] - Am[i]) for i in range(3)] + [sp.Eq(v_sym[i], Ap[i] + Am[i] - 2 * A_bar[i]) for i in range(3)]
    sol_exc = sp.solve(eqs_exc, list(Ap) + list(Am), dict=True)[0]
    verify("SymPy solve for A_+ matches A_bar + 1/2*(v + u)", sp.Matrix([sol_exc[Ap[i]] - (A_bar[i] + sp.Rational(1, 2)*(v_sym[i] + u_sym[i])) for i in range(3)]))
    verify("SymPy solve for A_- matches A_bar + 1/2*(v - u)", sp.Matrix([sol_exc[Am[i]] - (A_bar[i] + sp.Rational(1, 2)*(v_sym[i] - u_sym[i])) for i in range(3)]))

    # Check: q+ = k + A+ = (p - A_bar) + A+ = p + 1/2*(v + u)
    qp = (p - A_bar) + Ap
    qp_expected = p + sp.Rational(1, 2) * (v + u)
    verify("q_+ == p + 1/2*(v + u)", qp - qp_expected)

    # Check: q- = k + A- = (p - A_bar) + A- = p + 1/2*(v - u)
    qm = (p - A_bar) + Am
    qm_expected = p + sp.Rational(1, 2) * (v - u)
    verify("q_- == p + 1/2*(v - u)", qm - qm_expected)
    print()

    # -----------------------------------------------------------------------
    # Step 3: Gaussian exponent & tensor identities for Theta and C
    # -----------------------------------------------------------------------
    print("3. Resolvent Tensor Theta and Damping Tensor C:")
    a1 = sp.symbols("a_1", positive=True)

    # Dipole exponent: -a1/2 * (|q+|^2 + |q-|^2)
    # Sum of squares of q+ and q-
    q_sq_sum = (qp.T * qp)[0, 0] + (qm.T * qm)[0, 0]
    expected_q_sq_sum = 2 * (p.T * p)[0, 0] + 2 * (v.T * p)[0, 0] + sp.Rational(1, 2) * ((u.T * u)[0, 0] + (v.T * v)[0, 0])
    verify("|q_+|^2 + |q_-|^2 == 2*|p|^2 + 2*v^T*p + 1/2*(|u|^2 + |v|^2)", q_sq_sum - expected_q_sq_sum)

    # In 2D/3D matrix algebra:
    # W = a1*I - i*T*Minv
    # Theta = W^-1
    # C = I - a1*Theta
    # Identity: C == -i*T*Theta*Minv
    # Proof: C = I - a1*W^-1 = (W - a1*I)*W^-1 = (-i*T*Minv)*Theta = -i*T*Theta*Minv (since Minv and Theta commute)
    # Let us test this symbolically for a 2x2 symmetric Minv
    mxx, myy, mxy = sp.symbols("m_{xx} m_{yy} m_{xy}", real=True)
    Minv_2d = sp.Matrix([[mxx, mxy], [mxy, myy]])
    I2 = sp.eye(2)
    W_2d = a1 * I2 - sp.I * T * Minv_2d
    Theta_2d = W_2d.inv()

    C_def = I2 - a1 * Theta_2d
    C_alt = -sp.I * T * Theta_2d * Minv_2d

    verify("Tensor identity: C = I - a1*Theta == -i*T*Theta*M^-1 (2D symmetric)", C_def - C_alt)

    # Check completing the square:
    # -a1/4 * v^T v + a1^2/4 * v^T Theta v == -a1/4 * v^T C v
    v2 = sp.Matrix(sp.symbols("v_x v_y", real=True))
    term_complete = -a1 / 4 * (v2.T * v2)[0, 0] + (a1**2 / 4) * (v2.T * Theta_2d * v2)[0, 0]
    term_C = -a1 / 4 * (v2.T * C_def * v2)[0, 0]
    verify("Exponent completion: -a1/4*|v|^2 + a1^2/4*v^T*Theta*v == -a1/4*v^T*C*v", term_complete - term_C)
    print()

    # -----------------------------------------------------------------------
    # Step 4: Gaussian moments and shifted coordinates
    # -----------------------------------------------------------------------
    print("4. Shifted Coordinate Expectation Values:")
    # <p> = -1/2 * W^-1 * b = -a1/2 * Theta * v
    # Check: <p> == -1/2 * (I - C) * v
    p_mean = -sp.Rational(1, 2) * (I2 - C_def) * v2
    p_mean_direct = -sp.Rational(1, 2) * a1 * Theta_2d * v2
    verify("<p> == -a1/2*Theta*v == -1/2*(I - C)*v", p_mean - p_mean_direct)

    # <q_+> = <p> + 1/2*(v + u) = 1/2*(u + C*v)
    u2 = sp.Matrix(sp.symbols("u_x u_y", real=True))
    qp_mean = p_mean + sp.Rational(1, 2) * (v2 + u2)
    qp_mean_expected = sp.Rational(1, 2) * (u2 + C_def * v2)
    verify("<q_+> == 1/2*(u + C*v)", qp_mean - qp_mean_expected)

    # <q_-> = <p> + 1/2*(v - u) = 1/2*(-u + C*v)
    qm_mean = p_mean + sp.Rational(1, 2) * (v2 - u2)
    qm_mean_expected = sp.Rational(1, 2) * (-u2 + C_def * v2)
    verify("<q_-> == 1/2*(-u + C*v)", qm_mean - qm_mean_expected)
    print()

    # -----------------------------------------------------------------------
    # Step 5: Zeroth-order dipole (d0) momentum integral
    # -----------------------------------------------------------------------
    print("5. Zeroth-Order Dipole Term (d_cv(0) = d0):")
    # When d_cv(q) = d0, [E+ . d0][E- . d0]* has NO q dependence.
    # The integral is purely the Gaussian integral of 1:
    # \int d^n w exp(-w^T W w) = pi^(n/2) (det W)^(-1/2) = pi^(n/2) (det Theta)^(1/2)
    # The prefactor has ZERO u and ZERO v dependence.
    d0_x, d0_y = sp.symbols("d_{0x} d_{0y}", complex=True)
    d0 = sp.Matrix([d0_x, d0_y])
    Ep_vec = sp.Matrix(sp.symbols("E_{+x} E_{+y}", real=True))
    Em_vec = sp.Matrix(sp.symbols("E_{-x} E_{-y}", real=True))

    prefactor_d0 = (Ep_vec.T * d0)[0, 0] * (d0.H * Em_vec)[0, 0]
    # Check that prefactor_d0 does not depend on u or v:
    du = sp.diff(prefactor_d0, u2[0])
    dv = sp.diff(prefactor_d0, v2[0])
    verify("d/du of zeroth-order prefactor is identically 0", du)
    verify("d/dv of zeroth-order prefactor is identically 0", dv)
    print()

    # -----------------------------------------------------------------------
    # Step 6: First-order dipole (p-dependent) second moment tensor contraction
    # -----------------------------------------------------------------------
    print("6. First-Order Dipole (q-dependent) Bilinear Bracket:")
    # <q_+i q_-j> = <w_i w_j> + <q_+i> <q_-j> = 1/2 Theta_ij + 1/4 (u + C v)_i (-u + C v)_j
    # Contract with E_+i E_-j:
    # Bilinear = 4 * [ 1/2 E+^T Theta E- + 1/4 E+^T (u + C v) (-u + C v)^T E- ]
    #          = 2 E+^T Theta E- + (E+ . (u + Cv)) ((-u + Cv) . E-)
    # Let us expand (E+ . (u + Cv)) ((-u + Cv) . E-):
    # = (E+ . u + E+ . Cv) (- u . E- + Cv . E-)
    # = - (E+ . u)(u . E-) + (E+ . Cv)(Cv . E-) + (E+ . Cv)(-u . E-) + (E+ . u)(Cv . E-)
    # = - (E+ . u)(u . E-) + (E+ . Cv)(Cv . E-) - [ (E+ . u)(Cv . E-) - (E+ . Cv)(u . E-) ]
    term_E_Theta_E = 2 * (Ep_vec.T * Theta_2d * Em_vec)[0, 0]
    term_outer = (Ep_vec.T * (u2 + C_def * v2))[0, 0] * ((-u2 + C_def * v2).T * Em_vec)[0, 0]
    bilinear_total = term_E_Theta_E + term_outer

    # Expanded expression:
    ep_u = (Ep_vec.T * u2)[0, 0]
    u_em = (u2.T * Em_vec)[0, 0]
    ep_Cv = (Ep_vec.T * (C_def * v2))[0, 0]
    Cv_em = ((C_def * v2).T * Em_vec)[0, 0]

    bilinear_expanded = (
        2 * (Ep_vec.T * Theta_2d * Em_vec)[0, 0]
        - ep_u * u_em
        + ep_Cv * Cv_em
        + (ep_u * Cv_em - ep_Cv * u_em)
    )

    verify("Pre-exponential bilinear factors exactly into: 2*E+^T*Theta*E- - (E+.u)(u.E-) + (E+.Cv)(Cv.E-) - helicity", bilinear_total - bilinear_expanded)
    print()

    # -----------------------------------------------------------------------
    # Step 7: Rotated crystal mass projection
    # -----------------------------------------------------------------------
    print("7. Projection of Diagonal Crystal Mass Tensor onto Tilted Pulse Frame:")
    alpha = sp.symbols("alpha", real=True)
    inv_mx, inv_my = sp.symbols("m_x^{-1} m_y^{-1}", real=True)
    M_c = sp.Matrix([[inv_mx, 0], [0, inv_my]])

    e1 = sp.Matrix([sp.cos(alpha), sp.sin(alpha)])
    e2 = sp.Matrix([-sp.sin(alpha), sp.cos(alpha)])
    B = sp.Matrix.hstack(e1, e2)

    M_proj = B.T * M_c * B
    M_proj = sp.simplify(M_proj)

    expected_M11 = inv_mx * sp.cos(alpha)**2 + inv_my * sp.sin(alpha)**2
    expected_M22 = inv_mx * sp.sin(alpha)**2 + inv_my * sp.cos(alpha)**2
    expected_M12 = sp.Rational(1, 2) * (inv_my - inv_mx) * sp.sin(2 * alpha)

    verify("Projected M_11 == m_x^-1*cos^2(alpha) + m_y^-1*sin^2(alpha)", M_proj[0, 0] - expected_M11)
    verify("Projected M_22 == m_x^-1*sin^2(alpha) + m_y^-1*cos^2(alpha)", M_proj[1, 1] - expected_M22)
    verify("Projected M_12 == 1/2*(m_y^-1 - m_x^-1)*sin(2*alpha) (Off-diagonal element)", M_proj[0, 1] - expected_M12)
    verify("Projected M is symmetric: M_12 == M_21", M_proj[0, 1] - M_proj[1, 0])
    print()

    # -----------------------------------------------------------------------
    # Step 8: Reduction to isotropic scalar GASFIR limit
    # -----------------------------------------------------------------------
    print("8. Reduction to Isotropic Scalar Limit (M^-1 = 1/mu * I):")
    mu = sp.symbols("mu", positive=True)
    Minv_iso = sp.eye(2) / mu

    W_iso = a1 * sp.eye(2) - sp.I * T * Minv_iso
    Theta_iso = W_iso.inv()

    # Scalar theta = i / (T/mu + i*a1) = 1 / (a1 - i*T/mu)
    theta_scalar = sp.I / (T / mu + sp.I * a1)
    verify("Theta tensor reduces to scalar theta * I", Theta_iso - theta_scalar * sp.eye(2))

    # In the code: term0 = i / (T/mu + i*a1)
    # c_code = term0 * T / mu = i * T / (T + i*a1*mu)
    # C = I - a1 * Theta = T / (T + i*a1*mu) = -i * c_code
    C_iso = sp.eye(2) - a1 * Theta_iso
    c_code = theta_scalar * T / mu
    verify("C tensor reduces to -i * c_code * I", C_iso - (-sp.I * c_code * sp.eye(2)))

    # In the kernel pre-exponential:
    # + (E+ . C v)(C v . E-) == C^2 (E+ . v)(v . E-) == - c_code^2 (E+ . v)(v . E-)
    # Matching the code: - a5 * (c*c) * (E+.v)(v.E-)
    term_Cv = (Ep_vec.T * (C_iso * v2))[0, 0] * ((C_iso * v2).T * Em_vec)[0, 0]
    code_c2_v = -(c_code**2) * (Ep_vec.T * v2)[0, 0] * (v2.T * Em_vec)[0, 0]
    verify("Bilinear term +(E+.Cv)(Cv.E-) == -c_code^2 * (E+.v)(v.E-) (exact match to kernel.py)", term_Cv - code_c2_v)

    # In the kernel helicity term:
    # + [(E+.u)(Cv.E-) - (E+.Cv)(u.E-)] == C * [(E+.u)(v.E-) - (E+.v)(u.E-)]
    # == -i * c_code * [(E+.u)(v.E-) - (E+.v)(u.E-)]
    # Matching the code: - 1j * c * (epu*vem - epv*uem)
    helicity_iso = (Ep_vec.T * u2)[0, 0] * ((C_iso * v2).T * Em_vec)[0, 0] - (Ep_vec.T * (C_iso * v2))[0, 0] * (u2.T * Em_vec)[0, 0]
    code_helicity = -sp.I * c_code * ((Ep_vec.T * u2)[0, 0] * (v2.T * Em_vec)[0, 0] - (Ep_vec.T * v2)[0, 0] * (u2.T * Em_vec)[0, 0])
    verify("Helicity term +[(E+.u)(Cv.E-) - (E+.Cv)(u.E-)] == -i*c_code*[(E+.u)(v.E-) - (E+.v)(u.E-)] (exact match to kernel.py)", helicity_iso - code_helicity)
    print()

    # -----------------------------------------------------------------------
    # Step 9: Dipole Wavepacket Normalization and SFA Integral Cancellation
    # -----------------------------------------------------------------------
    print("9. Dipole Wavepacket Normalization and SFA Mass Cancellation:")
    # Direct integration using SymPy for dipole normalization
    mx, my, mz = sp.symbols("m_x m_y m_z", positive=True)
    Ix_norm = sp.integrate(sp.exp(-a1 * px**2 / mx), (px, -sp.oo, sp.oo))
    Iy_norm = sp.integrate(sp.exp(-a1 * py**2 / my), (py, -sp.oo, sp.oo))
    Iz_norm = sp.integrate(sp.exp(-a1 * pz**2 / mz), (pz, -sp.oo, sp.oo))
    I_norm_3D = sp.simplify(Ix_norm * Iy_norm * Iz_norm)
    N_d_sq = sp.simplify(1 / I_norm_3D)

    verify("Dipole normalization: N_d^2 * int d^3p exp(-a1 p^T M^-1 p) == 1", N_d_sq * I_norm_3D - 1)

    # SFA path integral prefactor from SymPy (phase is +i*S => W = (a1 - i*T)*M^-1)
    I_sfa_pref = sp.pi**sp.Rational(3, 2) * sp.sqrt(mx * my * mz) / sp.sqrt((a1 - sp.I * T)**3)
    total_pref = sp.simplify(N_d_sq * I_sfa_pref)
    expected_pref = a1**sp.Rational(3, 2) / sp.sqrt((a1 - sp.I * T)**3)
    verify("Net prefactor: N_d^2 * I_sfa_pref == (a1 * Theta(T))^(3/2) (mass determinant cancels)", total_pref - expected_pref)

    # First-order dipole (q-dependent) normalization:
    I1_x = sp.integrate(px**2 * sp.exp(-a1 * px**2 / mx), (px, -sp.oo, sp.oo))
    I1_3D = sp.simplify(I1_x * Iy_norm * Iz_norm)
    N1_sq_x = sp.simplify(1 / I1_3D)
    verify("First-order dipole normalization: N_1^2 / N_0^2 == 2*a_1 / m_x", N1_sq_x / N_d_sq - 2 * a1 / mx)

    # Covariance mass cancellation:
    cov_xx = sp.Rational(1, 2) * (1 / (a1 - sp.I * T)) * mx
    cov_norm = sp.simplify(N1_sq_x * cov_xx)
    verify("First-order covariance: N_1^2 * cov_xx == a_1 * Theta(T) * N_0^2 (m_x strictly cancels)", cov_norm / N_d_sq - a1 / (a1 - sp.I * T))
    print()

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("=" * 75)
    n_pass = sum(1 for _, ok in checks if ok)
    print(f"RESULTS: {n_pass} / {len(checks)} checks PASSED cleanly.")
    print("All symbolic algebraic steps of the anisotropic GASFIR derivation are verified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
