r"""SymPy derivation: monochromatic GASFIR in Keldysh-comparable form.

Run:  python derivations/keldysh_comparison.py

Field
-----
    E(t) = E0 cos(omega t + cep),    A(t) = -(E0/omega) sin(omega t + cep)

``E0`` is always the **peak** field.  The crest -- where Keldysh's exponent is
defined -- sits at ``theta = omega t + cep = 0``, which is *not* ``t = 0``
unless ``cep = 0``.  Everything below is written in ``theta``, so the phase
never gets silently assumed away.

Result
------
The GASFIR saddle condition at the crest generalises Keldysh's by exactly one
dimensionless parameter,

    sinh^2(s) + beta*sinh(2s) = gamma^2,      s = omega*tau,  beta = a1*a2*omega

and the exponent is  -(2 Ip/omega) * f  with

    f(gamma, beta) = s + s/(2 gamma^2) - sinh(2s)/(4 gamma^2)
                       - beta*sinh^2(s)/gamma^2.

beta = 0 gives Keldysh identically.
"""

import sympy as sp


def banner(s):
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


T, tau, s, w, E0, A0, Ip, gamma, beta = sp.symbols(
    "T tau s omega E_0 A_0 I_p gamma beta", positive=True
)
a1, a2, a4, a6, a0 = sp.symbols("a_1 a_2 a_4 a_6 a_0", real=True)
theta = sp.symbols("theta", real=True)  # omega*t + cep

# ---------------------------------------------------------------------------
banner("1.  Field moments at a general phase theta = omega*t + cep")

u = -2 * A0 * sp.cos(theta) * sp.sin(w * T)
Abar = -A0 * sp.sin(theta) * sp.sin(w * T) / (w * T)
v = -2 * A0 * sp.sin(theta) * (sp.cos(w * T) - sp.sin(w * T) / (w * T))
A2bar = A0**2 * (
    sp.Rational(1, 2) - sp.cos(2 * theta) * sp.sin(2 * w * T) / (4 * w * T)
)

xi1 = sp.simplify(u**2 / 4)
xi2 = sp.simplify(v**2 / 4)

print("xi1(theta) =", xi1)
print("xi2(theta) =", xi2)
print("\nAt the crest, theta = 0:")
print("   xi1 =", sp.simplify(xi1.subs(theta, 0)))
print("   xi2 =", sp.simplify(xi2.subs(theta, 0)))
print("   Abar =", sp.simplify(Abar.subs(theta, 0)))
print(
    "\n   xi2 and Abar both carry sin(theta), so BOTH vanish at the crest.\n"
    "   => a3 has NO effect on the Keldysh-comparable exponent.  It acts only\n"
    "      away from the field maximum, i.e. on the cycle-averaged rate."
)

# ---------------------------------------------------------------------------
banner("2.  Saddle equation at the crest")

phi = sp.I * (T * (2 * Ip + A2bar.subs(theta, 0))) - a1 * a2 * xi1.subs(theta, 0)
phi = sp.simplify(phi)
print("phi(T) =", phi)

dphi = sp.simplify(sp.diff(phi, T))
saddle = sp.simplify(sp.expand_trig(sp.expand(-sp.I * dphi.subs(T, sp.I * tau))))
saddle = sp.simplify(saddle.subs(tau, s / w))
saddle = sp.simplify(saddle.subs(A0, sp.sqrt(2 * Ip) / gamma))
saddle = sp.simplify(saddle.subs(a1 * a2, beta / w) / (2 * Ip / gamma**2))
target = sp.sinh(s) ** 2 + beta * sp.sinh(2 * s) - gamma**2
print("\nsaddle residual - (sinh^2 s + beta sinh 2s - gamma^2) =")
print("   ", sp.simplify(sp.expand(sp.simplify(saddle + target).rewrite(sp.exp))))
print("\n=>  sinh^2(s) + beta*sinh(2s) = gamma^2     [Keldysh: beta=0 -> sinh s = gamma]")

# ---------------------------------------------------------------------------
banner("3.  The exponent, f(gamma, beta)")

phi_s = sp.simplify(sp.expand_trig(sp.simplify(phi.subs(T, sp.I * tau))))
phi_s = sp.simplify(phi_s.subs(tau, s / w))
f_expr = sp.simplify(-phi_s / (2 * Ip / w))
f_expr = sp.simplify(f_expr.subs(A0, sp.sqrt(2 * Ip) / gamma))
f_expr = sp.simplify(f_expr.subs(a1 * a2, beta / w))
f_expr = sp.simplify(f_expr.rewrite(sp.sinh))

f_closed = (
    s + s / (2 * gamma**2) - sp.sinh(2 * s) / (4 * gamma**2)
    - beta * sp.sinh(s) ** 2 / gamma**2
)
print("f_GASFIR =", sp.simplify(f_expr))
print("\ncheck against the compact form:")
print("   f - [s + s/(2g^2) - sinh(2s)/(4g^2) - beta sinh^2(s)/g^2] =",
      sp.simplify(sp.expand((f_expr - f_closed).rewrite(sp.exp))))

# ---------------------------------------------------------------------------
banner("4.  beta = 0 must be Keldysh, exactly")

f_keldysh = (1 + 1 / (2 * gamma**2)) * sp.asinh(gamma) - sp.sqrt(1 + gamma**2) / (
    2 * gamma
)
# at beta = 0 the saddle is s = asinh(gamma); use exp(asinh g) = g + sqrt(1+g^2)
f0 = f_closed.subs(beta, 0).subs(s, sp.asinh(gamma))
f0 = f0.rewrite(sp.exp).subs(sp.exp(sp.asinh(gamma)), gamma + sp.sqrt(1 + gamma**2))
f0 = sp.simplify(sp.radsimp(sp.expand(f0)))
print("f_GASFIR(gamma, 0) =", f0)
print("f_Keldysh(gamma)   =", sp.simplify(f_keldysh))
diff = sp.simplify(sp.expand(sp.radsimp(f0 - f_keldysh)))
print("\ndifference =", diff)
print("=> IDENTICAL" if diff == 0 else "=> MISMATCH -- investigate")

# ---------------------------------------------------------------------------
banner("5.  What beta actually adds (envelope theorem)")

print(
    """f is stationary in s at the saddle, so d f/d beta = partial f/partial beta.
   df/dbeta      = -sinh^2(s)/gamma^2            = -1        at beta=0
   ds/dbeta      = -1                             (from the saddle equation)
   d2f/dbeta^2   = sinh(2 s0)/gamma^2             = 2 sqrt(1+gamma^2)/gamma
"""
)
s0 = sp.asinh(gamma)
d1 = sp.simplify((-sp.sinh(s) ** 2 / gamma**2).subs(s, s0))
d2 = sp.simplify((sp.sinh(2 * s) / gamma**2).subs(s, s0))
print("   verified:  df/dbeta =", d1, "   d2f/dbeta^2 =", sp.simplify(d2))
print(
    f"""
   =>  f(gamma, beta) = f_Keldysh(gamma) - beta + beta^2*sqrt(1+gamma^2)/gamma + O(beta^3)

   Exponent = -(2 Ip/omega) f, so:

     O(beta)   : +(2 Ip/omega)*beta = +2 Ip a1 a2
                 field- and frequency-INDEPENDENT  ->  exactly degenerate with
                 a0.  The leading effect of a1*a2 is pure normalisation.

     O(beta^2) : -(2 Ip/omega) beta^2 sqrt(1+gamma^2)/gamma
                 -> in the tunnelling limit (gamma -> 0, sqrt -> 1, 1/gamma =
                    E0/(omega kappa)):   -kappa a1^2 a2^2 E0
                 LINEAR IN E0  ->  this is the Tong-Lin form.
"""
)

# ---------------------------------------------------------------------------
banner("6.  Correspondence with Tong-Lin")

kappa = sp.Symbol("kappa", positive=True)
print(
    """Tong-Lin:   rate = ADK * exp(-alpha F / (kappa^3 Ip)),  Ip = kappa^2/2
            exponent correction = -2 alpha E0 / kappa^5

GASFIR O(beta^2):  -kappa a1^2 a2^2 E0

Matching:   kappa a1^2 a2^2 = 2 alpha / kappa^5
            alpha_eff = a1^2 a2^2 kappa^6 / 2
"""
)
for name, Ip_v, a1_v, a2_v, w_v, alpha_TL in [
    ("Ar (800nm)", 0.5791543, 4.4, 2.8, 0.056954, 9.0),
    ("H  (800nm)", 0.5, 3.5, 2.0357894, 0.056954, 6.0),
    ("He (800nm)", 0.9036654, 2.0, 3.26, 0.056954, 7.0),
]:
    k = sp.sqrt(2 * sp.Float(Ip_v))
    a_eff = float(a1_v**2 * a2_v**2 * k**6 / 2)
    b = a1_v * a2_v * w_v
    print(
        f"   {name}:  beta = a1 a2 omega = {b:6.3f}   "
        f"alpha_eff = {a_eff:9.1f}   alpha_TongLin = {alpha_TL:4.1f}"
    )
print(
    """
   The FORM matches Tong-Lin (a linear-in-F correction to the exponent) but the
   magnitude does not -- and it should not be expected to, because beta ~ 0.5-0.7
   for these fitted parameters, so the O(beta^2) truncation is not valid.  GASFIR
   is not operating as a perturbation of Keldysh; it is in a genuinely mixed
   regime where beta is the same order as gamma.
"""
)

# ---------------------------------------------------------------------------
banner("7.  The pre-exponential: the ADK / PPT Coulomb slot")

print(
    """At the crest T_s = i s/omega, so term0 = i/(T + i a1) = 1/(tau + a1) is REAL.

   E(t+T) E(t-T) = E0^2 cosh^2(s)          -> E0^2      as s -> 0
   A0^2 sinh^2(s) = 2 Ip                    (field independent at the saddle)
   (tau + a1)^-(3/2+a4) -> (E0/kappa)^(3/2+a4)   for tau >> a1

   prefactor ~ E0^(2 + 3/2 + a4) = E0^(7/2 + a4)

ADK Coulomb prefactor:  (2 kappa^3/F)^(2 n* - |m| - 1),   n* = Z/kappa
   prefactor ~ E0^-(2 n* - |m| - 1)

Matching the field power:
   7/2 + a4 = -(2 n* - |m| - 1)   =>   a4 = |m| - 2 n* - 5/2
"""
)
for label, Ip_v, Z, mm in [
    ("H  ", 0.5, 1, 0),
    ("Ar ", 0.5791543, 1, 0),
    ("He ", 0.9036654, 1, 0),
]:
    ns = float(Z / sp.sqrt(2 * sp.Float(Ip_v)))
    print(
        f"   {label} Ip={Ip_v:<10.6f} n*={ns:.4f}  ->  a4 for ADK-like scaling "
        f"= {mm - 2*ns - 2.5:+.4f}   (fitted a4 is typically 0 or -0.5)"
    )
print(
    """
   The fitted a4 values (0, -0.5) are nowhere near the ADK-matching values
   (~ -4.4 to -4.9), which is the quantitative statement of "GASFIR has no
   Coulomb tail": its pre-exponential field scaling is not ADK's.

   PPT generalises ADK's factor to (2 kappa^3/(F sqrt(1+gamma^2)))^(2 n*), i.e.
   the same power but with F -> F sqrt(1+gamma^2).  GASFIR's a4 term carries no
   sqrt(1+gamma^2), so even choosing a4 to match ADK at gamma -> 0 would still
   diverge from PPT at finite gamma.  That is a concrete, testable difference.
"""
)
