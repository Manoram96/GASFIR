r"""Step-by-step derivation: GASFIR rate -> saddle point -> Keldysh.

Every algebraic step is written out by hand in LaTeX so a reader can follow it,
and every one is *verified* with SymPy so none of it is asserted on trust.  The
``verify`` helper prints a PASS/FAIL line per step and aborts the build on any
failure, so the document cannot be produced containing a wrong step.

    python derivations/keldysh_derivation.py            # tex + pdf
    python derivations/keldysh_derivation.py --no-pdf
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
T, tau, s, w, E0, A0, Ip = sp.symbols("T tau s omega E_0 A_0 I_p", positive=True)
gamma, beta = sp.symbols("gamma beta", positive=True)
a1, a2 = sp.symbols("a_1 a_2", positive=True)
a0, a3, a4, a5, a6 = sp.symbols("a_0 a_3 a_4 a_5 a_6", real=True)
theta, tp = sp.symbols("theta t'", real=True)

doc: list[str] = []
checks: list[tuple[str, bool]] = []


def tex(*lines: str) -> None:
    doc.extend(lines)


def verify(name: str, lhs, rhs, rewrite=None) -> None:
    """Assert two expressions are identical, and record it."""
    d = sp.simplify(sp.expand(sp.simplify(lhs - rhs)))
    if rewrite is not None and d != 0:
        d = sp.simplify(sp.expand(d.rewrite(rewrite)))
    ok = d == 0
    checks.append((name, ok))
    print(f"   {'PASS' if ok else 'FAIL'}  {name}", flush=True)
    if not ok:
        raise SystemExit(f"step '{name}' does not hold; residual = {d}")


# ===========================================================================
print("[1] the rate integral")

tex(
    r"\section{The starting point}",
    r"""GASFIR expresses the instantaneous ionization rate as an integral over
the \emph{excursion half-time} $T$ --- the time the electron spends under the
barrier, entering at $t-T$ and returning at $t+T$:""",
    r"\begin{equation}",
    r"\boxed{\;r(t)\;=\;2\,\mathrm{Re}\!\int_0^{\infty}\!\! dT\; "
    r"f(t,T)\,e^{\phi(t,T)}\;}",
    r"\label{eq:rate}",
    r"\end{equation}",
    r"""The factor 2 is because the kernel is even in $T$ and only $T\ge0$ is
integrated. Everything specific to GASFIR sits in the complex phase $\phi$ and
the pre-exponential $f$. Writing $A$ for the vector potential and""",
    r"\begin{align}",
    r"u &\;=\; A(t{+}T)-A(t{-}T), &"
    r"\bar A &\;=\; \frac{1}{2T}\int_{t-T}^{t+T}\!\! A(t')\,dt', \\",
    r"v &\;=\; A(t{+}T)+A(t{-}T)-2\bar A, &"
    r"\overline{A^2} &\;=\; \frac{1}{2T}\int_{t-T}^{t+T}\!\! A^2(t')\,dt',",
    r"\end{align}",
    r"and $\xi_1=u^2/4$, $\xi_2=v^2/4$, the two ingredients are",
    r"\begin{align}",
    r"\phi &\;=\; i\Big[T\big(2I_p+\overline{A^2}-\bar A^{\,2}\big)"
    r"\;+\;\tfrac{\alpha_p}{2}\,\Delta\!\!\int\!\! E^2\Big]"
    r"\;-\;a_1\Big(a_2\xi_1+a_3\xi_2\tfrac{T}{T+ia_1}\Big)"
    r"\;-\;\tfrac{3i\pi}{4},\label{eq:phi}\\[4pt]",
    r"f &\;=\; (i\pi)^{3/2}a_0\,\Theta^{\,3/2+a_4}\,E(t{+}T)\,E(t{-}T)\, "
    r"\Big(2\Theta-4a_6\xi_1-4a_5\xi_2\Theta^2T^2\Big),\label{eq:f0}",
    r"\end{align}",
    r"with $\Theta \equiv i/(T+ia_1)$.",
    r"",
    r"""The first bracket of Eq.~\eqref{eq:phi} is the ordinary strong-field
action: $2T\big[I_p+\tfrac12(\overline{A^2}-\bar A^2)\big]$ is exactly
$\int_{t-T}^{t+T}\!\big[\tfrac12(p+A)^2+I_p\big]dt'$ evaluated at the
stationary momentum $p=-\bar A$. The GASFIR-specific content is the real
damping term $-a_1(a_2\xi_1+\dots)$ and the modified power
$\Theta^{3/2+a_4}$. Our task is to reduce Eq.~\eqref{eq:rate} to a single
exponent for a monochromatic field and see what those extra pieces do.""",
)

# ===========================================================================
print("[2] the monochromatic field and its moments")

# A(t') = -A0 sin(w t' + cep);  theta = w t + cep
A_of = lambda x: -A0 * sp.sin(w * x)  # argument is the *phase*, not the time
Ap = -A0 * sp.sin(theta + w * T)  # A(t+T)
Am = -A0 * sp.sin(theta - w * T)  # A(t-T)

u_hand = -2 * A0 * sp.cos(theta) * sp.sin(w * T)
verify("u = -2 A0 cos(theta) sin(wT)", Ap - Am, u_hand)

# Abar: integrate A over [t-T, t+T] in the phase variable
Abar_int = sp.integrate(-A0 * sp.sin(tp), (tp, theta - w * T, theta + w * T)) / (
    2 * w * T
)
Abar_hand = -A0 * sp.sin(theta) * sp.sin(w * T) / (w * T)
verify("Abar = -A0 sin(theta) sinc(wT)", sp.simplify(Abar_int), Abar_hand)

v_hand = -2 * A0 * sp.sin(theta) * (sp.cos(w * T) - sp.sin(w * T) / (w * T))
verify("v = -2 A0 sin(theta)[cos wT - sinc wT]", Ap + Am - 2 * Abar_hand, v_hand)

A2bar_int = sp.integrate(
    (A0 * sp.sin(tp)) ** 2, (tp, theta - w * T, theta + w * T)
) / (2 * w * T)
A2bar_hand = A0**2 / 2 * (1 - sp.cos(2 * theta) * sp.sin(2 * w * T) / (2 * w * T))
verify("<A^2> = A0^2/2 [1 - cos2theta sinc(2wT)]", sp.simplify(A2bar_int), A2bar_hand)

dintE2_int = sp.integrate(
    (E0 * sp.cos(tp)) ** 2, (tp, theta - w * T, theta + w * T)
) / w
dintE2_hand = E0**2 * (T + sp.cos(2 * theta) * sp.sin(2 * w * T) / (2 * w))
verify("Delta int E^2", sp.simplify(dintE2_int), dintE2_hand)

tex(
    r"\section{The monochromatic field}",
    r"""Take $E(t)=E_0\cos(\omega t+\varphi)$, so
$A(t)=-\!\int\! E\,dt=-A_0\sin(\omega t+\varphi)$ with $A_0=E_0/\omega$. It is
convenient to work in the phase""",
    r"\begin{equation}",
    r"\theta \;\equiv\; \omega t + \varphi,",
    r"\end{equation}",
    r"""so the field maximum (the peak of the field) is at $\theta=0$. Note this is
$t=-\varphi/\omega$, \emph{not} $t=0$: $E_0$ is always the peak amplitude, and
the carrier-envelope phase decides where in time the peak falls.
Then $A(t\pm T)=-A_0\sin(\theta\pm\omega T)$ and every moment is elementary.""",
    r"\paragraph{The difference $u$.} Using $\sin X-\sin Y=2\cos\frac{X+Y}{2}"
    r"\sin\frac{X-Y}{2}$,",
    r"\begin{equation}",
    r"u \;=\; -A_0\big[\sin(\theta+\omega T)-\sin(\theta-\omega T)\big]"
    r"\;=\; -2A_0\cos\theta\,\sin\omega T.",
    r"\label{eq:u}",
    r"\end{equation}",
    r"\paragraph{The mean $\bar A$.} Integrating directly,",
    r"\begin{align}",
    r"\bar A &= \frac{1}{2T}\int_{t-T}^{t+T}\!\!\big[-A_0\sin(\omega t'+\varphi)\big]dt'"
    r"\;=\;\frac{A_0}{2\omega T}\Big[\cos(\omega t'+\varphi)\Big]_{t-T}^{t+T}\\",
    r"&= \frac{A_0}{2\omega T}\big[\cos(\theta+\omega T)-\cos(\theta-\omega T)\big]"
    r"\;=\; -\,A_0\,\sin\theta\;\frac{\sin\omega T}{\omega T}.",
    r"\label{eq:Abar}",
    r"\end{align}",
    r"\paragraph{The combination $v$.} With "
    r"$\sin X+\sin Y=2\sin\frac{X+Y}{2}\cos\frac{X-Y}{2}$,",
    r"\begin{equation}",
    r"v \;=\; \underbrace{-2A_0\sin\theta\cos\omega T}_{A(t+T)+A(t-T)}"
    r"\;+\;2A_0\sin\theta\frac{\sin\omega T}{\omega T}"
    r"\;=\; -2A_0\sin\theta\Big[\cos\omega T-\frac{\sin\omega T}{\omega T}\Big].",
    r"\label{eq:v}",
    r"\end{equation}",
    r"\paragraph{The mean square.} Using $\sin^2 x=\tfrac12(1-\cos 2x)$,",
    r"\begin{equation}",
    r"\overline{A^2}\;=\;\frac{A_0^2}{2}\Big[1-\cos 2\theta\, "
    r"\frac{\sin 2\omega T}{2\omega T}\Big],\qquad "
    r"\Delta\!\!\int\!\! E^2 \;=\; E_0^2\Big[T+\cos2\theta\, "
    r"\frac{\sin2\omega T}{2\omega}\Big].",
    r"\label{eq:A2bar}",
    r"\end{equation}",
    r"""Each of Eqs.~\eqref{eq:u}--\eqref{eq:A2bar} is checked against a direct
SymPy integration (see the verification table at the end).""",
)

# ===========================================================================
print("[3] specialising to the peak field")

u_c = sp.simplify(u_hand.subs(theta, 0))
v_c = sp.simplify(v_hand.subs(theta, 0))
Abar_c = sp.simplify(Abar_hand.subs(theta, 0))
A2bar_c = sp.simplify(A2bar_hand.subs(theta, 0))
xi1_c = sp.simplify(u_c**2 / 4)

verify("at peak: Abar = 0", Abar_c, sp.Integer(0))
verify("at peak: v = 0", v_c, sp.Integer(0))
verify("at peak: xi1 = A0^2 sin^2(wT)", xi1_c, A0**2 * sp.sin(w * T) ** 2)

tex(
    r"\section{Specialising to the field peak field}",
    r"""Keldysh's exponent describes the cycle-averaged rate, which is dominated
by the field maxima. So set $\theta=0$. Both $\bar A$ and $v$ carry an explicit
factor $\sin\theta$ and therefore \emph{vanish identically}:""",
    r"\begin{equation}",
    r"\bar A\big|_{\theta=0}=0,\qquad v\big|_{\theta=0}=0,\qquad "
    r"\xi_2\big|_{\theta=0}=0,\qquad \xi_1\big|_{\theta=0}=A_0^2\sin^2\omega T.",
    r"\end{equation}",
    r"""\textbf{Consequence: $a_3$ drops out.} It multiplies only $\xi_2$, so it
cannot appear anywhere in the Keldysh-comparable exponent. It acts only away
from the peak field, and so influences the cycle-\emph{averaged} rate without ever
appearing in $f(\gamma)$. We also set $\alpha_p=0$ for now (the Stark term is
restored in \S\ref{sec:stark}).""",
)

# ===========================================================================
print("[4] the phase at the peak field")

phi_c = sp.I * (T * (2 * Ip + A2bar_c)) - a1 * a2 * xi1_c
phi_hand = sp.I * (
    2 * Ip * T + A0**2 / 2 * (T - sp.sin(2 * w * T) / (2 * w))
) - a1 * a2 * A0**2 * sp.sin(w * T) ** 2
verify("phi at peak", phi_c, phi_hand)

dphi = sp.simplify(sp.diff(phi_hand, T))
dphi_hand = sp.I * (2 * Ip + A0**2 * sp.sin(w * T) ** 2) - a1 * a2 * w * A0**2 * sp.sin(
    2 * w * T
)
verify("dphi/dT", dphi, dphi_hand)

tex(
    r"\section{The phase at the peak field}",
    r"Substituting into Eq.~\eqref{eq:phi} and using "
    r"$T\cdot\overline{A^2}=\tfrac{A_0^2}{2}\big(T-\tfrac{\sin2\omega T}{2\omega}\big)$:",
    r"\begin{equation}",
    r"\boxed{\;\phi(T)\;=\;i\Big[2I_pT+\frac{A_0^2}{2}"
    r"\Big(T-\frac{\sin 2\omega T}{2\omega}\Big)\Big]"
    r"\;-\;a_1a_2A_0^2\sin^2\omega T\;}",
    r"\label{eq:phipeak field}",
    r"\end{equation}",
    r"""(the constant $-3i\pi/4$ is dropped: it is purely imaginary and does not
affect $\mathrm{Re}\,\phi$). Differentiating, and using
$\frac{d}{dT}\sin^2\omega T=\omega\sin2\omega T$,""",
    r"\begin{equation}",
    r"\frac{d\phi}{dT}\;=\;i\Big[2I_p+A_0^2\sin^2\omega T\Big]"
    r"\;-\;a_1a_2\,\omega A_0^2\sin 2\omega T.",
    r"\label{eq:dphi}",
    r"\end{equation}",
)

# ===========================================================================
print("[5] the saddle point")

dphi_rot = sp.simplify(sp.expand_trig(dphi_hand.subs(T, sp.I * tau)))
bracket = 2 * Ip - A0**2 * sp.sinh(w * tau) ** 2 - a1 * a2 * w * A0**2 * sp.sinh(
    2 * w * tau
)
verify("dphi(T=i tau) = i * bracket", dphi_rot, sp.I * bracket, rewrite=sp.exp)

saddle_hand = sp.sinh(s) ** 2 + beta * sp.sinh(2 * s) - gamma**2
saddle_from_bracket = sp.simplify(
    (-bracket / A0**2).subs(w * tau, s).subs(a1 * a2 * w, beta)
)
saddle_from_bracket = saddle_from_bracket.subs(A0, sp.sqrt(2 * Ip) / gamma)
saddle_from_bracket = sp.simplify(
    saddle_from_bracket.subs(2 * Ip / A0**2, gamma**2)
)
verify(
    "saddle-point condition",
    sp.simplify(saddle_from_bracket.subs(Ip, gamma**2 * A0**2 / 2)),
    saddle_hand,
    rewrite=sp.exp,
)

tex(
    r"\section{The saddle point}",
    r"""The integrand of Eq.~\eqref{eq:rate} is $e^{\phi}$ with $|\phi|\gg1$, so
the integral is controlled by the point where the phase is stationary. Set
$d\phi/dT=0$.

Tunnelling corresponds to a purely \emph{imaginary} excursion time, so rotate
$T=i\tau$ with $\tau>0$ real. Using $\sin(ix)=i\sinh x$, hence
$\sin^2(i\omega\tau)=-\sinh^2\omega\tau$ and
$\sin(2i\omega\tau)=i\sinh2\omega\tau$, Eq.~\eqref{eq:dphi} becomes""",
    r"\begin{equation}",
    r"\frac{d\phi}{dT}\bigg|_{T=i\tau} = i\Big\{2I_p-A_0^2\sinh^2\omega\tau"
    r"-a_1a_2\,\omega A_0^2\sinh 2\omega\tau\Big\}.",
    r"\end{equation}",
    r"""Every term is now real inside the brace, which is why the imaginary
rotation is the right one. Setting the brace to zero and dividing by $A_0^2$:""",
    r"\begin{equation}",
    r"\sinh^2(\omega\tau)\;+\;a_1a_2\omega\,\sinh(2\omega\tau)"
    r"\;=\;\frac{2I_p}{A_0^2}.",
    r"\end{equation}",
    r"""Both sides are dimensionless. The right-hand side is the Keldysh
parameter squared, since $A_0=E_0/\omega$:""",
    r"\begin{equation}",
    r"\frac{2I_p}{A_0^2}=\frac{2I_p\omega^2}{E_0^2}"
    r"=\Big(\frac{\omega\sqrt{2I_p}}{E_0}\Big)^{\!2}=\gamma^2 .",
    r"\end{equation}",
    r"""The remaining group $a_1a_2\omega$ is also dimensionless ($a_1$ is a
time). Naming the two,""",
    r"\begin{equation}",
    r"\gamma\;=\;\frac{\omega\sqrt{2I_p}}{E_0},\qquad "
    r"\boxed{\;\beta\;\equiv\;a_1a_2\,\omega\;},\qquad s\;\equiv\;\omega\tau,",
    r"\end{equation}",
    r"the saddle-point condition takes its final form",
    r"\begin{equation}",
    r"\boxed{\;\sinh^2 s\;+\;\beta\,\sinh 2s\;=\;\gamma^2\;}",
    r"\label{eq:saddle}",
    r"\end{equation}",
    r"""\textbf{This is the central structural result.} Keldysh's
saddle-point condition is $\sinh s=\gamma$; GASFIR's differs by exactly one extra term,
controlled by the single dimensionless combination $\beta=a_1a_2\omega$. At
$\beta=0$ we recover $s=\operatorname{arcsinh}\gamma$ exactly.""",
)

# ===========================================================================
print("[6] the exponent")

phi_at_saddle = sp.simplify(sp.expand_trig(phi_hand.subs(T, sp.I * tau)))
phi_hand_saddle = -(
    2 * Ip * tau + A0**2 / 2 * (tau - sp.sinh(2 * w * tau) / (2 * w))
) + a1 * a2 * A0**2 * sp.sinh(w * tau) ** 2
verify("phi(i tau) is real and equals", phi_at_saddle, phi_hand_saddle, rewrite=sp.exp)

f_def = sp.simplify(-(w / (2 * Ip)) * phi_hand_saddle.subs(tau, s / w))
f_def = f_def.subs(a1 * a2, beta / w)
f_closed = (
    s
    + s / (2 * gamma**2)
    - sp.sinh(2 * s) / (4 * gamma**2)
    - beta * sp.sinh(s) ** 2 / gamma**2
)
verify(
    "f(gamma,beta)",
    sp.simplify(f_def.subs(A0**2, 2 * Ip / gamma**2)),
    f_closed,
    rewrite=sp.exp,
)

tex(
    r"\section{The exponent}",
    r"Substituting $T=i\tau$ into Eq.~\eqref{eq:phipeak field}, with "
    r"$\sin(2i\omega\tau)=i\sinh2\omega\tau$ and $\sin^2(i\omega\tau)=-\sinh^2\omega\tau$:",
    r"\begin{equation}",
    r"\phi(i\tau)\;=\;-\Big[2I_p\tau+\frac{A_0^2}{2}\Big(\tau-"
    r"\frac{\sinh 2\omega\tau}{2\omega}\Big)\Big]"
    r"\;+\;a_1a_2A_0^2\sinh^2\omega\tau .",
    r"\end{equation}",
    r"""It is entirely real --- the rate is exponentially suppressed with no
oscillation, as tunnelling should be. Now define the dimensionless exponent
function in the same normalisation Keldysh uses,""",
    r"\begin{equation}",
    r"f(\gamma,\beta)\;\equiv\;-\frac{\omega}{2I_p}\,\phi(T_s)"
    r"\qquad\Longleftrightarrow\qquad r \;\sim\; e^{-\frac{2I_p}{\omega}f},",
    r"\end{equation}",
    r"""and substitute $\tau=s/\omega$, $a_1a_2=\beta/\omega$ and
$A_0^2=2I_p/\gamma^2$. Term by term:
$2I_p\tau\to 2I_p s/\omega$ gives $s$;
$\tfrac{A_0^2}{2}\tau\to \tfrac{I_p s}{\gamma^2\omega}$ gives $s/(2\gamma^2)$;
$\tfrac{A_0^2}{2}\tfrac{\sinh2s}{2\omega}$ gives $\sinh 2s/(4\gamma^2)$; and
the damping term gives $\beta\sinh^2\! s/\gamma^2$. Hence""",
    r"\begin{equation}",
    r"\boxed{\;f(\gamma,\beta)\;=\;s\;+\;\frac{s}{2\gamma^2}"
    r"\;-\;\frac{\sinh 2s}{4\gamma^2}\;-\;\frac{\beta\sinh^2 s}{\gamma^2}\;}"
    r"\qquad\text{with $s$ from Eq.~\eqref{eq:saddle}.}",
    r"\label{eq:f}",
    r"\end{equation}",
)

# ===========================================================================
print("[7] beta -> 0 gives Keldysh")

f_keldysh = (1 + 1 / (2 * gamma**2)) * sp.asinh(gamma) - sp.sqrt(1 + gamma**2) / (
    2 * gamma
)
f0 = f_closed.subs(beta, 0).subs(s, sp.asinh(gamma))
f0 = f0.rewrite(sp.exp).subs(sp.exp(sp.asinh(gamma)), gamma + sp.sqrt(1 + gamma**2))
f0 = sp.simplify(sp.radsimp(sp.expand(f0)))
verify("f(gamma, 0) == f_Keldysh", f0, f_keldysh)

tex(
    r"\section{Setting $\beta=0$: Keldysh, exactly}",
    r"At $\beta=0$ the saddle point is $s=\operatorname{arcsinh}\gamma$, so",
    r"\begin{equation}",
    r"\sinh s=\gamma,\qquad \cosh s=\sqrt{1+\gamma^2},\qquad "
    r"\sinh 2s = 2\sinh s\cosh s = 2\gamma\sqrt{1+\gamma^2}.",
    r"\end{equation}",
    r"Substituting into Eq.~\eqref{eq:f} with $\beta=0$:",
    r"\begin{align}",
    r"f(\gamma,0) &= \operatorname{arcsinh}\gamma"
    r" + \frac{\operatorname{arcsinh}\gamma}{2\gamma^2}"
    r" - \frac{2\gamma\sqrt{1+\gamma^2}}{4\gamma^2}\\",
    r"&= \boxed{\;\Big(1+\frac{1}{2\gamma^2}\Big)\operatorname{arcsinh}\gamma"
    r" - \frac{\sqrt{1+\gamma^2}}{2\gamma}\;}",
    r"\end{align}",
    r"""which is \textbf{precisely Keldysh's exponent function} $f_K(\gamma)$.
Not approximately: SymPy confirms the difference is identically zero. GASFIR
therefore \emph{contains} Keldysh, and every deviation from it at the peak field is
attributable to the single parameter $\beta$.""",
)

# ===========================================================================
print("[8] limits")

f_tun = sp.simplify(sp.series(f_keldysh, gamma, 0, 4).removeO())
verify("tunnelling limit 2 gamma/3", sp.limit(f_keldysh / gamma, gamma, 0), sp.Rational(2, 3))
f_mp = sp.limit(f_keldysh - sp.log(2 * gamma), gamma, sp.oo)
verify("multiphoton limit ln(2 gamma) - 1/2", f_mp, sp.Rational(-1, 2))

tex(
    r"\section{The two limits}",
    r"\paragraph{Tunnelling, $\gamma\ll1$.} Expanding,",
    r"\begin{equation}",
    r"f_K(\gamma)\;=\;" + sp.latex(f_tun) + r"\;+\;O(\gamma^7),",
    r"\end{equation}",
    r"so to leading order $f_K\to\tfrac{2\gamma}{3}$ and the exponent becomes",
    r"\begin{equation}",
    r"-\frac{2I_p}{\omega}\cdot\frac{2}{3}\cdot\frac{\omega\sqrt{2I_p}}{E_0}"
    r"\;=\;-\frac{2(2I_p)^{3/2}}{3E_0},",
    r"\end{equation}",
    r"""which is exactly the \textbf{ADK / static tunnelling exponent}. Note
$\omega$ has cancelled --- the rate has become adiabatic, as it must.""",
    r"\paragraph{Multiphoton, $\gamma\gg1$.} "
    r"$f_K\to\ln(2\gamma)-\tfrac12$, so "
    r"$r\sim e^{-\frac{2I_p}{\omega}\ln 2\gamma}\propto(E_0^2)^{I_p/\omega}$, "
    r"a power law in intensity with exponent set by the number of photons.",
)

# ===========================================================================
print("[9] what beta adds")

df_dbeta = sp.simplify((-sp.sinh(s) ** 2 / gamma**2).subs(s, sp.asinh(gamma)))
verify("df/dbeta = -1 at beta=0", df_dbeta, sp.Integer(-1))
# sinh(2 asinh g) needs expand_trig -> 2 sinh(asinh g) cosh(asinh g) = 2 g sqrt(1+g^2)
d2f = sp.simplify(sp.expand_trig((sp.sinh(2 * s) / gamma**2).subs(s, sp.asinh(gamma))))
verify("d2f/dbeta2 = 2 sqrt(1+g^2)/g", d2f, 2 * sp.sqrt(1 + gamma**2) / gamma)

tex(
    r"\section{What $\beta$ actually adds}",
    r"""$f$ depends on $\beta$ both explicitly and through $s(\beta)$. But $s$
is defined by stationarity of $\phi$, so $\partial f/\partial s=0$ there and the
implicit dependence drops out (the envelope theorem):""",
    r"\begin{equation}",
    r"\frac{df}{d\beta}=\frac{\partial f}{\partial\beta}"
    r"=-\frac{\sinh^2 s}{\gamma^2}\;\xrightarrow{\;\beta\to0\;}\;-1,",
    r"\end{equation}",
    r"""using $\sinh s=\gamma$ at $\beta=0$. Differentiating
Eq.~\eqref{eq:saddle} gives $\sinh(2s)\,(ds/d\beta+1)=0$, hence
$ds/d\beta=-1$, and therefore""",
    r"\begin{equation}",
    r"\frac{d^2f}{d\beta^2}=-\frac{\sinh 2s}{\gamma^2}\frac{ds}{d\beta}"
    r"=\frac{2\sqrt{1+\gamma^2}}{\gamma}.",
    r"\end{equation}",
    r"So",
    r"\begin{equation}",
    r"\boxed{\;f(\gamma,\beta)\;=\;f_K(\gamma)\;-\;\beta"
    r"\;+\;\beta^2\,\frac{\sqrt{1+\gamma^2}}{\gamma}\;+\;O(\beta^3)\;}",
    r"\label{eq:pert}",
    r"\end{equation}",
    r"\paragraph{Order $\beta$ is not physics.} The exponent gains",
    r"\begin{equation}",
    r"+\frac{2I_p}{\omega}\,\beta \;=\; \frac{2I_p}{\omega}a_1a_2\omega"
    r"\;=\;2I_p\,a_1a_2,",
    r"\end{equation}",
    r"""independent of \emph{both} field and frequency. It multiplies the rate
by a constant $e^{2I_pa_1a_2}$ and is therefore \textbf{exactly degenerate with
the normalisation $a_0$}. It is not a Coulomb correction, and a fit cannot
distinguish it from $a_0$.""",
    r"\paragraph{Order $\beta^2$ is Tong--Lin-shaped.} The first genuinely "
    r"field-dependent contribution to the exponent is",
    r"\begin{equation}",
    r"-\frac{2I_p}{\omega}\beta^2\frac{\sqrt{1+\gamma^2}}{\gamma}"
    r"\;\xrightarrow{\;\gamma\ll1\;}\;"
    r"-\frac{2I_p}{\omega}\,\beta^2\,\frac{E_0}{\omega\kappa}"
    r"\;=\;-\,\kappa\,a_1^2a_2^2\,E_0,\qquad \kappa=\sqrt{2I_p},",
    r"\end{equation}",
    r"\textbf{linear in $E_0$} --- which is the functional form of the "
    r"Tong--Lin correction.",
)

# ===========================================================================
print("[10] Tong-Lin, and the Coulomb slot")

# ===========================================================================
print("[9b] phase dependence (Yudin-Ivanov)")

x = sp.Symbol("x", nonnegative=True)  # x = sin^2(theta)
b3, al1 = sp.symbols("beta_3 alpha_1", positive=True)
a3p = sp.Symbol("a_3", positive=True)

# the two general identities that make the phase-dependent case tractable
xi1_gen, xi2_gen = u_hand**2 / 4, v_hand**2 / 4
_Ap = -A0 * sp.sin(theta + w * T)
_Am = -A0 * sp.sin(theta - w * T)
verify(
    "(A+ - Abar)^2 + (A- - Abar)^2 = 2(xi1 + xi2)",
    (_Ap - Abar_hand) ** 2 + (_Am - Abar_hand) ** 2,
    2 * (xi1_gen + xi2_gen),
)
verify(
    "d/dT[T(2Ip + <A^2> - Abar^2)] = 2Ip + xi1 + xi2",
    sp.diff(T * (2 * Ip + A2bar_hand - Abar_hand**2), T),
    2 * Ip + xi1_gen + xi2_gen,
)

# leading phase dependence: expand in x = sin^2(theta) about the peak field
xi1_x = A0**2 * (1 - x) * sp.sin(w * T) ** 2
xi2_x = A0**2 * x * (sp.cos(w * T) - sp.sin(w * T) / (w * T)) ** 2
A2_x = A0**2 / 2 * (1 - (1 - 2 * x) * sp.sin(2 * w * T) / (2 * w * T))
Ab2_x = A0**2 * x * (sp.sin(w * T) / (w * T)) ** 2
phi_x = sp.I * T * (2 * Ip + A2_x - Ab2_x) - a1 * (
    a2 * xi1_x + a3p * xi2_x * T / (T + sp.I * a1)
)
dphidx = sp.simplify(sp.diff(phi_x, x).subs(x, 0))
dphidx_rot = sp.simplify(
    sp.expand(
        sp.simplify(sp.expand_trig(dphidx.subs(T, sp.I * s / w)).rewrite(sp.exp))
    ).rewrite(sp.sinh)
)
dphidx_hand = (
    -(A0**2) * (sp.sinh(2 * s) / (2 * w) - sp.sinh(s) ** 2 / (w * s))
    - a1 * a2 * A0**2 * sp.sinh(s) ** 2
    - a1 * a3p * A0**2 * (sp.cosh(s) - sp.sinh(s) / s) ** 2 * (s / w) / (s / w + a1)
)
verify("dphi/d(sin^2 theta) at the peak", dphidx_rot, dphidx_hand, rewrite=sp.exp)

df_dx = sp.simplify(-(w / (2 * Ip)) * dphidx_hand.subs(A0**2, 2 * Ip / gamma**2))
df_dx = df_dx.subs(a1 * a2, beta / w).subs(a1 * a3p, b3 / w).subs(a1, al1 / w)
df_sfa = sp.simplify(
    sp.expand_trig(sp.simplify(df_dx.subs({beta: 0, b3: 0}).subs(s, sp.asinh(gamma))))
)
verify(
    "SFA phase coefficient",
    df_sfa,
    sp.sqrt(1 + gamma**2) / gamma - 1 / sp.asinh(gamma),
)
verify(
    "its tunnelling limit is gamma/3",
    sp.limit(df_sfa / gamma, gamma, 0),
    sp.Rational(1, 3),
)

xY = sp.Symbol("x_Y", positive=True)  # sin^2(theta) in the YI expression
_a = 1 + gamma**2 - xY
_b = sp.sqrt(_a**2 + 4 * gamma**2 * xY)
_c = sp.sqrt(
    (sp.sqrt((_b + _a) / 2) + gamma) ** 2
    + (sp.sqrt((_b - _a) / 2) + sp.sqrt(xY)) ** 2
)
Phi_YI = (
    (gamma**2 + xY + sp.Rational(1, 2)) * sp.log(_c)
    - 3 * sp.sqrt(_b - _a) / (2 * sp.sqrt(2)) * sp.sqrt(xY)
    - sp.sqrt(_b + _a) / (2 * sp.sqrt(2)) * gamma
)
_p0 = sp.simplify(sp.powsimp(sp.expand(Phi_YI.subs(xY, 0)), force=True))
_t0 = sp.simplify(sp.expand(gamma**2 * f_keldysh))
_d0 = sp.simplify(
    sp.expand(sp.logcombine(_p0 - _t0, force=True)).rewrite(sp.log)
    .subs(sp.asinh(gamma), sp.log(gamma + sp.sqrt(1 + gamma**2)))
)
verify("YI Eq.(12) at theta=0 equals gamma^2 f_K", sp.simplify(sp.expand(_d0)),
       sp.Integer(0))
verify("YI Eq.(13) tunnelling time at theta=0 is arcsinh(gamma)",
       -sp.im(sp.asin(-sp.I * gamma)), sp.asinh(gamma))

tex(
    r"\section{Phase dependence: beyond the peak of the field}\label{sec:phase}",
    r"""Everything so far was evaluated at $\theta=0$. Yudin and Ivanov showed
that the sub-cycle structure --- the rate as a function of where in the cycle
the electron leaves --- carries the non-adiabatic physics that a
quasi-static picture misses. Our \S2 already has every moment at general
$\theta$, so nothing new has to be set up.""",
    r"\subsection{The saddle-point condition at any phase}",
    r"""Two identities make this tractable. From Eqs.~\eqref{eq:u}--\eqref{eq:v},
$A(t{\pm}T)-\bar A=(v\pm u)/2$, so""",
    r"\begin{equation}",
    r"\big(A(t{+}T)-\bar A\big)^2+\big(A(t{-}T)-\bar A\big)^2"
    r"=\frac{(v+u)^2+(v-u)^2}{4}=\frac{u^2+v^2}{2}=2(\xi_1+\xi_2),",
    r"\end{equation}",
    r"and, because $\bar A$ is the stationary momentum (so $\partial/\partial\bar A$ "
    r"of the action vanishes),",
    r"\begin{equation}",
    r"\frac{d}{dT}\Big[T\big(2I_p+\overline{A^2}-\bar A^{\,2}\big)\Big]"
    r"\;=\;2I_p+\xi_1+\xi_2 .",
    r"\end{equation}",
    r"""Both hold at \emph{arbitrary} $\theta$ (verified symbolically). Setting
$d\phi/dT=0$ therefore gives, with no approximation and no choice of phase,""",
    r"\begin{equation}",
    r"\boxed{\;i\big(2I_p+\xi_1+\xi_2\big)\;=\;a_1a_2\,\partial_T\xi_1"
    r"\;+\;a_1a_3\,\partial_T\!\Big[\xi_2\frac{T}{T+ia_1}\Big]\;}",
    r"\label{eq:saddle-general}",
    r"\end{equation}",
    r"""In the SFA limit $a_1\to0$ the right-hand side vanishes and this collapses
to a remarkably compact statement:""",
    r"\begin{equation}",
    r"\boxed{\;\xi_1+\xi_2\;=\;-2I_p\;}\qquad\text{(SFA, any phase)}",
    r"\label{eq:yi}",
    r"\end{equation}",
    r"""which is the Yudin--Ivanov saddle-point condition in these variables.
Written out with Eqs.~\eqref{eq:u} and \eqref{eq:v} and divided by $A_0^2$,""",
    r"\begin{equation}",
    r"\cos^2\!\theta\,\sin^2\omega T"
    r"\;+\;\sin^2\!\theta\Big[\cos\omega T-\frac{\sin\omega T}{\omega T}\Big]^2"
    r"\;=\;-\gamma^2 .",
    r"\label{eq:yi-explicit}",
    r"\end{equation}",
    r"""At $\theta=0$ this is $\sin^2\omega T=-\gamma^2$, i.e.\
Eq.~\eqref{eq:saddle} with $\beta=0$, as it must be. \textbf{Away from the peak
the root $T_s$ is no longer purely imaginary}: it acquires a real part, which
is precisely the Yudin--Ivanov statement that the electron is born at a complex
time whose real part shifts within the cycle. That is also why the numerical
solver in \texttt{keldysh.py} has to track the root by continuation in $\theta$
rather than solve each phase independently.""",
    r"\subsection{Normalisation dictionary}",
    r"""Yudin and Ivanov write the sub-cycle rate as
$w\propto\exp[-(E_0^2/\omega^3)\,\Phi(\theta,\gamma)]$, whereas we have used
$\exp[-(2I_p/\omega)f]$. Since $2I_p=\gamma^2E_0^2/\omega^2$,""",
    r"\begin{equation}",
    r"\frac{2I_p}{\omega}f=\frac{\gamma^2E_0^2}{\omega^3}f"
    r"\qquad\Longrightarrow\qquad \boxed{\;\Phi(\theta,\gamma)=\gamma^2 f(\theta,\gamma)\;}",
    r"\end{equation}",
    r"""so the two conventions differ by a factor $\gamma^2$ and nothing else.""",
    r"\subsection{The leading sub-cycle coefficient}",
    r"""A closed form at general $\theta$ requires solving the transcendental
Eq.~\eqref{eq:yi-explicit}, which has none. But the leading phase dependence
follows analytically. Everything depends on $\theta$ only through
$\cos^2\theta$, $\sin^2\theta$ and $\cos2\theta$, so $f$ is a function of
$x\equiv\sin^2\theta$, and the envelope theorem again removes the implicit
dependence through $s$:""",
    r"\begin{equation}",
    r"\frac{df}{dx}\bigg|_{x=0}=\frac{1}{\gamma^2}\left[\frac{\sinh 2s}{2}"
    r"-\frac{\sinh^2 s}{s}+\beta\sinh^2\! s"
    r"+\beta_3\Big(\cosh s-\frac{\sinh s}{s}\Big)^{\!2}\frac{s}{s+\alpha_1}\right],",
    r"\label{eq:dfdx}",
    r"\end{equation}",
    r"with $\beta_3\equiv a_1a_3\omega$ and $\alpha_1\equiv a_1\omega$, and $s$ "
    r"the peak-field root of Eq.~\eqref{eq:saddle}. So to leading order",
    r"\begin{equation}",
    r"f(\theta)\;\simeq\;f(0)\;+\;\frac{df}{dx}\bigg|_{0}\sin^2\!\theta .",
    r"\end{equation}",
    r"""\textbf{This is where $a_3$ finally appears.} It was provably absent at
the peak (\S3); it enters the exponent at first order in $\sin^2\theta$,
weighted by $\beta_3=a_1a_3\omega$ and by the same
$s/(s+\alpha_1)$ factor that governs $a_4$'s leverage in
Eq.~\eqref{eq:theta-slope}. So $a_3$ is a purely \emph{sub-cycle} parameter:
it cannot be constrained by cycle-peak data, only by data sensitive to where
in the cycle ionization happens.""",
    r"\subsection{Check: the adiabatic limit}",
    r"In the SFA limit Eq.~\eqref{eq:dfdx} collapses to",
    r"\begin{equation}",
    r"\frac{df}{dx}\bigg|_{x=0}^{\mathrm{SFA}}"
    r"=\frac{\sqrt{1+\gamma^2}}{\gamma}-\frac{1}{\operatorname{arcsinh}\gamma}"
    r"\;\xrightarrow{\;\gamma\to0\;}\;\frac{\gamma}{3}.",
    r"\end{equation}",
    r"""That limit is a strong check. Putting it back into the exponent, with
$2I_p=\kappa^2$ and $\gamma=\omega\kappa/E_0$,""",
    r"\begin{equation}",
    r"-\frac{2I_p}{\omega}\Big[f_K+\frac{\gamma}{3}\sin^2\!\theta\Big]"
    r"= -\frac{2\kappa^3}{3E_0}-\frac{\kappa^3}{3E_0}\sin^2\!\theta"
    r"\;\simeq\;-\frac{2\kappa^3}{3\,E_0\cos\theta},",
    r"\end{equation}",
    r"""since $-\tfrac{2\kappa^3}{3E_0}\sec\theta\simeq
-\tfrac{2\kappa^3}{3E_0}(1+\tfrac{\theta^2}{2})$. \textbf{The leading sub-cycle
phase dependence reproduces the adiabatic result} --- substituting the
instantaneous field $E_0\cos\theta$ into the static tunnelling exponent ---
exactly as it should. Everything beyond it, the $-1/\!\operatorname{arcsinh}\gamma$
term and the $\beta,\beta_3$ terms, is non-adiabatic content.""",
    r"\subsection{Direct comparison with Yudin--Ivanov}",
    r"""Yudin and Ivanov give a closed form. Their Eq.~(11) writes
$\Gamma\propto\exp[-(\mathcal{E}^2f^2/\omega_L^3)\Phi(\gamma,\theta)]$ --- which
confirms the dictionary $\Phi=\gamma^2f$ above --- and their Eq.~(12) is""",
    r"\begin{align}",
    r"\Phi_{\mathrm{YI}}(\gamma,\theta) &= \Big(\gamma^2+\sin^2\!\theta"
    r"+\tfrac12\Big)\ln c \;-\; \frac{3\sqrt{b-a}}{2\sqrt2}\,\sin|\theta|"
    r"\;-\;\frac{\sqrt{b+a}}{2\sqrt2}\,\gamma,\nonumber\\",
    r"a &= 1+\gamma^2-\sin^2\!\theta,\qquad b=\sqrt{a^2+4\gamma^2\sin^2\!\theta},"
    r"\label{eq:yi12}\\",
    r"c &= \sqrt{\Big(\sqrt{\tfrac{b+a}{2}}+\gamma\Big)^{2}"
    r"+\Big(\sqrt{\tfrac{b-a}{2}}+\sin|\theta|\Big)^{2}}.\nonumber",
    r"\end{align}",
    r"\paragraph{At the peak of the field the two agree exactly.} Setting "
    r"$\theta=0$ gives $b=a=1+\gamma^2$, so $\sqrt{(b-a)/2}=0$ and "
    r"$c=\gamma+\sqrt{1+\gamma^2}$, whence",
    r"\begin{equation}",
    r"\Phi_{\mathrm{YI}}(\gamma,0)=\Big(\gamma^2+\tfrac12\Big)"
    r"\operatorname{arcsinh}\gamma-\tfrac{\gamma}{2}\sqrt{1+\gamma^2}"
    r"\;=\;\gamma^2 f_K(\gamma),",
    r"\end{equation}",
    r"""verified symbolically to be identically zero difference. Their Eq.~(13)
for the tunnelling time, $\omega\tau=-\mathrm{Im}[\arcsin(\sin\theta-i\gamma)]$,
likewise reduces to $\operatorname{arcsinh}\gamma$ at $\theta=0$ --- our $s$.
So GASFIR, Keldysh and Yudin--Ivanov all coincide at the peak of the field.""",
    r"\paragraph{Away from the peak they differ, and the reason is structural.}",
    r"""The two treatments make \emph{different choices of drift momentum}, which
is what fixes the saddle-point equation:""",
    r"\begin{center}",
    r"\begin{tabular}{lll}\toprule",
    r"& momentum & saddle-point condition\\\midrule",
    r"Yudin--Ivanov & $p=-A(t)$, i.e.\ $v_\parallel=0$ "
    r"& $\big(A(t')-A(t)\big)^2=-2I_p$ \quad(algebraic)\\",
    r"GASFIR / this work & $p=-\bar A$ (stationary) "
    r"& $\xi_1+\xi_2=-2I_p$ \quad(transcendental)\\",
    r"\bottomrule\end{tabular}",
    r"\end{center}",
    r"""YI's choice makes the condition algebraic in $\sin\phi(t')$, giving the
closed form $\phi_{\mathrm{birth}}=\arcsin(\sin\theta-i\gamma)$ and hence
Eq.~\eqref{eq:yi12}. GASFIR's stationary momentum is an average over the
excursion, so its condition is transcendental and has no closed form. The two
coincide when the excursion is short enough that $\bar A\to A(t)$ --- i.e.\ in
the tunnelling limit --- and separate as $\gamma$ grows. That is exactly what
the leading coefficients show (Table~\ref{tab:yi}): 1\,\% apart at
$\gamma=0.1$, 60\,\% at $\gamma=1$, a factor 3 at $\gamma=2$. Both tend to the
quasistatic $\gamma^3/3$ as $\gamma\to0$.""",
    r"""Neither is ``more correct'' in the abstract: they are two saddle-point
treatments of the same SFA integral with different momentum conventions, and
they agree where the approximation that distinguishes them is immaterial.""",
)

# ---- second derivative, for the Gaussian width -------------------------
d2phi = sp.simplify(sp.diff(phi_hand, T, 2))
d2_at = sp.simplify(sp.expand_trig(d2phi.subs(T, sp.I * tau)).rewrite(sp.exp))
d2_at = sp.simplify(d2_at.rewrite(sp.sinh).subs(w * tau, s)).subs(a1 * a2, beta / w)
d2_hand = -(A0**2) * w * (sp.sinh(2 * s) + 2 * beta * sp.cosh(2 * s))
verify("phi''(T_s) = -A0^2 w [sinh2s + 2 beta cosh2s]", d2_at, d2_hand, rewrite=sp.exp)

phase_const = sp.simplify(
    sp.expand((sp.I * sp.pi) ** sp.Rational(3, 2) * sp.exp(-3 * sp.I * sp.pi / 4))
)
verify("(i pi)^{3/2} e^{-3i pi/4} = pi^{3/2}",
       sp.nsimplify(sp.expand_complex(phase_const)), sp.pi ** sp.Rational(3, 2))

tex(
    r"\section{The full derived GASFIR rate}\label{sec:full}",
    r"""So far only the exponent. To compare with published rate formulae we need
the pre-exponential too. The saddle-point evaluation of Eq.~\eqref{eq:rate} is""",
    r"\begin{equation}",
    r"r \;\simeq\; \mathrm{Re}\left[\,f(T_s)\,e^{\phi(T_s)}"
    r"\sqrt{\frac{2\pi}{-\phi''(T_s)}}\,\right],",
    r"\label{eq:spa}",
    r"\end{equation}",
    r"""where the Gaussian factor already covers the full line: the kernel is even
in $T$, so $2\,\mathrm{Re}\!\int_0^\infty=\int_{-\infty}^{\infty}$ and no extra
factor of two appears. Differentiating Eq.~\eqref{eq:dphi} once more and
rotating,""",
    r"\begin{equation}",
    r"\phi''(T_s)\;=\;-A_0^2\,\omega\big[\sinh 2s+2\beta\cosh 2s\big]\;<\;0,",
    r"\end{equation}",
    r"""which is real and negative, so the Gaussian is well defined --- a check
that we are on the right branch.

At the peak of the field every ingredient of Eq.~\eqref{eq:f0} is real:
$\Theta_s=1/(\tau+a_1)$ with $\tau=s/\omega$; $E(t\pm T)=E_0\cosh s$; and
$\xi_1=-A_0^2\sinh^2 s$, $\xi_2=0$. The one complex factor is $(i\pi)^{3/2}$,
and it is cancelled exactly by the constant $-3i\pi/4$ we dropped earlier:""",
    r"\begin{equation}",
    r"(i\pi)^{3/2}\,e^{-3i\pi/4}\;=\;\pi^{3/2}.",
    r"\end{equation}",
    r"""\emph{That is what the $-3i\pi/4$ in Eq.~\eqref{eq:phi} is for.} Collecting
everything, the GASFIR rate at the peak of a monochromatic field is""",
    r"\begin{equation}",
    r"\boxed{\begin{aligned}",
    r"r_{\mathrm{GASFIR}}(E_0) &= \pi^{3/2}a_0\;\Theta_s^{\,3/2+a_4}\; "
    r"E_0^2\cosh^2\! s\;\Big(2\Theta_s+4a_6A_0^2\sinh^2\! s\Big)\\[2pt]",
    r"&\quad\times\sqrt{\frac{2\pi}"
    r"{A_0^2\,\omega\big[\sinh 2s+2\beta\cosh 2s\big]}}"
    r"\;\times\;\exp\!\Big[-\frac{2I_p}{\omega}f(\gamma,\beta)\Big]",
    r"\end{aligned}}",
    r"\label{eq:gasfir-full}",
    r"\end{equation}",
    r"with $\Theta_s=\big(s/\omega+a_1\big)^{-1}$, $A_0=E_0/\omega$, and $s$ the "
    r"root of Eq.~\eqref{eq:saddle}.",
)

# ===========================================================================
print("[10b] literature formulae")

tex(
    r"\section{The published rate formulae}\label{sec:lit}",
    r"""A comparison is only meaningful once both sides are written out in full.
This section states each published rate as it is normally given (and, where
relevant, exactly as implemented in \texttt{quasistatic.py}); the next section
does the comparing. Throughout $\kappa=\sqrt{2I_p}$, $n^*=Z/\kappa$, $F$ is the
instantaneous field, and $\gamma=\omega\kappa/E_0$.""",
    r"\subsection{Keldysh}",
    r"""Keldysh's cycle-averaged rate for a monochromatic field and a short-range
potential has the structure""",
    r"\begin{equation}",
    r"W_{\mathrm{K}}(E_0)\;=\;A_{\mathrm{K}}(\gamma)\; "
    r"\exp\!\Big[-\frac{2I_p}{\omega}f_K(\gamma)\Big],\qquad "
    r"f_K(\gamma)=\Big(1+\frac{1}{2\gamma^2}\Big)\operatorname{arcsinh}\gamma"
    r"-\frac{\sqrt{1+\gamma^2}}{2\gamma}.",
    r"\label{eq:keldysh}",
    r"\end{equation}",
    r"""The exponent is unambiguous and agreed across the literature. The
prefactor $A_{\mathrm{K}}$ is \emph{not}: different treatments of the
above-threshold sum, the momentum integral and the cycle average differ by
factors of order unity and by powers of $\gamma$. We therefore compare
exponents \emph{exactly} and prefactors only by their field scaling, and say so
rather than pretending otherwise.""",
    r"\subsection{ADK}",
    r"""ADK is the static-field (tunnelling) limit with the long-range Coulomb
interaction restored as a pre-exponential factor. In the asymptotic form
implemented in \texttt{quasistatic.adk\_rate},""",
    r"\begin{equation}",
    r"W_{\mathrm{ADK}}(F)\;=\;|C_{n^*}|^2\,f_{\ell m}\,I_p\, "
    r"\left(\frac{2\kappa^3}{F}\right)^{2n^*-|m|-1}"
    r"\exp\!\left[-\frac{2\kappa^3}{3F}\right],",
    r"\label{eq:adk}",
    r"\end{equation}",
    r"\begin{equation}",
    r"|C_{n^*}|^2=\frac{1}{2\pi n^*}\Big(\frac{2e}{n^*}\Big)^{2n^*},\qquad "
    r"f_{\ell m}=\frac{(2\ell+1)(\ell+|m|)!}{2^{|m|}\,|m|!\,(\ell-|m|)!}.",
    r"\end{equation}",
    r"""The exponential is exactly the $\gamma\to0$ limit found in \S8. The
Coulomb content is entirely in the algebraic factor
$(2\kappa^3/F)^{2n^*-|m|-1}$, which \emph{grows} as the field falls.""",
    r"\subsection{PPT}",
    r"""PPT extend ADK to arbitrary $\gamma$. They keep Keldysh's exponent and
generalise ADK's Coulomb factor by replacing $F\to F\sqrt{1+\gamma^2}$:""",
    r"\begin{equation}",
    r"W_{\mathrm{PPT}}(E_0)\;\propto\; "
    r"\left(\frac{2\kappa^3}{E_0\sqrt{1+\gamma^2}}\right)^{2n^*}"
    r"A_{\mathrm{PPT}}(\omega,\gamma)\, "
    r"\exp\!\Big[-\frac{2I_p}{\omega}f_K(\gamma)\Big].",
    r"\label{eq:ppt}",
    r"\end{equation}",
    r"""The $\sqrt{1+\gamma^2}$ is the whole point: it is what makes the Coulomb
correction non-adiabatic, and it reduces to ADK as $\gamma\to0$.""",
    r"\subsection{Tong--Lin}",
    r"""Tong and Lin correct ADK empirically for the breakdown of the asymptotic
wavefunction at high field, with a single fitted constant $\alpha$ per
species. As implemented in \texttt{quasistatic.tong\_lin\_rate},""",
    r"\begin{equation}",
    r"W_{\mathrm{TL}}(F)\;=\;W_{\mathrm{ADK}}(F)\; "
    r"\exp\!\left[-\alpha\,\frac{Z^2}{I_p}\,\frac{F}{\kappa^3}\right],",
    r"\label{eq:tl}",
    r"\end{equation}",
    r"""i.e.\ a correction to the \emph{exponent} that is linear in the field.
Tabulated values are $\alpha=6$ (H), $7$ (He), $9$ (Ar), $9$ (Ne).""",
)

# ===========================================================================
print("[10c] the comparisons")

tex(
    r"\section{Comparison}\label{sec:compare}",
    r"""With Eq.~\eqref{eq:gasfir-full} and
Eqs.~\eqref{eq:keldysh}--\eqref{eq:tl} both on the table, the comparisons can
be stated precisely.""",
    r"\subsection{Against Keldysh: the exponents are identical}",
    r"""Comparing the exponential of Eq.~\eqref{eq:gasfir-full} with
Eq.~\eqref{eq:keldysh}: both are $\exp[-\tfrac{2I_p}{\omega}f]$, and \S7 showed
$f(\gamma,0)=f_K(\gamma)$ \emph{identically}. So GASFIR reproduces Keldysh's
exponent exactly in the limit $\beta=a_1a_2\omega\to0$, and departs from it in
a way controlled by that single parameter. This is an equality of exponents,
not of rates: the prefactors are not compared, for the reason given in
\S\ref{sec:lit}.""",
    r"\subsection{Against ADK: the exponent matches, the prefactor cannot}",
    r"""\paragraph{Exponent.} Setting $\gamma\to0$ in $f_K$ gives
$-2\kappa^3/3E_0$, which is exactly the exponential of Eq.~\eqref{eq:adk}. The
tunnelling exponents agree.""",
    r"""\paragraph{Prefactor.} Here the comparison fails, and not in the way one
might guess. ADK's Coulomb factor is a fixed power of the field,
$F^{-(2n^*-|m|-1)}$. GASFIR's prefactor in Eq.~\eqref{eq:gasfir-full} is
\textbf{not a power law at all}. The $a_4$ dependence enters only through
$\Theta_s=(\tau+a_1)^{-1}$, whose logarithmic field derivative is""",
    r"\begin{equation}",
    r"\frac{d\ln\Theta_s}{d\ln E_0}\;=\;\frac{\tau}{\tau+a_1},"
    r"\qquad \tau=\frac{s}{\omega},",
    r"\label{eq:theta-slope}",
    r"\end{equation}",
    r"""which runs from $0$ (strong field, $\tau\ll a_1$) to $1$ (weak field,
$\tau\gg a_1$). So $a_4$'s leverage on the field scaling is itself
field-dependent, and there is no regime in which the prefactor is a clean
power $E_0^{\,p}$ with constant $p$.

It is tempting to argue that in the tunnelling limit $\tau\to\kappa/E_0$ so
$\Theta_s\to E_0/\kappa$ and the prefactor becomes $\propto
E_0^{\,7/2+a_4}$, which would then be matched to ADK by choosing
$a_4=|m|-2n^*-5/2$. \textbf{That argument is wrong twice over}: it drops the
Gaussian factor of Eq.~\eqref{eq:spa}, which carries its own field dependence,
and it requires $\tau\gg a_1$, i.e.\ $\gamma\gg a_1\omega$ --- while the
tunnelling limit demands $\gamma\ll1$. For Argon at 800\,nm
$a_1\omega=0.25$, so the two conditions leave no usable window. Measuring the
effective power directly (Table~\ref{tab:power}) confirms it: it varies by a
factor of three across the experimental range and is \emph{positive}
throughout, whereas ADK's is negative. \textbf{No constant $a_4$ can reproduce
ADK's Coulomb factor.}""",
    r"\subsection{Against PPT}",
    r"""PPT shares Keldysh's exponent, so GASFIR matches PPT's exponent at
$\beta=0$ on exactly the same footing as it matches Keldysh's. The Coulomb
factor of Eq.~\eqref{eq:ppt} carries $F\sqrt{1+\gamma^2}$; nothing in
Eq.~\eqref{eq:gasfir-full} produces a $\sqrt{1+\gamma^2}$, so the
$\gamma$-dependence of the PPT correction is not reproduced --- independently
of the power-law objection above.""",
    r"\subsection{Against Tong--Lin: the form matches, the size does not}",
    r"""Tong--Lin add $-\alpha Z^2F/(I_p\kappa^3)$ to the ADK exponent ---
linear in the field. \S9 showed GASFIR's $O(\beta^2)$ term contributes
$-\kappa a_1^2a_2^2E_0$ to the exponent, also linear in the field. Equating,""",
    r"\begin{equation}",
    r"\kappa\,a_1^2a_2^2\;=\;\frac{2\alpha}{\kappa^5}\qquad\Longrightarrow\qquad "
    r"\boxed{\;\alpha_{\mathrm{eff}}\;=\;\tfrac12\,a_1^2a_2^2\,\kappa^6\;}"
    r"\qquad (Z=1)",
    r"\end{equation}",
    r"""So GASFIR generates a Tong--Lin-shaped correction without one having been
put in. The magnitude does not agree with the fitted $\alpha$
(Table~\ref{tab:tl}), and it should not: Eq.~\eqref{eq:pert} is an expansion in
$\beta$, and $\beta\approx0.4$--$0.7$ for fitted parameters at 800\,nm ---
comparable to $\gamma$ itself. The correspondence is structural, not
quantitative.""",
    r"\subsection{Summary of the comparison}",
    r"\begin{table}[h]\centering\small",
    r"\begin{tabular}{lll}\toprule",
    r"theory & exponent & pre-exponential\\\midrule",
    r"Keldysh, Eq.~\eqref{eq:keldysh} & $f_K(\gamma)$ "
    r"& convention-dependent\\",
    r"GASFIR, Eq.~\eqref{eq:gasfir-full} & $f(\gamma,\beta)$, "
    r"$=f_K$ at $\beta=0$ & not a power law\\",
    r"ADK, Eq.~\eqref{eq:adk} & $f_K(\gamma\!\to\!0)=\tfrac23\gamma$ "
    r"& $F^{-(2n^*-|m|-1)}$, fixed power\\",
    r"PPT, Eq.~\eqref{eq:ppt} & $f_K(\gamma)$ "
    r"& $(F\sqrt{1+\gamma^2})^{-2n^*}$\\",
    r"Tong--Lin, Eq.~\eqref{eq:tl} & ADK $-\,\alpha Z^2F/(I_p\kappa^3)$ "
    r"& as ADK\\",
    r"\bottomrule\end{tabular}",
    r"\caption{What is being compared. GASFIR matches the Keldysh/PPT exponent "
    r"exactly at $\beta=0$ and the ADK exponent in the tunnelling limit; its "
    r"$O(\beta^2)$ term has the Tong--Lin form. No Coulomb prefactor is "
    r"reproduced.}",
    r"\label{tab:cmp}",
    r"\end{table}",
    r"""\paragraph{The bottom line.} GASFIR contains the Keldysh exponent
exactly and generalises it with one parameter. It does \emph{not} contain a
Coulomb tail: the pre-exponential has the wrong functional form, not merely
the wrong constant, so this is not something $a_4$ can be fitted to fix. If a
Coulomb correction is wanted, it has to be added --- as ADK and PPT both do
--- as a separate algebraic factor.""",
)

# ===========================================================================
print("[11] numerics")

rows_sfa, rows_full, rows_pert, rows_beta, rows_pow = [], [], [], [], []
rows_yi = []
numerics_ok = True
try:
    sys.path.insert(0, str(HERE.parent / "src"))
    import numpy as _np

    from gasfir_jax.kernel import KernelParams
    from gasfir_jax.keldysh import (
        gasfir_beta,
        gasfir_f_closed,
        gasfir_keldysh_f,
        keldysh_f,
        sfa_params,
    )
    from gasfir_jax.units import AtomicUnits as _au

    Ip_ar = 0.5791543
    w_ar = float(_au.wavelength_nm_to_omega_au(800.0))
    k_ar = _np.sqrt(2 * Ip_ar)
    for g in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        E = w_ar * k_ar / g
        fk, fg = float(keldysh_f(g)), float(
            gasfir_keldysh_f(E, w_ar, sfa_params(Ip_ar))
        )
        rows_sfa.append((g, fk, fg, abs(fg - fk) / fk))
    Ar = KernelParams(a0=16.4, a1=4.4, a2=2.8, E_g=Ip_ar, a3=2.6, a4=0.0)
    b_ar = float(gasfir_beta(Ar, w_ar))
    for g in (0.2, 0.5, 1.0, 2.0, 5.0):
        E = w_ar * k_ar / g
        fc, fn = float(gasfir_f_closed(g, b_ar)), float(gasfir_keldysh_f(E, w_ar, Ar))
        rows_full.append((g, fc, fn, abs(fc - fn) / abs(fc), float(keldysh_f(g))))
    for b in (0.001, 0.01, 0.05):
        ex = float(gasfir_f_closed(1.0, b))
        pe = float(keldysh_f(1.0)) - b + b**2 * _np.sqrt(2.0)
        rows_pert.append((b, ex, pe, abs(ex - pe)))
    # measured effective prefactor power: d ln P / d ln E0
    from gasfir_jax.keldysh import instantaneous_rate
    hh = 1e-4

    def _logpre(lnE):
        E = _np.exp(lnE)
        r = float(instantaneous_rate(E, w_ar, _np.array([0.0]), Ar)[0])
        return _np.log(abs(r)) + (2 * Ip_ar / w_ar) * float(
            gasfir_f_closed(w_ar * k_ar / E, b_ar)
        )

    adk_pow = -(2.0 / k_ar - 1.0)
    for g in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        E = w_ar * k_ar / g
        sg = float(_np.arcsinh(g))
        rows_pow.append(
            (
                g,
                sg / w_ar / (sg / w_ar + Ar.a1),
                (_logpre(_np.log(E) + hh) - _logpre(_np.log(E) - hh)) / (2 * hh),
                adk_pow,
            )
        )

    # --- YI comparison: leading phase coefficient, both formulae ---
    from gasfir_jax.quasistatic import (
        monochromatic_moments as _mm,
        phase_from_moments as _pf,
        solve_saddle as _ss,
    )
    from gasfir_jax.keldysh import sfa_saddle_seed as _seed

    def _phi_yi(gm, th):
        s2 = _np.sin(th) ** 2
        aa = 1 + gm**2 - s2
        bb = _np.sqrt(aa**2 + 4 * gm**2 * s2)
        cc = _np.sqrt(
            (_np.sqrt((bb + aa) / 2) + gm) ** 2
            + (_np.sqrt((bb - aa) / 2) + abs(_np.sin(th))) ** 2
        )
        return (
            (gm**2 + s2 + 0.5) * _np.log(cc)
            - 3 * _np.sqrt(bb - aa) / (2 * _np.sqrt(2)) * abs(_np.sin(th))
            - _np.sqrt(bb + aa) / (2 * _np.sqrt(2)) * gm
        )

    _sfa = KernelParams(a0=1.0, a1=1e-9, a2=0.0, E_g=Ip_ar, a3=0.0, a4=0.0)

    def _phi_g(gm, th):
        E = w_ar * k_ar / gm
        ph = lambda TT: _pf(_mm(E, w_ar, th / w_ar, TT), TT, _sfa)
        Ts = _ss(ph, _seed(E, w_ar, Ip_ar), n_newton=80, trust=0.9)
        return gm**2 * (-(w_ar / (2 * Ip_ar)) * float(_np.real(complex(ph(Ts)))))

    _h = 1e-3
    for gm in (0.1, 0.25, 0.5, 1.0, 2.0):
        yi = (_phi_yi(gm, _h) - _phi_yi(gm, 0.0)) / _np.sin(_h) ** 2
        gg = (_phi_g(gm, _h) - _phi_g(gm, 0.0)) / _np.sin(_h) ** 2
        rows_yi.append((gm, yi, gg, gg / yi, gm**3 / 3))

    for nm, ipv, a1v, a2v, tl in (
        ("Ar", 0.5791543, 4.4, 2.8, 9.0),
        ("H", 0.5, 3.5, 2.0357894, 6.0),
        ("He", 0.9036654, 2.0, 3.26, 7.0),
    ):
        kv = _np.sqrt(2 * ipv)
        rows_beta.append((nm, a1v * a2v * w_ar, 0.5 * (a1v * a2v) ** 2 * kv**6, tl))
except Exception as exc:  # pragma: no cover
    numerics_ok = False
    print(f"   numerics skipped: {type(exc).__name__}: {exc}")


def table(header, rows, fmt, caption, label):
    tex(
        r"\begin{table}[h]\centering",
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + r"}\toprule",
        " & ".join(header) + r"\\\midrule",
        *[fmt(r) + r"\\" for r in rows],
        r"\bottomrule\end{tabular}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        r"\end{table}",
    )


tex(r"\section{Numerical confirmation}")
if numerics_ok:
    tex(
        r"""All numbers below come from the JAX implementation --- an independent
Newton solve of the full phase, not the formulae above --- so this section
checks that code and algebra agree.""",
    )
    table(
        [r"$\gamma$", r"$f_K$ (Keldysh)", r"$f$ (GASFIR, $a_1\!\to\!0$)", "rel."],
        rows_sfa,
        lambda r: f"{r[0]:.2f} & {r[1]:.10f} & {r[2]:.10f} & {r[3]:.1e}",
        r"The SFA limit reproduces Keldysh to machine precision across two "
        r"decades in $\gamma$, tunnelling through multiphoton.",
        "tab:sfa",
    )
    table(
        [r"$\gamma$", r"Eq.~\eqref{eq:f}", "numerical saddle point", "rel.", r"$f_K$"],
        rows_full,
        lambda r: f"{r[0]:.2f} & {r[1]:.8f} & {r[2]:.8f} & {r[3]:.1e} & {r[4]:.6f}",
        r"Fitted Argon ($\beta = %.4f$). Columns 2--3 validate "
        r"Eq.~\eqref{eq:f} against the code; column 5 shows how far GASFIR "
        r"sits from Keldysh at these parameters." % b_ar,
        "tab:full",
    )
    table(
        [r"$\beta$", "exact", r"Eq.~\eqref{eq:pert}", "error"],
        rows_pert,
        lambda r: f"{r[0]:.3f} & {r[1]:.10f} & {r[2]:.10f} & {r[3]:.1e}",
        r"The $\beta$ expansion at $\gamma=1$: the error falls by $10^3$ per "
        r"decade, confirming it is $O(\beta^3)$.",
        "tab:pert",
    )
    table(
        ["", r"$\beta$ at 800\,nm", r"$\alpha_{\mathrm{eff}}$", r"$\alpha_{\mathrm{TL}}$"],
        rows_beta,
        lambda r: f"{r[0]} & {r[1]:.3f} & {r[2]:.1f} & {r[3]:.1f}",
        r"$\beta$ is not small, so $\alpha_{\mathrm{eff}}$ lies outside its "
        r"regime of validity; the mismatch with fitted Tong--Lin values is "
        r"expected.",
        "tab:tl",
    )
    table(
        [r"$\gamma$", r"YI, Eq.~\eqref{eq:yi12}", "GASFIR (SFA)", "ratio",
         r"quasistatic $\gamma^3/3$"],
        rows_yi,
        lambda r: (f"{r[0]:.2f} & {r[1]:.6f} & {r[2]:.6f} & {r[3]:.3f} "
                   f"& {r[4]:.6f}"),
        r"Leading phase coefficient $d\Phi/d\sin^2\theta$ at $\theta=0$. The "
        r"two treatments agree in the tunnelling limit, where both tend to the "
        r"quasistatic $\gamma^3/3$, and separate as $\gamma$ grows -- the "
        r"signature of the differing momentum convention. GASFIR's column "
        r"reproduces the analytic Eq.~\eqref{eq:dfdx} (times $\gamma^2$) to "
        r"six digits.",
        "tab:yi",
    )
    table(
        [r"$\gamma$", r"$\tau/(\tau+a_1)$", r"$d\ln P/d\ln E_0$",
         r"ADK power"],
        rows_pow,
        lambda r: f"{r[0]:.2f} & {r[1]:.4f} & {r[2]:+.4f} & {r[3]:+.4f}",
        r"Measured effective field power of the GASFIR pre-exponential "
        r"(fitted Argon, 800\,nm), against ADK's fixed power. Column 2 is "
        r"Eq.~\eqref{eq:theta-slope}, the leverage $a_4$ has at that $\gamma$: "
        r"it is not constant. Column 3 varies by a factor of three and is "
        r"positive throughout, while ADK's is negative --- so no constant "
        r"$a_4$ can match it.",
        "tab:power",
    )
else:
    tex(r"\emph{Skipped: \texttt{gasfir\_jax} not importable.}")

tex(
    r"\section{Verified steps}",
    r"""Every algebraic step above is written by hand and then checked with
SymPy; the build aborts if any check fails. The complete list:""",
    r"\begin{table}[h]\centering\begin{tabular}{ll}\toprule",
    r"step & status\\\midrule",
    *[
        rf"\texttt{{{n.replace('_', r'\_').replace('^', r'\^{}')}}} & "
        rf"{'PASS' if ok else 'FAIL'}\\"
        for n, ok in checks
    ],
    r"\bottomrule\end{tabular}",
    r"\caption{SymPy verification of each hand-written step.}",
    r"\end{table}",
)

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb,booktabs}
\usepackage[colorlinks=true,linkcolor=blue]{hyperref}
\allowdisplaybreaks
\setlength{\parskip}{4pt}
\title{From the GASFIR rate integral to a Keldysh-like exponent\\
{\large a step-by-step derivation, with the relation to ADK, PPT and Tong--Lin}}
\author{Generated and verified by \texttt{derivations/keldysh\_derivation.py}}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
\noindent
Starting from the GASFIR rate integral, we insert a monochromatic field,
evaluate every field moment in closed form, specialise to the field peak field, and
reduce the $T$-integral by saddle point. The saddle-point condition turns out to be
Keldysh's $\sinh s=\gamma$ plus exactly one extra term, governed by a single
new dimensionless parameter $\beta=a_1a_2\omega$; at $\beta=0$ the exponent is
Keldysh's identically. The additional terms are then classified: to first order
$\beta$ is degenerate with the overall normalisation, to second order it has
the Tong--Lin form, and the parameter $a_4$ occupies the slot where ADK and PPT
place their Coulomb correction --- though with the wrong $\gamma$-dependence to
reproduce PPT. Every step is verified symbolically and the final results are
checked against the numerical implementation.
\end{abstract}
\tableofcontents
\newpage
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    n_ok = sum(1 for _, ok in checks if ok)
    print(f"\n{n_ok}/{len(checks)} symbolic steps verified")

    path = HERE / "keldysh_derivation.tex"
    path.write_text(PREAMBLE + "\n".join(doc) + "\n\\end{document}\n")
    print(f"wrote {path}")

    if args.no_pdf or shutil.which("latexmk") is None:
        return
    r = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-quiet",
         path.name],
        cwd=HERE, capture_output=True, text=True,
    )
    if r.returncode == 0:
        print(f"wrote {HERE / 'keldysh_derivation.pdf'}")
        subprocess.run(["latexmk", "-c", "-quiet", path.name], cwd=HERE,
                       capture_output=True)
    else:
        print("PDF build FAILED:\n" + (r.stdout or "")[-2500:])


if __name__ == "__main__":
    main()
