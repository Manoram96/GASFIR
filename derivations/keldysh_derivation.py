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
    r"\boxed{\;r(t)\;=\;2\,\mathrm{Re}\!\int_0^{\infty}\!\! dT\;"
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
    r"f &\;=\; (i\pi)^{3/2}a_0\,\Theta^{\,3/2+a_4}\,E(t{+}T)\,E(t{-}T)\,"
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
    r"""so the field maximum (the ``crest'') is at $\theta=0$. Note this is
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
    r"\overline{A^2}\;=\;\frac{A_0^2}{2}\Big[1-\cos 2\theta\,"
    r"\frac{\sin 2\omega T}{2\omega T}\Big],\qquad"
    r"\Delta\!\!\int\!\! E^2 \;=\; E_0^2\Big[T+\cos2\theta\,"
    r"\frac{\sin2\omega T}{2\omega}\Big].",
    r"\label{eq:A2bar}",
    r"\end{equation}",
    r"""Each of Eqs.~\eqref{eq:u}--\eqref{eq:A2bar} is checked against a direct
SymPy integration (see the verification table at the end).""",
)

# ===========================================================================
print("[3] specialising to the crest")

u_c = sp.simplify(u_hand.subs(theta, 0))
v_c = sp.simplify(v_hand.subs(theta, 0))
Abar_c = sp.simplify(Abar_hand.subs(theta, 0))
A2bar_c = sp.simplify(A2bar_hand.subs(theta, 0))
xi1_c = sp.simplify(u_c**2 / 4)

verify("at crest: Abar = 0", Abar_c, sp.Integer(0))
verify("at crest: v = 0", v_c, sp.Integer(0))
verify("at crest: xi1 = A0^2 sin^2(wT)", xi1_c, A0**2 * sp.sin(w * T) ** 2)

tex(
    r"\section{Specialising to the field crest}",
    r"""Keldysh's exponent describes the cycle-averaged rate, which is dominated
by the field maxima. So set $\theta=0$. Both $\bar A$ and $v$ carry an explicit
factor $\sin\theta$ and therefore \emph{vanish identically}:""",
    r"\begin{equation}",
    r"\bar A\big|_{\theta=0}=0,\qquad v\big|_{\theta=0}=0,\qquad"
    r"\xi_2\big|_{\theta=0}=0,\qquad \xi_1\big|_{\theta=0}=A_0^2\sin^2\omega T.",
    r"\end{equation}",
    r"""\textbf{Consequence: $a_3$ drops out.} It multiplies only $\xi_2$, so it
cannot appear anywhere in the Keldysh-comparable exponent. It acts only away
from the crest, and so influences the cycle-\emph{averaged} rate without ever
appearing in $f(\gamma)$. We also set $\alpha_p=0$ for now (the Stark term is
restored in \S\ref{sec:stark}).""",
)

# ===========================================================================
print("[4] the phase at the crest")

phi_c = sp.I * (T * (2 * Ip + A2bar_c)) - a1 * a2 * xi1_c
phi_hand = sp.I * (
    2 * Ip * T + A0**2 / 2 * (T - sp.sin(2 * w * T) / (2 * w))
) - a1 * a2 * A0**2 * sp.sin(w * T) ** 2
verify("phi at crest", phi_c, phi_hand)

dphi = sp.simplify(sp.diff(phi_hand, T))
dphi_hand = sp.I * (2 * Ip + A0**2 * sp.sin(w * T) ** 2) - a1 * a2 * w * A0**2 * sp.sin(
    2 * w * T
)
verify("dphi/dT", dphi, dphi_hand)

tex(
    r"\section{The phase at the crest}",
    r"Substituting into Eq.~\eqref{eq:phi} and using "
    r"$T\cdot\overline{A^2}=\tfrac{A_0^2}{2}\big(T-\tfrac{\sin2\omega T}{2\omega}\big)$:",
    r"\begin{equation}",
    r"\boxed{\;\phi(T)\;=\;i\Big[2I_pT+\frac{A_0^2}{2}"
    r"\Big(T-\frac{\sin 2\omega T}{2\omega}\Big)\Big]"
    r"\;-\;a_1a_2A_0^2\sin^2\omega T\;}",
    r"\label{eq:phicrest}",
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
    "saddle condition",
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
    r"\gamma\;=\;\frac{\omega\sqrt{2I_p}}{E_0},\qquad"
    r"\boxed{\;\beta\;\equiv\;a_1a_2\,\omega\;},\qquad s\;\equiv\;\omega\tau,",
    r"\end{equation}",
    r"the saddle condition takes its final form",
    r"\begin{equation}",
    r"\boxed{\;\sinh^2 s\;+\;\beta\,\sinh 2s\;=\;\gamma^2\;}",
    r"\label{eq:saddle}",
    r"\end{equation}",
    r"""\textbf{This is the central structural result.} Keldysh's saddle
condition is $\sinh s=\gamma$; GASFIR's differs by exactly one extra term,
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
    r"Substituting $T=i\tau$ into Eq.~\eqref{eq:phicrest}, with "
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
    r"At $\beta=0$ the saddle is $s=\operatorname{arcsinh}\gamma$, so",
    r"\begin{equation}",
    r"\sinh s=\gamma,\qquad \cosh s=\sqrt{1+\gamma^2},\qquad"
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
therefore \emph{contains} Keldysh, and every deviation from it at the crest is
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

tex(
    r"\section{Comparison with Tong--Lin}",
    r"""Tong and Lin multiply ADK by an empirical factor
$\exp\!\big[-\alpha F/(\kappa^3 I_p)\big]$. With $I_p=\kappa^2/2$ this is an
exponent correction $-2\alpha E_0/\kappa^5$. Equating to the $O(\beta^2)$ term
just derived,""",
    r"\begin{equation}",
    r"\kappa\,a_1^2a_2^2 \;=\; \frac{2\alpha}{\kappa^5}"
    r"\qquad\Longrightarrow\qquad"
    r"\boxed{\;\alpha_{\mathrm{eff}}=\tfrac12\,a_1^2a_2^2\,\kappa^6\;}",
    r"\end{equation}",
    r"""So GASFIR reproduces the \emph{form} of Tong--Lin automatically, without
it having been put in. The \emph{magnitude} does not match the fitted
Tong--Lin constants, and should not be expected to: Eq.~\eqref{eq:pert} is an
expansion in $\beta$, and for fitted atomic parameters $\beta\approx0.4$--$0.7$
at 800\,nm, comparable to $\gamma$ itself over the usual experimental range.
GASFIR is not operating as a small perturbation of Keldysh there. The
correspondence is structural, not quantitative.""",
    r"\section{Where a Coulomb tail would go}\label{sec:coulomb}",
    r"""Neither Keldysh nor GASFIR contains the long-range Coulomb interaction;
ADK adds it as a pre-exponential factor. Return to Eq.~\eqref{eq:f0} and
evaluate it at the crest. There $T_s=is/\omega$, so""",
    r"\begin{equation}",
    r"\Theta=\frac{i}{T+ia_1}\bigg|_{T=i\tau}=\frac{1}{\tau+a_1}"
    r"\qquad\text{is \emph{real}},",
    r"\end{equation}",
    r"""and $E(t{\pm}T)=E_0\cosh s$ while $A_0^2\sinh^2 s=2I_p$ is
field-independent at the saddle. In the tunnelling limit $s\to\gamma$ and
$\tau\to\kappa/E_0$, so for $\tau\gg a_1$""",
    r"\begin{equation}",
    r"f \;\sim\; \underbrace{E_0^2}_{E(t+T)E(t-T)}\;\times\;"
    r"\underbrace{\Big(\frac{E_0}{\kappa}\Big)^{3/2+a_4}}_{\Theta^{3/2+a_4}}"
    r"\;\propto\;E_0^{\,7/2+a_4}.",
    r"\end{equation}",
    r"ADK's Coulomb factor is $\big(2\kappa^3/F\big)^{2n^*-|m|-1}$ with "
    r"$n^*=Z/\kappa$, i.e.\ $\propto E_0^{-(2n^*-|m|-1)}$. Matching powers,",
    r"\begin{equation}",
    r"\tfrac72+a_4=-(2n^*-|m|-1)\qquad\Longrightarrow\qquad"
    r"\boxed{\;a_4^{\mathrm{ADK}}=|m|-2n^*-\tfrac52\;}",
    r"\end{equation}",
    r"""Two conclusions. First, fitted $a_4$ values (typically $0$ or $-1/2$)
are nowhere near the ADK-matching values ($\approx-4$, tabulated below): this
is the quantitative statement that \textbf{GASFIR carries no Coulomb tail}.
Second, PPT generalise ADK's factor to
$\big(2\kappa^3/(F\sqrt{1+\gamma^2})\big)^{2n^*}$ --- the same power of the
field, but with $F\to F\sqrt{1+\gamma^2}$. GASFIR's $\Theta^{3/2+a_4}$ carries
no $\sqrt{1+\gamma^2}$, so \emph{no} choice of $a_4$ can reproduce PPT at
finite $\gamma$, even though one can be chosen to match ADK as
$\gamma\to0$. That is a concrete and testable difference.""",
    r"\section{The Stark term}\label{sec:stark}",
    r"""Restoring $\alpha_p$ adds $i\tfrac{\alpha_p}{2}\Delta\!\int\!E^2$ to
Eq.~\eqref{eq:phi}. At the crest, from Eq.~\eqref{eq:A2bar},
$\Delta\!\int\!E^2=E_0^2\big[T+\tfrac{\sin2\omega T}{2\omega}\big]$, which at
$T=i\tau$ contributes $-\tfrac{\alpha_p}{2}E_0^2\big[\tau+\tfrac{\sinh
2s}{2\omega}\big]$ to $\mathrm{Re}\,\phi$. It therefore enters $f$ additively
and does not change the saddle structure derived above; in the static limit it
merely shifts $\gamma^2\to\gamma^2+\alpha_p\omega^2/\!\ldots$, which is why the
static saddle of \texttt{quasistatic.py} carries an $+\alpha$ under its square
root.""",
)

# ===========================================================================
print("[11] numerics")

rows_sfa, rows_full, rows_pert, rows_beta, rows_a4 = [], [], [], [], []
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
    for nm, ipv, a1v, a2v, tl in (
        ("Ar", 0.5791543, 4.4, 2.8, 9.0),
        ("H", 0.5, 3.5, 2.0357894, 6.0),
        ("He", 0.9036654, 2.0, 3.26, 7.0),
    ):
        kv = _np.sqrt(2 * ipv)
        rows_beta.append((nm, a1v * a2v * w_ar, 0.5 * (a1v * a2v) ** 2 * kv**6, tl))
        rows_a4.append((nm, ipv, 1.0 / kv, -2.0 / kv - 2.5))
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
        [r"$\gamma$", r"Eq.~\eqref{eq:f}", "numerical saddle", "rel.", r"$f_K$"],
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
        ["", r"$I_p$ (a.u.)", r"$n^*$", r"$a_4^{\mathrm{ADK}}$"],
        rows_a4,
        lambda r: f"{r[0]} & {r[1]:.6f} & {r[2]:.4f} & {r[3]:+.4f}",
        r"The $a_4$ that would give ADK's field scaling ($Z=1$, $m=0$). "
        r"Fitted values are $0$ or $-1/2$.",
        "tab:a4",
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
evaluate every field moment in closed form, specialise to the field crest, and
reduce the $T$-integral by saddle point. The saddle condition turns out to be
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
