import sympy as sp

# 1. Define all your parameters as SymPy symbols
Ti = sp.Symbol('Ti', real=True, positive=True)
a0, a1, a4, a5, a6 = sp.symbols('a0 a1 a4 a5 a6', real=True)
EFp, EFm, term1, term2 = sp.symbols('EFp EFm term1 term2', real=True)
E_g, DelAbar, DelA2bar, E2diff, αPol, m_eff, a2, a3 = sp.symbols('E_g DelAbar DelA2bar E2diff αPol m_eff a2 a3', real=True)

# 2. Define term0 based on your docstring
term0 = sp.I / (Ti + sp.I * a1)

# 3. Recreate your Numba exact equations in SymPy
f_term = (sp.I * sp.pi)**1.5 * a0 * EFp * EFm * (term0)**(1.5 + a4) * \
         (2 * term0 - 4 * a6 * term1 - 4 * a5 * term2 * term0**2 * Ti**2)
         
phase_term = sp.I*(Ti*(2*E_g + DelA2bar/m_eff - DelAbar**2/m_eff) + αPol * E2diff/2/m_eff) \
             - a1*(a2*term1 + a3*term2*Ti/(Ti + sp.I*a1)) - 3*sp.I*sp.pi/4

# 4. Perform Asymptotic Expansion at Ti -> Infinity
# We do this by substituting Ti = 1/x and expanding around x=0
x = sp.Symbol('x', positive=True)

print("--- Asymptotic Pre-exponential (f_term) ---")
f_asymp_x = sp.series(f_term.subs(Ti, 1/x), x, 0, 2).removeO() # Keep leading terms
f_asymp = f_asymp_x.subs(x, 1/Ti).simplify()
print(sp.pycode(f_asymp))

print("\n--- Asymptotic Phase (phase_term) ---")
phase_asymp_x = sp.series(phase_term.subs(Ti, 1/x), x, 0, 2).removeO()
phase_asymp = phase_asymp_x.subs(x, 1/Ti).simplify()
print(sp.pycode(phase_asymp))