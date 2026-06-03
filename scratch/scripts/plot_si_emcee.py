"""Post-process the Si_TBmBJ emcee chain into corner + trace plots.

Reads the (possibly still-growing) HDF5 chain written by run_si_retrieval.py,
takes a safe snapshot copy, and renders:

  * a trace plot   (per-parameter walker traces vs step, with burn-in marked)
  * a corner plot  (marginal + joint posteriors, 16/50/84 percentiles,
                    stored reference overlaid as truth lines)

It also prints summary statistics (median ± 1σ), the mean acceptance
fraction, and the integrated autocorrelation time.  Works on a partial chain,
so you can inspect convergence before the full run finishes.

    python scratch/scripts/plot_si_emcee.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

import emcee  # noqa: E402

from gasfir import get_parameters  # noqa: E402

MEDIUM = "Si_TBmBJ"
OUT = _REPO / MEDIUM
CHAIN = OUT / f"{MEDIUM}_emcee_chain.h5"

# Chain column order (from the retrieval setup / result JSON var_names)
VAR_NAMES = ["E_g", "a0", "a1", "a2", "a3", "m_eff"]
LABELS = {
    "E_g": r"$E_g$ [a.u.]",
    "a0": r"$a_0$",
    "a1": r"$a_1$",
    "a2": r"$a_2$",
    "a3": r"$a_3$",
    "m_eff": r"$m_{\mathrm{eff}}$",
}

try:
    import corner
except ImportError:
    sys.exit("corner not installed — pip install corner")

if not CHAIN.exists():
    sys.exit(f"No chain found at {CHAIN}")

# ── 1. snapshot the (live) chain so we don't clash with the writer ────────────
_tmp = Path(tempfile.mkdtemp()) / "chain_snapshot.h5"
shutil.copy2(CHAIN, _tmp)
backend = emcee.backends.HDFBackend(str(_tmp), read_only=True)
n_iter = backend.iteration
chain = backend.get_chain()                 # (n_iter, nwalkers, ndim)
nwalkers, ndim = chain.shape[1], chain.shape[2]
print(f"Chain: {n_iter} steps × {nwalkers} walkers × {ndim} params")

# ── 2. autocorrelation, burn-in, acceptance ──────────────────────────────────
try:
    tau = backend.get_autocorr_time(tol=0)
    tau_str = ", ".join(f"{t:.0f}" for t in tau)
    burn = int(2 * np.nanmax(tau))
    thin = max(1, int(0.5 * np.nanmin(tau)))
except Exception as exc:                     # chain too short for a reliable tau
    tau = np.full(ndim, np.nan)
    tau_str = f"unavailable ({exc})"
    burn = n_iter // 3
    thin = 1
burn = min(burn, max(0, n_iter - nwalkers))  # never discard everything
print(f"autocorr time τ (per param): {tau_str}")
print(f"burn-in (discard) = {burn} steps   thin = {thin}")
try:
    acc = np.mean(backend.accepted / n_iter)
    print(f"mean acceptance fraction = {acc:.3f}  (healthy: ~0.2–0.5)")
except Exception:
    pass

flat = backend.get_chain(discard=burn, thin=thin, flat=True)
print(f"flat posterior samples: {flat.shape[0]}")

# ── 3. stored reference (the starting guess) for overlay ──────────────────────
ref = get_parameters(MEDIUM)
lat = ref["lattice_constant_au"]
ref_vals = {
    "E_g": ref["E_g"],
    "a0": ref["a0_per_au3"] * lat**3,
    "a1": ref["a1"],
    "a2": ref["a2"],
    "a3": ref["a3"],
    "m_eff": ref["m_eff"],
}
truths = [ref_vals[n] for n in VAR_NAMES]
labels = [LABELS[n] for n in VAR_NAMES]

# ── 4. summary statistics table ───────────────────────────────────────────────
print("\nPosterior median ± 1σ  (vs stored reference):")
print(f"  {'param':6s} {'median':>12s} {'-1σ':>10s} {'+1σ':>10s} {'stored':>12s}")
for i, name in enumerate(VAR_NAMES):
    lo, med, hi = np.percentile(flat[:, i], [16, 50, 84])
    print(
        f"  {name:6s} {med:12.4g} {med - lo:10.3g} {hi - med:10.3g} "
        f"{ref_vals[name]:12.4g}"
    )

# ── 5. trace plot ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(ndim, figsize=(10, 2.0 * ndim), sharex=True)
for i in range(ndim):
    ax = axes[i]
    ax.plot(chain[:, :, i], alpha=0.3, lw=0.5)
    ax.axvline(burn, color="red", ls="--", lw=1, label="burn-in" if i == 0 else None)
    ax.set_ylabel(labels[i])
    ax.axhline(truths[i], color="k", ls=":", lw=1)
axes[0].legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("step")
fig.suptitle(f"{MEDIUM} — walker traces ({n_iter} steps)", y=0.995)
fig.tight_layout()
trace_png = OUT / f"{MEDIUM}_trace_live.png"
fig.savefig(trace_png, dpi=130)
plt.close(fig)
print(f"\nSaved trace : {trace_png}")

# ── 6. corner plot ────────────────────────────────────────────────────────────
fig = corner.corner(
    flat,
    labels=labels,
    truths=truths,
    truth_color="tab:red",
    quantiles=[0.16, 0.5, 0.84],
    show_titles=True,
    title_fmt=".3g",
    title_kwargs={"fontsize": 9},
    label_kwargs={"fontsize": 11},
)
fig.suptitle(
    f"{MEDIUM} posterior — {flat.shape[0]} samples "
    f"(red = stored reference)",
    fontsize=12,
)
corner_png = OUT / f"{MEDIUM}_corner_live.png"
fig.savefig(corner_png, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"Saved corner: {corner_png}")
