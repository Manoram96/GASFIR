"""Which functional of |E(omega)| stands in for "the wavelength"?

The n_T recipe needs a lambda to put in ``dT ~ lambda^0.41``.  Nominal carrier
wavelength works but only exists for an analytic cos^N pulse; a measured,
chirped or multi-colour waveform has no such number.  A spectral functional is
computable for any E(t) -- the question is *which* one, and the answer is
pinned by an already-measured fact:

    at fixed 800 nm, dT_required is constant to 3 % across 1-6 cycles.

So the right estimator must also be ~constant across that series.  The spectral
*edge* is not: omega_max/omega_0 runs 2.06 -> 1.18, which is why it mispredicted
by 13.6 %.  This scans cumulative-power percentiles to find one that is stable
for narrowband pulses -- and, being a percentile, still moves up correctly for a
genuinely broadband or two-colour field, where an edge would be noise-driven
and a centroid would under-resolve the blue component.

    PYTHONPATH=src python benchmarks/probe_spectral_estimator.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from probe_spectral_dT import spectrum  # noqa: E402

PERCENTILES = (50.0, 75.0, 90.0, 95.0, 99.0)
CYCLES = (1.0, 2.0, 3.0, 6.0)
WAVELS = (200.0, 400.0, 800.0, 1200.0)


def omega_percentile(w, Ew_norm, pct):
    """omega below which ``pct`` % of the spectral power lies."""
    power = Ew_norm ** 2
    c = np.cumsum(power)
    c = c / c[-1]
    return float(np.interp(pct / 100.0, c, w))


def peak_and_centroid(w, Ew_norm):
    power = Ew_norm ** 2
    return float(w[np.argmax(Ew_norm)]), float((w * power).sum() / power.sum())


def main() -> None:
    print("Target behaviour: the estimator must be CONSTANT across cycle count")
    print("at fixed wavelength, because dT_required is (0.2495-0.2576, 1.03x).\n")

    print("A. fixed 800 nm, varying cycles -- estimator / omega_0")
    hdr = f"  {'cycles':>6s} {'peak':>7s} {'centroid':>9s} "
    hdr += " ".join(f"{'p'+str(int(p)):>7s}" for p in PERCENTILES)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    cols = {k: [] for k in ["peak", "centroid"] + [f"p{int(p)}" for p in PERCENTILES]}
    for c in CYCLES:
        w, Ew, w0 = spectrum(800.0, c)
        pk, ct = peak_and_centroid(w, Ew)
        vals = [pk / w0, ct / w0] + [omega_percentile(w, Ew, p) / w0
                                     for p in PERCENTILES]
        for k, v in zip(cols, vals):
            cols[k].append(v)
        print(f"  {c:6.0f} " + " ".join(f"{v:7.3f}" for v in vals))

    print("\n  variation across 1-6 cycles (max/min; 1.00 = perfectly stable):")
    best, best_v = None, 1e9
    for k, v in cols.items():
        v = np.array(v)
        r = v.max() / v.min()
        flag = ""
        if r < best_v:
            best, best_v = k, r
        print(f"    {k:>9s}: {r:6.3f}{flag}")
    print(f"  most stable: {best} ({best_v:.3f}x)")

    print("\nB. does that estimator still track lambda across wavelengths?")
    print(f"  {'wavel':>7s} {'omega_0':>9s} {best:>10s} {'ratio':>8s} "
          f"{'implied lam':>12s}")
    for wl in WAVELS:
        w, Ew, w0 = spectrum(wl, 2.0)
        if best == "peak":
            est = peak_and_centroid(w, Ew)[0]
        elif best == "centroid":
            est = peak_and_centroid(w, Ew)[1]
        else:
            est = omega_percentile(w, Ew, float(best[1:]))
        print(f"  {wl:6.0f}n {w0:9.5f} {est:10.5f} {est/w0:8.3f} "
              f"{wl*w0/est:12.1f}")
    print("\n  A constant ratio here means the estimator is a faithful stand-in")
    print("  for nominal lambda on analytic pulses, while remaining defined")
    print("  for arbitrary E(t).")


if __name__ == "__main__":
    main()
