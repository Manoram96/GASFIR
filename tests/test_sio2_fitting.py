"""Integration test: fit SiO2 (Ulmic) parameters from ab-initio data.

Uses ``Data/withFit/SiO2_ulmic_P_fit.csv`` which provides a pre-defined
train / validation split via the ``Used_for_fit`` column (38 / 38 points).

Key differences from the atomic-gas tests:

* **Solid-state system** — SiO2 has a band gap E_g = 0.346 a.u. and a
  non-trivial effective mass m_eff = 0.235.  Both are free parameters for
  crystals (unlike atomic/molecular fits where E_g is fixed).
* **a0_per_au3** — the stored parameter is volumetric (per a.u.³); for
  the kernel it must be converted to a0 = a0_per_au3 × lattice_constant_au³.
  With lattice_constant_au = 1.0 this is numerically the same value.
* ``ret_electron_density=True`` — Y is the electron density (n_e column),
  not the ionisation probability.
* a4 = 0 fixed (no Coulomb correction for solids in this dataset).

Expected fit quality (calibrated on this dataset):
    redchi ≈ 0.57  (fits within the assumed 5 % uncertainty)
    E_g:   < 2 %,  m_eff: < 5 %
    a0/a2/a3: < 25 %,  a1: < 50 % (stored value is a rough guess)

These tests are marked ``slow`` and skipped when lmfit is not installed
or when the data files are absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

lmfit = pytest.importorskip(
    "lmfit",
    reason="lmfit not installed — run `pip install gasfir[retrieval]`",
)

from gasfir import get_parameters
from gasfir.fitting import ret_residual_function
from gasfir.pulse import ret_pulse_from_pandas_table

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = Path(__file__).parent.parent
_WITHFIT_CSV = _REPO / "Data" / "withFit" / "SiO2_ulmic_P_fit.csv"

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _a0_from_ref(ref: dict) -> float:
    """Convert volumetric a0_per_au3 to the scalar a0 expected by the kernel."""
    return ref["a0_per_au3"] * ref["lattice_constant_au"] ** 3


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sio2_datasets():
    """Return ``(train_df, val_df)`` with ``pulses`` column populated."""
    if not _WITHFIT_CSV.exists():
        pytest.skip(f"Data file not found: {_WITHFIT_CSV}")

    df = pd.read_csv(_WITHFIT_CSV)

    fit_col = next(
        (c for c in df.columns if "used" in c.lower() and "fit" in c.lower()),
        None,
    )
    if fit_col is None:
        pytest.skip("No 'used_for_fit' column found in the CSV.")

    train = df[df[fit_col] == True].copy().reset_index(drop=True)
    val   = df[df[fit_col] == False].copy().reset_index(drop=True)

    assert len(train) > 0, "Training set is empty."
    assert len(val)   > 0, "Validation set is empty."

    for split in (train, val):
        if "pulses" in split.columns:
            split.drop(columns=["pulses"], inplace=True)

    train["pulses"] = ret_pulse_from_pandas_table(train)
    val["pulses"]   = ret_pulse_from_pandas_table(val)

    return train, val


@pytest.fixture(scope="module")
def sio2_fit_result(sio2_datasets):
    """Run the least-squares fit once and cache the result."""
    train, _ = sio2_datasets
    ref = get_parameters("SiO2_Ulmic")
    a0  = _a0_from_ref(ref)

    # Clip near-zero Y values before computing 5 % relative uncertainty
    uncertainty = 0.05 * np.maximum(train["Y"].to_numpy(), 1e-15)
    residual_fn = ret_residual_function(
        train,
        uncertainty_Nadiabatic=uncertainty,
        ret_electron_density=True,
    )

    p = lmfit.Parameters()
    # Crystal: E_g and m_eff are free (unlike atomic fits where E_g is fixed)
    p.add("E_g",  value=ref["E_g"],   vary=True, min=0.05,  max=1.0)
    p.add("m_eff",value=ref["m_eff"], vary=True, min=0.01,  max=2.0)
    p.add("a0",   value=a0,           vary=True, min=1e-6,  max=1.0)
    p.add("a1",   value=ref["a1"],    vary=True, min=0.1,   max=10.0)
    p.add("a2",   value=ref["a2"],    vary=True, min=0.01,  max=10.0)
    p.add("a3",   value=ref["a3"],    vary=True, min=-20.0, max=5.0)
    p.add("a4",   value=0.0,          vary=False)

    return lmfit.minimize(residual_fn, p, method="least_squares")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSiO2Fitting:
    """End-to-end fitting tests on the SiO2 Ulmic dataset."""

    def test_fit_converges(self, sio2_fit_result):
        """Optimizer reports success and a good reduced chi-squared.

        For SiO2 the GASFIR model fits within the 5 % assumed uncertainty
        (redchi < 1), so we use a tight upper bound of 5 here.
        """
        result = sio2_fit_result
        assert result.success, f"Fit did not converge: {result.message}"
        assert np.isfinite(result.redchi), "Reduced chi-squared is not finite."
        assert result.redchi < 5.0, (
            f"Reduced chi-squared {result.redchi:.2f} is unexpectedly large."
        )

    @pytest.mark.parametrize("name, tol", [
        ("E_g",   0.05),   # band gap tightly constrained: < 2 % expected
        ("m_eff", 0.10),   # effective mass: < 5 % expected
        ("a0",    0.25),
        ("a1",    0.50),   # tunneling time constant: loosest parameter
        ("a2",    0.25),
        ("a3",    0.30),
    ])
    def test_parameter_close_to_reference(self, name, tol, sio2_fit_result):
        """Each free parameter lands within *tol* relative error of the
        stored SiO2_Ulmic reference value."""
        ref = get_parameters("SiO2_Ulmic")
        stored = _a0_from_ref(ref) if name == "a0" else ref[name]
        fitted = sio2_fit_result.params[name].value
        rel_err = abs(fitted - stored) / max(abs(stored), 1e-10)
        assert rel_err < tol, (
            f"{name}: fitted={fitted:.4g}, stored={stored:.4g}, "
            f"relative error={rel_err:.1%} exceeds tolerance {tol:.0%}"
        )

    def test_fixed_parameter_unchanged(self, sio2_fit_result):
        """a4 must remain at its fixed value of 0."""
        assert sio2_fit_result.params["a4"].value == pytest.approx(0.0)

    def test_validation_generalises(self, sio2_datasets, sio2_fit_result):
        """Validation reduced chi-squared does not exceed 3× the training value."""
        _, val = sio2_datasets
        uncert_val = 0.05 * np.maximum(val["Y"].to_numpy(), 1e-15)
        val_fn     = ret_residual_function(
            val,
            uncertainty_Nadiabatic=uncert_val,
            ret_electron_density=True,
        )
        val_resid  = np.asarray(val_fn(sio2_fit_result.params))

        val_redchi   = float(np.sum(val_resid**2)) / len(val)
        train_redchi = sio2_fit_result.redchi

        assert val_redchi < train_redchi * 3.0, (
            f"Validation redchi ({val_redchi:.2f}) is more than 3× "
            f"training redchi ({train_redchi:.2f}) — possible overfitting."
        )

    def test_predictions_finite(self, sio2_datasets, sio2_fit_result):
        """Residuals on the training set are all finite."""
        train, _ = sio2_datasets
        uncert      = 0.05 * np.maximum(train["Y"].to_numpy(), 1e-15)
        residual_fn = ret_residual_function(
            train,
            uncertainty_Nadiabatic=uncert,
            ret_electron_density=True,
        )
        resid = np.asarray(residual_fn(sio2_fit_result.params))
        assert np.all(np.isfinite(resid)), "Residuals contain NaN or Inf."
        mean_abs_resid = float(np.mean(np.abs(resid)))
        assert mean_abs_resid < 20.0, (
            f"Mean |normalised residual| = {mean_abs_resid:.2f} is "
            "catastrophically large; the pipeline may be broken."
        )
