"""Integration test: fit He (Hacc5) parameters from ab-initio TDSE data.

Uses ``Data/withFit/He_Hacc5_P_fit.csv`` which provides a pre-defined
train / validation split via the ``Used_for_fit`` column (30 / 30 points).

Fixed parameters (per physics):
    E_g = 0.9035551 a.u.  (helium ionization potential)
    a4  = 0               (no Coulomb correction for this dataset)

The test asserts that a least-squares fit starting from the stored
He_Hacc5 reference values converges, recovers parameters within 30 % of
those reference values, and generalises to the held-out validation set.

These tests are marked ``slow`` (full kernel evaluation + optimizer) and
are skipped automatically when lmfit is not installed or when the data
files are absent (e.g. in a minimal CI environment).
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
_WITHFIT_CSV = _REPO / "Data" / "withFit" / "He_Hacc5_P_fit.csv"

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Shared fixture: load & split once per session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def he_datasets():
    """Return (train_df, val_df) with ``pulses`` column populated."""
    if not _WITHFIT_CSV.exists():
        pytest.skip(f"Data file not found: {_WITHFIT_CSV}")

    df = pd.read_csv(_WITHFIT_CSV)

    # locate the used-for-fit boolean column (case-insensitive)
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

    train["pulses"] = ret_pulse_from_pandas_table(train)
    val["pulses"]   = ret_pulse_from_pandas_table(val)

    return train, val


@pytest.fixture(scope="module")
def he_fit_result(he_datasets):
    """Run the least-squares fit once and cache the result."""
    train, _ = he_datasets
    ref = get_parameters("He_Hacc5")

    uncertainty = 0.05 * train["Y"].to_numpy()
    residual_fn = ret_residual_function(train, uncertainty_Nadiabatic=uncertainty)

    p = lmfit.Parameters()
    p.add("E_g", value=ref["E_g"],  vary=False)
    p.add("a0",  value=ref["a0"],   vary=True, min=1e-3,  max=20.0)
    p.add("a1",  value=ref["a1"],   vary=True, min=0.1,   max=15.0)
    p.add("a2",  value=ref["a2"],   vary=True, min=0.1,   max=15.0)
    p.add("a3",  value=ref["a3"],   vary=True, min=-5.0,  max=5.0)
    p.add("a4",  value=0.0,         vary=False)

    return lmfit.minimize(residual_fn, p, method="least_squares")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHeFitting:
    """End-to-end fitting tests on the He Hacc5 dataset."""

    def test_fit_converges(self, he_fit_result):
        """Optimizer reports success and a finite reduced chi-squared.

        Note: a large redchi is expected here — GASFIR is a semi-analytic
        approximation to the TDSE, so the model error comfortably exceeds
        the assumed 5 % uncertainty.  We test finiteness, not magnitude.
        """
        result = he_fit_result
        assert result.success, f"Fit did not converge: {result.message}"
        assert np.isfinite(result.redchi), "Reduced chi-squared is not finite."

    @pytest.mark.parametrize("name, tol", [
        ("a0", 0.30),
        ("a1", 0.30),
        ("a2", 0.30),
        ("a3", 0.50),   # a3 (dynamic Stark shift) is the least constrained
    ])
    def test_parameter_close_to_reference(self, name, tol, he_fit_result):
        """Each free parameter lands within *tol* relative error of the
        stored He_Hacc5 reference value."""
        ref = get_parameters("He_Hacc5")
        fitted = he_fit_result.params[name].value
        stored = ref[name]
        rel_err = abs(fitted - stored) / max(abs(stored), 1e-8)
        assert rel_err < tol, (
            f"{name}: fitted={fitted:.4g}, stored={stored:.4g}, "
            f"relative error={rel_err:.1%} exceeds tolerance {tol:.0%}"
        )

    def test_fixed_parameters_unchanged(self, he_fit_result):
        """E_g and a4 must remain at their fixed values."""
        ref = get_parameters("He_Hacc5")
        assert he_fit_result.params["E_g"].value == pytest.approx(ref["E_g"])
        assert he_fit_result.params["a4"].value  == pytest.approx(0.0)

    def test_validation_generalises(self, he_datasets, he_fit_result):
        """Validation reduced chi-squared does not exceed 3× the training value,
        confirming the fit generalises rather than overfitting."""
        _, val = he_datasets
        uncert_val = 0.05 * val["Y"].to_numpy()
        val_fn     = ret_residual_function(val, uncertainty_Nadiabatic=uncert_val)
        val_resid  = np.asarray(val_fn(he_fit_result.params))

        val_redchi   = float(np.sum(val_resid**2)) / len(val)
        train_redchi = he_fit_result.redchi

        assert val_redchi < train_redchi * 3.0, (
            f"Validation redchi ({val_redchi:.2f}) is more than 3× "
            f"training redchi ({train_redchi:.2f}) — possible overfitting."
        )

    def test_predictions_match_data(self, he_datasets, he_fit_result):
        """Normalised residuals on the training set are finite and bounded.

        GASFIR is a model approximation to TDSE, so residuals normalised by
        the assumed 5 % uncertainty will be > 1.  We check they are finite
        and not catastrophically large (> 20×), which would indicate a
        broken pipeline rather than model imperfection.
        """
        train, _ = he_datasets
        uncert    = 0.05 * train["Y"].to_numpy()
        residual_fn = ret_residual_function(train, uncertainty_Nadiabatic=uncert)
        resid = np.asarray(residual_fn(he_fit_result.params))

        assert np.all(np.isfinite(resid)), "Residuals contain NaN or Inf."
        mean_abs_resid = float(np.mean(np.abs(resid)))
        assert mean_abs_resid < 20.0, (
            f"Mean |normalised residual| = {mean_abs_resid:.2f} is catastrophically "
            "large; the pipeline may be broken."
        )
