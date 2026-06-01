"""Integration test: fit Ar (SAE) parameters from ab-initio TDSE data.

Uses ``Data/withFit/Ar_SAE_P_fit.csv`` which provides a pre-defined
train / validation split via the ``Used_for_fit`` column (51 / 3854 points).

Key differences from the He test:

* Argon (E_g = 0.5791543 a.u.) — different ionization potential.
* ``ret_electron_density=True`` — the target quantity Y is the ionisation
  integral (∫ rate dt), which can exceed 1 for long / intense pulses.
  Probabilities would be obtained via P = 1 − exp(−Y).
* Pulses are reconstructed from the ``fwhmau`` column (FWHM in atomic
  units), since the ``FWHM_OC`` column is also present and takes precedence
  via ``ret_pulse_from_pandas_table``.
* Stored reference values (a0=14, a1=4, a2=3.2, a3=3.5) are rounded
  starting guesses rather than MCMC posteriors, so parameter-recovery
  tolerances are set at 30 % (a3: 40 %).

Fixed parameters:
    E_g = 0.5791543 a.u.  (argon SAE ionization potential)
    a4  = 0               (no Coulomb correction)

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
_WITHFIT_CSV = _REPO / "Data" / "withFit" / "Ar_SAE_P_fit.csv"

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ar_datasets():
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
    val = df[df[fit_col] == False].copy().reset_index(drop=True)

    assert len(train) > 0, "Training set is empty."
    assert len(val) > 0, "Validation set is empty."

    # Drop the stale serialised-object 'pulses' column if present; reconstruct
    # from wavel/intens/cep/FWHM_OC (or fwhmau) via the proper factory.
    for split in (train, val):
        if "pulses" in split.columns:
            split.drop(columns=["pulses"], inplace=True)

    train["pulses"] = ret_pulse_from_pandas_table(train)
    val["pulses"] = ret_pulse_from_pandas_table(val)

    return train, val


@pytest.fixture(scope="module")
def ar_fit_result(ar_datasets):
    """Run the least-squares fit once and cache the result."""
    train, _ = ar_datasets
    ref = get_parameters("Ar_SAE")

    uncertainty = 0.05 * train["Y"].to_numpy()
    residual_fn = ret_residual_function(
        train,
        uncertainty_Nadiabatic=uncertainty,
        ret_electron_density=True,  # Y is electron density, not probability
    )

    p = lmfit.Parameters()
    p.add("E_g", value=ref["E_g"], vary=False)
    p.add("a0", value=ref["a0"], vary=True, min=1e-3, max=100.0)
    p.add("a1", value=ref["a1"], vary=True, min=0.1, max=20.0)
    p.add("a2", value=ref["a2"], vary=True, min=0.1, max=20.0)
    p.add("a3", value=ref["a3"], vary=True, min=-10.0, max=10.0)
    p.add("a4", value=0.0, vary=False)

    return lmfit.minimize(residual_fn, p, method="least_squares")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestArFitting:
    """End-to-end fitting tests on the Ar SAE dataset."""

    def test_fit_converges(self, ar_fit_result):
        """Optimizer reports success and a finite reduced chi-squared.

        Note: a large redchi is expected — GASFIR is a semi-analytic
        approximation to the SAE-TDSE, so model error exceeds the
        assumed 5 % uncertainty.
        """
        result = ar_fit_result
        assert result.success, f"Fit did not converge: {result.message}"
        assert np.isfinite(result.redchi), "Reduced chi-squared is not finite."

    @pytest.mark.parametrize(
        "name, tol",
        [
            ("a0", 0.30),
            ("a1", 0.30),
            ("a2", 0.30),
            ("a3", 0.40),  # a3 is the least constrained parameter
        ],
    )
    def test_parameter_close_to_reference(self, name, tol, ar_fit_result):
        """Each free parameter lands within *tol* relative error of the
        stored Ar_SAE reference value."""
        ref = get_parameters("Ar_SAE")
        fitted = ar_fit_result.params[name].value
        stored = ref[name]
        rel_err = abs(fitted - stored) / max(abs(stored), 1e-8)
        assert rel_err < tol, (
            f"{name}: fitted={fitted:.4g}, stored={stored:.4g}, "
            f"relative error={rel_err:.1%} exceeds tolerance {tol:.0%}"
        )

    def test_fixed_parameters_unchanged(self, ar_fit_result):
        """E_g and a4 must remain at their fixed values."""
        ref = get_parameters("Ar_SAE")
        assert ar_fit_result.params["E_g"].value == pytest.approx(ref["E_g"])
        assert ar_fit_result.params["a4"].value == pytest.approx(0.0)

    def test_validation_generalises(self, ar_datasets, ar_fit_result):
        """Validation reduced chi-squared does not exceed 3× the training value."""
        _, val = ar_datasets

        # Subsample validation set to keep the test fast (51 → 200 points)
        val_sample = val.sample(n=min(200, len(val)), random_state=42).reset_index(
            drop=True
        )

        uncert_val = 0.05 * val_sample["Y"].to_numpy()
        val_fn = ret_residual_function(
            val_sample,
            uncertainty_Nadiabatic=uncert_val,
            ret_electron_density=True,
        )
        val_resid = np.asarray(val_fn(ar_fit_result.params))

        val_redchi = float(np.sum(val_resid**2)) / len(val_sample)
        train_redchi = ar_fit_result.redchi

        assert val_redchi < train_redchi * 3.0, (
            f"Validation redchi ({val_redchi:.2f}) is more than 3× "
            f"training redchi ({train_redchi:.2f}) — possible overfitting."
        )

    def test_predictions_finite(self, ar_datasets, ar_fit_result):
        """Residuals on the training set are all finite."""
        train, _ = ar_datasets
        uncert = 0.05 * train["Y"].to_numpy()
        residual_fn = ret_residual_function(
            train,
            uncertainty_Nadiabatic=uncert,
            ret_electron_density=True,
        )
        resid = np.asarray(residual_fn(ar_fit_result.params))
        assert np.all(np.isfinite(resid)), "Residuals contain NaN or Inf."
        mean_abs_resid = float(np.mean(np.abs(resid)))
        assert mean_abs_resid < 20.0, (
            f"Mean |normalised residual| = {mean_abs_resid:.2f} is "
            "catastrophically large; the pipeline may be broken."
        )
