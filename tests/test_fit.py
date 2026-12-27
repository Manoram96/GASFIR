"""fit(): pulses and yields in, a fitted parameter set out; load_yields."""

import numpy as np
import pandas as pd
import pytest

from gasfir import create_pulse, probability_from_pulse
from gasfir.datasets import build_dataset, envelope_power, load_yields
from gasfir.parameter_sets import get_parameters
from gasfir.retrieval import RetrievalConfig, fit


def _pulses():
    return [
        create_pulse(w, i, 0.0, 2.0) for w in (600.0, 800.0) for i in (8e13, 1.5e14)
    ]


def _config():
    return RetrievalConfig(verbose=False)


#: The fits below check numbers, not files.
NO_FILES = dict(report=False)


# --- the table loader ------------------------------------------------------


@pytest.mark.parametrize(
    "shape, N",
    [("cos8", 8), ("cos4", 4), ("COS2", 2), ("Acos8", 8), (None, 8), (np.nan, 8)],
)
def test_envelope_power_reads_cosN(shape, N):
    assert envelope_power(shape) == N


def test_envelope_power_rejects_other_shapes():
    with pytest.raises(ValueError, match="cosN"):
        envelope_power("gauss")


def test_load_yields_reads_the_shape_column_and_drops_missing_yields():
    table = pd.DataFrame(
        {
            "wavel": [800.0, 800.0, 800.0],
            "intens": [1e14, 1e14, 1e14],
            "cep": [0.0, 0.0, 0.0],
            "FWHM_OC": [2.0, 2.0, 2.0],
            "shape": ["cos4", None, "cos8"],
            "Y": [1e-2, 2e-2, np.nan],
        }
    )
    pulses, Y = load_yields(table)
    assert [p.N for p in pulses] == [4, 8]
    np.testing.assert_allclose(Y, [1e-2, 2e-2])


def test_load_yields_without_a_shape_column_uses_cos8():
    table = pd.DataFrame(
        {
            "wavel": [800.0],
            "intens": [1e14],
            "cep": [0.0],
            "FWHM_OC": [2.0],
            "Y": [1e-2],
        }
    )
    (pulse,), _ = load_yields(table)
    assert pulse.N == 8


def test_build_dataset_takes_absolute_sigma():
    pulses = _pulses()[:2]
    ds = build_dataset(pulses, target=[1e-2, 2e-2], sigma=[1e-4, 5e-4])
    np.testing.assert_allclose(np.asarray(ds.sigma), [1e-4, 5e-4])
    with pytest.raises(ValueError, match="positive"):
        build_dataset(pulses, target=[1e-2, 2e-2], sigma=[1e-4, 0.0])


# --- fit ---------------------------------------------------------------------


def _yields(pulses, name):
    return np.array([float(probability_from_pulse(p, name)) for p in pulses])


def test_fit_recovers_a_published_set_from_its_own_yields():
    pulses = _pulses()
    Y = _yields(pulses, "H_diabatic")
    ref = get_parameters("H_diabatic").values
    res = fit(
        pulses,
        Y,
        "H_diabatic",
        start={"a0": 5.0, "a2": 3.0, "a3": 2.5},
        fixed=["E_g", "a1", "a4"],
        config=_config(),
        phases="local",
        **NO_FILES,
    )
    assert res.var_names == ["a0", "a2", "a3"]
    for k in res.var_names:
        assert res.params[k].value == pytest.approx(ref[k], rel=2e-3)


def test_log_a0_reports_a0_with_the_error_bar_converted():
    pulses = _pulses()
    Y = _yields(pulses, "H_diabatic")
    kw = dict(
        start={"a0": 5.0, "a2": 3.0, "a3": 2.5},
        fixed=["E_g", "a1", "a4"],
        config=_config(),
        phases="local",
        **NO_FILES,
    )
    lin = fit(pulses, Y, "H_diabatic", **kw)
    log = fit(pulses, Y, "H_diabatic", log_a0=True, **kw)
    assert "log10_a0" not in log.params and log.var_names[0] == "a0"
    assert log.params["a0"].value == pytest.approx(lin.params["a0"].value, rel=1e-4)
    assert log.params["a0"].stderr == pytest.approx(lin.params["a0"].stderr, rel=0.05)


def test_fit_of_a_solid_uses_the_electron_density():
    pulses = [create_pulse(800.0, i, 0.0, 2.0) for i in (1e14, 2e14, 3e14)]
    Y = _yields(pulses, "SiO2_Ulmic")  # n_e per atom: solids return it by default
    ref = get_parameters("SiO2_Ulmic").values
    res = fit(
        pulses,
        Y,
        "SiO2_Ulmic",
        start={"a0": 1.0},
        fixed=["E_g", "a1", "a2", "a3", "a4"],
        config=_config(),
        phases="local",
        **NO_FILES,
    )
    assert res.params["a0"].value == pytest.approx(ref["a0"], rel=2e-3)


def test_fit_checks_its_input():
    pulses = _pulses()
    with pytest.raises(ValueError, match="yields"):
        fit(pulses, [1e-2], "H_diabatic", phases="local", **NO_FILES)
    with pytest.raises(ValueError, match="E_g"):
        fit(pulses, np.ones(4) * 1e-2, "MyNewMedium", phases="local", **NO_FILES)


# --- validation and the report ---------------------------------------------------


def test_validation_and_report_of_a_published_set(tmp_path):
    """phases="" evaluates the set as it is; the held-out pulses are predicted."""
    pulses = _pulses()
    held = [create_pulse(700.0, 1e14, 0.0, n) for n in (1.0, 3.0)]
    Y, Y_held = _yields(pulses, "H_diabatic"), _yields(held, "H_diabatic")
    res = fit(
        pulses,
        Y,
        "H_diabatic",
        phases="",
        validation=(held, Y_held),
        config=RetrievalConfig(output_dir=str(tmp_path)),
    )
    # a shared grid moves the yields by ~1e-5 against one grid per pulse
    np.testing.assert_allclose(res.predictions["P"], Y, rtol=1e-4)
    np.testing.assert_allclose(res.val_predictions["P"], Y_held, rtol=1e-4)
    stats = res.val_stats
    assert stats["All validation"]["N"] == 2
    assert stats["All validation"]["rms_rel_pct"] < 1e-2
    assert {"FWHM = 1 cycles", "FWHM = 3 cycles"} <= set(stats)
    tex = (tmp_path / "H_diabatic_fit_summary.tex").read_text()
    assert "Training data (baseline)" in tex and "All validation" in tex
    assert (tmp_path / "H_diabatic_result.json").exists()
    pytest.importorskip("matplotlib")
    assert (tmp_path / "H_diabatic_error_map.pdf").exists()


def test_report_draws_the_corner_and_trace_plots_after_sampling(tmp_path):
    pytest.importorskip("corner")
    from gasfir.retrieval import Parameters, RetrievalResult, write_fit_report

    rng = np.random.default_rng(0)
    params = Parameters()
    params.add("a0", 6.5, min=0.1, max=100.0)
    params.add("a2", 3.4, min=-5.0, max=20.0)
    chain = rng.normal([6.5, 3.4], 0.1, size=(50, 8, 2))
    res = RetrievalResult(
        params=params,
        var_names=["a0", "a2"],
        covar=np.diag([0.01, 0.01]),
        flat_samples=chain.reshape(-1, 2),
        chain=chain,
    )
    written = write_fit_report(res, tmp_path, "toy")
    assert {"json", "corner", "trace", "summary"} <= set(written)
    tex = (tmp_path / "toy_fit_summary.tex").read_text()
    assert "toy_publication_corner.pdf" in tex and "toy_trace.pdf" in tex
    assert r"\mathbf{1}" in tex  # the correlation matrix
