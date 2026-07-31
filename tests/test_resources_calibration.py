"""Memory-model calibration and cluster memory detection.

Every chunking decision scales with ``BYTES_PER_KERNEL_ELEMENT``, so when that
constant is wrong the whole execution plan is wrong in the same proportion --
and it was never measured, only counted from the source.  It has been caught
*under*-predicting, which is the direction that kills a job hours in.

Nothing here runs a kernel: the arithmetic is tested against known figures by
substituting the RSS reader, and the cgroup reader is pointed at a fake
filesystem.  That keeps the suite fast and, more importantly, keeps it from
allocating gigabytes while some other run is using the machine.
"""

from __future__ import annotations

import numpy as np
import pytest

from gasfir_jax import resources as R


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """No calibration or env override leaks between tests."""
    for var in ("GASFIR_JAX_BYTES_PER_ELEMENT", "GASFIR_JAX_MEM_BUDGET",
                "GASFIR_JAX_MEM_FRACTION", "GASFIR_JAX_PULSE_CHUNK",
                "GASFIR_JAX_OUTER_CHUNK", "SLURM_MEM_PER_NODE",
                "SLURM_MEM_PER_CPU"):
        monkeypatch.delenv(var, raising=False)
    R.set_bytes_per_element(None)
    yield
    R.set_bytes_per_element(None)


# --- the per-element constant ---------------------------------------------


def test_default_is_the_compiled_constant():
    assert R.get_bytes_per_element() == float(R.BYTES_PER_KERNEL_ELEMENT)


def test_calibration_overrides_the_default():
    R.set_bytes_per_element(512.0)
    assert R.get_bytes_per_element() == 512.0
    R.set_bytes_per_element(None)
    assert R.get_bytes_per_element() == float(R.BYTES_PER_KERNEL_ELEMENT)


def test_env_var_beats_calibration(monkeypatch):
    """An explicit override is the operator's decision and must win."""
    R.set_bytes_per_element(512.0)
    monkeypatch.setenv("GASFIR_JAX_BYTES_PER_ELEMENT", "99")
    assert R.get_bytes_per_element() == 99.0


def test_planners_use_the_calibrated_value():
    prof = R.SystemProfile(platform="cpu", n_devices=1, n_processes=1, cores=8,
                           memory_bytes=8_000_000_000, source="test")
    ge = 1_000_000
    R.set_bytes_per_element(100.0)
    wide = R.plan_kernel(ge, 64, profile=prof).slots
    R.set_bytes_per_element(400.0)
    narrow = R.plan_kernel(ge, 64, profile=prof).slots
    # Four times the cost per element must buy a quarter of the slots.
    assert narrow == wide // 4 and narrow >= 1


def test_calibration_can_flip_the_jacobian_decision():
    prof = R.SystemProfile(platform="cpu", n_devices=1, n_processes=1, cores=8,
                           memory_bytes=4_000_000_000, source="test")
    ge, n_free = 1_000_000, 5
    R.set_bytes_per_element(100.0)          # batched = 1e6*100*6 = 0.6 GB
    assert R.jacobian_mode(ge, n_free, profile=prof)[0] == "batched"
    R.set_bytes_per_element(1000.0)         # batched = 6 GB > 4 GB
    assert R.jacobian_mode(ge, n_free, profile=prof)[0] == "columnwise"


# --- peak RSS sampling -----------------------------------------------------


def test_peak_rss_sees_a_transient(monkeypatch):
    """A before/after read cannot see an allocation that is freed inside the
    call; the sampling thread must."""
    seq = iter([100, 100, 900, 900, 100, 100, 100, 100])
    monkeypatch.setattr(R, "_current_rss", lambda: next(seq, 100))
    result, peak = R.peak_rss_while(lambda: "done", poll_s=0.001)
    assert result == "done"
    assert peak >= 900


def test_peak_rss_returns_the_result_even_without_psutil(monkeypatch):
    monkeypatch.setattr(R, "_current_rss", lambda: 0)
    result, peak = R.peak_rss_while(lambda: 42)
    assert result == 42 and peak == 0


def test_peak_rss_propagates_probe_errors(monkeypatch):
    monkeypatch.setattr(R, "_current_rss", lambda: 100)

    def boom():
        raise RuntimeError("probe failed")

    with pytest.raises(RuntimeError, match="probe failed"):
        R.peak_rss_while(boom)


# --- the calibration itself ------------------------------------------------


def _fake_measurement(monkeypatch, baseline, peak):
    monkeypatch.setattr(R, "_current_rss", lambda: baseline)
    monkeypatch.setattr(R, "peak_rss_while", lambda fn, **kw: (fn(), peak))


def test_calibration_arithmetic(monkeypatch):
    ge, tang, safety = 1_000_000, 0, 1.25
    baseline, peak = 500_000_000, 500_000_000 + 300_000_000
    _fake_measurement(monkeypatch, baseline, peak)
    calls = []
    cal = R.calibrate_bytes_per_element(lambda: calls.append(1), ge,
                                        n_tangents=tang, safety=safety,
                                        verbose=False)
    # (peak - baseline) / (grid_elements * (1 + tangents)) * safety
    assert cal.bytes_per_element == pytest.approx(300.0 * safety)
    assert R.get_bytes_per_element() == pytest.approx(300.0 * safety)
    assert cal.applied and cal.previous == float(R.BYTES_PER_KERNEL_ELEMENT)
    # Called twice: once to compile and discard, once measured.
    assert len(calls) == 2


def test_calibration_divides_by_the_tangent_count(monkeypatch):
    _fake_measurement(monkeypatch, 0, 600_000_000)
    cal = R.calibrate_bytes_per_element(lambda: None, 1_000_000, n_tangents=2,
                                        safety=1.0, verbose=False)
    assert cal.bytes_per_element == pytest.approx(200.0)   # 600 / (1 + 2)


def test_calibration_can_decline_to_apply(monkeypatch):
    _fake_measurement(monkeypatch, 0, 300_000_000)
    cal = R.calibrate_bytes_per_element(lambda: None, 1_000_000, safety=1.0,
                                        apply=False, verbose=False)
    assert not cal.applied
    assert R.get_bytes_per_element() == float(R.BYTES_PER_KERNEL_ELEMENT)


@pytest.mark.parametrize("peak", [0, 400_000_000])
def test_nonpositive_measurement_is_discarded(monkeypatch, peak):
    """The allocator can return memory to a pool between samples, giving a peak
    at or below baseline.  Trusting that would set the cost to ~0 and plan an
    unbounded chunk, which is precisely the failure to avoid."""
    _fake_measurement(monkeypatch, 500_000_000, peak)
    cal = R.calibrate_bytes_per_element(lambda: None, 1_000_000, verbose=False)
    assert not cal.applied
    assert cal.bytes_per_element == float(R.BYTES_PER_KERNEL_ELEMENT)
    assert R.get_bytes_per_element() == float(R.BYTES_PER_KERNEL_ELEMENT)


def test_calibration_describe_mentions_the_change(monkeypatch):
    _fake_measurement(monkeypatch, 0, 512_000_000)
    cal = R.calibrate_bytes_per_element(lambda: None, 1_000_000, safety=1.0,
                                        verbose=False)
    text = cal.describe()
    assert "512" in text and "B/element" in text


# --- cgroup detection ------------------------------------------------------


def _cgroup_v2(tmp_path, rel="job_1234/step_0", **files):
    root = tmp_path / "cgroup"
    (root / rel).mkdir(parents=True)
    for name, value in files.items():
        path = root / name.replace("|", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    proc = tmp_path / "self_cgroup"
    proc.write_text(f"0::/{rel}\n")
    return str(root), str(proc)


def test_cgroup_v2_leaf_limit(tmp_path):
    root, proc = _cgroup_v2(tmp_path,
                            **{"job_1234|step_0|memory.max": "8589934592"})
    assert R._cgroup_memory_limit(root, proc) == 8589934592


def test_cgroup_v2_limit_on_an_ancestor(tmp_path):
    """SLURM commonly sets the limit on the job, not the step."""
    root, proc = _cgroup_v2(tmp_path,
                            **{"job_1234|memory.max": "4294967296"})
    assert R._cgroup_memory_limit(root, proc) == 4294967296


def test_cgroup_v2_takes_the_tightest_limit(tmp_path):
    root, proc = _cgroup_v2(tmp_path, **{
        "job_1234|memory.max": "8589934592",
        "job_1234|step_0|memory.max": "2147483648",
    })
    assert R._cgroup_memory_limit(root, proc) == 2147483648


def test_cgroup_max_means_unlimited(tmp_path):
    root, proc = _cgroup_v2(tmp_path,
                            **{"job_1234|step_0|memory.max": "max"})
    assert R._cgroup_memory_limit(root, proc) is None


def test_cgroup_v1_limit(tmp_path):
    root, proc = _cgroup_v2(
        tmp_path, **{"memory|memory.limit_in_bytes": "1073741824"})
    assert R._cgroup_memory_limit(root, proc) == 1073741824


def test_cgroup_v1_unlimited_sentinel_is_ignored(tmp_path):
    """v1 signals unlimited with a value near 2**63, not with a word."""
    root, proc = _cgroup_v2(
        tmp_path, **{"memory|memory.limit_in_bytes": str(2 ** 63 - 4096)})
    assert R._cgroup_memory_limit(root, proc) is None


def test_cgroup_garbage_is_ignored(tmp_path):
    root, proc = _cgroup_v2(tmp_path,
                            **{"job_1234|step_0|memory.max": "not-a-number"})
    assert R._cgroup_memory_limit(root, proc) is None


def test_no_cgroup_filesystem(tmp_path):
    """The normal case on macOS."""
    assert R._cgroup_memory_limit(str(tmp_path / "nope"),
                                  str(tmp_path / "also-nope")) is None


def test_cgroup_binds_over_node_memory(tmp_path, monkeypatch):
    """The point of the whole exercise: an 8 GB cgroup on a huge node.

    Without this, a job limited to 8 GB on a 512 GB node budgets from the node's
    free memory and is killed long before it notices.
    """
    root, proc = _cgroup_v2(tmp_path,
                            **{"job_1234|step_0|memory.max": "8589934592"})
    # Point the real reader at the fake filesystem, rather than stubbing it out,
    # so this exercises the parsing as well as the precedence.
    real = R._cgroup_memory_limit
    monkeypatch.setattr(R, "_cgroup_memory_limit",
                        lambda *a, **k: real(root, proc))

    class FakeVM:
        available = 512 * 2 ** 30

    import sys
    import types
    fake = types.ModuleType("psutil")
    fake.virtual_memory = lambda: FakeVM()
    monkeypatch.setitem(sys.modules, "psutil", fake)

    mem, source = R._detect_memory("cpu", [], 1)
    assert source == "cgroup memory limit"
    assert mem == int(8589934592 * R.AVAILABLE_FRACTION)
    assert mem < FakeVM.available


def test_node_memory_used_when_no_cgroup(monkeypatch):
    monkeypatch.setattr(R, "_cgroup_memory_limit", lambda *a, **k: None)

    class FakeVM:
        available = 32 * 2 ** 30

    import sys
    import types
    fake = types.ModuleType("psutil")
    fake.virtual_memory = lambda: FakeVM()
    monkeypatch.setitem(sys.modules, "psutil", fake)

    mem, source = R._detect_memory("cpu", [], 1)
    assert source == "psutil available memory"
    assert mem == int(FakeVM.available * R.AVAILABLE_FRACTION)


def test_slurm_still_takes_precedence(monkeypatch):
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "16384")     # MB
    monkeypatch.setattr(R, "_cgroup_memory_limit", lambda *a, **k: 1)
    mem, source = R._detect_memory("cpu", [], 1)
    assert source == "SLURM_MEM_PER_NODE"
    assert mem == int(16384 * 1024 * 1024 * R.DEFAULT_MEMORY_FRACTION)


def test_explicit_budget_beats_everything(monkeypatch):
    monkeypatch.setenv("GASFIR_JAX_MEM_BUDGET", "2500000000")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "16384")
    mem, source = R._detect_memory("cpu", [], 1)
    assert (mem, source) == (2500000000, "GASFIR_JAX_MEM_BUDGET")
