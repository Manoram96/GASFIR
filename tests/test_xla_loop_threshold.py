"""The XLA small-loop threshold gasfir sets under jax 0.12.

jax 0.12 runs every compiled loop body on one CPU core unless
``xla_cpu_small_while_loop_byte_threshold`` is set back to 1024 bytes;
``benchmarks/RESULTS_jax_loop_threads.md`` has the measurements.  These tests
check how :func:`gasfir.resources.keep_loops_parallel` edits ``XLA_FLAGS``,
and that importing gasfir set it for this process.
"""

import os
from importlib.metadata import version

import pytest

from gasfir import resources
from gasfir.resources import LOOP_THRESHOLD_OPTION, keep_loops_parallel

OPTION = f"{LOOP_THRESHOLD_OPTION}=1024"


@pytest.fixture
def jaxlib(monkeypatch):
    """Pretend a given jaxlib ``(major, minor)`` is installed."""

    def set_version(v):
        monkeypatch.setattr(resources, "_jaxlib_version", lambda: v)

    return set_version


def _run(monkeypatch, flags):
    if flags is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", flags)
    added = keep_loops_parallel(force=True)
    return added, os.environ.get("XLA_FLAGS")


def test_adds_the_option_under_jax_012(monkeypatch, jaxlib):
    jaxlib((0, 12))
    added, flags = _run(monkeypatch, None)
    assert added == OPTION
    assert flags == f"--xla_backend_extra_options={OPTION}"


def test_keeps_other_flags(monkeypatch, jaxlib):
    jaxlib((0, 13))
    _, flags = _run(monkeypatch, "--xla_cpu_enable_fast_math=true")
    assert flags == (
        f"--xla_cpu_enable_fast_math=true --xla_backend_extra_options={OPTION}"
    )


@pytest.mark.parametrize("old", [(0, 11), (0, 4), None])
def test_leaves_older_jaxlib_alone(monkeypatch, jaxlib, old):
    """Older XLA already uses 1024, or lacks the option and would abort on it."""
    jaxlib(old)
    added, flags = _run(monkeypatch, "--xla_cpu_enable_fast_math=true")
    assert added is None
    assert flags == "--xla_cpu_enable_fast_math=true"


def test_a_value_of_your_own_wins(monkeypatch, jaxlib):
    jaxlib((0, 12))
    mine = f"--xla_backend_extra_options={LOOP_THRESHOLD_OPTION}=65536"
    added, flags = _run(monkeypatch, mine)
    assert added is None
    assert flags == mine


@pytest.mark.parametrize(
    "existing, expected",
    [
        (
            "--xla_backend_extra_options=a=1",
            f"--xla_backend_extra_options=a=1,{OPTION}",
        ),
        ("--xla_backend_extra_options=", f"--xla_backend_extra_options={OPTION}"),
        (
            "--xla_backend_extra_options=a=1 --x=1 --xla_backend_extra_options=b=2",
            "--xla_backend_extra_options=a=1 --x=1 "
            f"--xla_backend_extra_options=b=2,{OPTION}",
        ),
    ],
)
def test_joins_an_existing_extra_options_entry(monkeypatch, jaxlib, existing, expected):
    """XLA keeps only the last entry, so a second one would drop the user's."""
    jaxlib((0, 12))
    _, flags = _run(monkeypatch, existing)
    assert flags == expected


def test_import_set_it_for_this_process():
    major, minor = (int(p) for p in version("jaxlib").split(".")[:2])
    flags = os.environ.get("XLA_FLAGS", "")
    if (major, minor) >= (0, 12):
        assert LOOP_THRESHOLD_OPTION in flags
    else:
        assert LOOP_THRESHOLD_OPTION not in flags
