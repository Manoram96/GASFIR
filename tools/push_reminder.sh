#!/usr/bin/env bash
# Pre-push reminder (non-blocking): the checks CI runs, to run locally first.
cat <<'MSG'

Before this push reaches CI, run the same checks locally:

    black src tests benchmarks docs && isort src tests benchmarks docs
    flake8 src tests benchmarks
    mypy
    pytest -m "not slow"

MSG
exit 0
