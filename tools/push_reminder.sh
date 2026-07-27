#!/usr/bin/env bash
# Friendly pre-push nudge (non-blocking) — reminds contributors to run the
# local checks before a push triggers the CI pipeline.
cat <<'MSG'

────────────────────────────────────────────────────────────────────
🔔  Heads-up before this push hits CI — quick local checks:

      black src tests && isort src tests     # auto-format (fixes lint)
      flake8 src tests                        # style
      pytest -m "not slow"                    # the test suite

    One-time: `pre-commit install` makes black/isort run on every commit,
    so formatting never breaks CI again.
────────────────────────────────────────────────────────────────────

MSG
exit 0
