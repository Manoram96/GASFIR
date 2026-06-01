# scratch/

Personal / exploratory working files that are **not** part of the installable
`gasfir` package and are **not** covered by the test suite or CI. They are kept
in-repo for reference and reproducibility but may be out of date.

- `research/` — ad-hoc analysis scripts and notebooks (SFA/TDSE comparisons,
  uncertainty/emcee experiments, thesis plots, asymptotics checks).
- `scripts/` — developer utilities and retrieval demos:
  - `run_sio2_retrieval.py`, `run_diamond_retrieval.py` — end-to-end retrieval
    pipeline demos (run from anywhere; they resolve the repo root themselves).
  - `setup_dev.py`, `install_dev_version.py`, `release.py` — dev/release helpers.
  - `generate_docs.py` — legacy API-stub generator. **Do not run blindly**: the
    `docs/api/*.rst` files are now hand-maintained and this would overwrite them.

The package source lives in `src/gasfir/`; user-facing examples are in `docs/`.
