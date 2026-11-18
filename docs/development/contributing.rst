Contributing
============

We welcome contributions via merge requests on GitLab:
https://gitlab.mpcdf.mpg.de/gaf/gasfir.

Workflow
--------

1. Fork the repository and create a feature branch from ``main``::

       git checkout -b feature/my-feature

2. Install the development environment::

       conda env create -f environment.yml
       conda activate gasfir
       pip install -e ".[dev,docs]"
       pre-commit install --hook-type pre-commit --hook-type pre-push

   The pre-commit hooks run black, isort and flake8 on every commit, with the
   same versions CI uses.

3. Make your changes, add tests, and verify locally::

       pytest -m "not slow"
       black src tests benchmarks docs
       isort src tests benchmarks docs
       flake8 src tests benchmarks
       mypy

   If you changed the documentation, check that it builds without warnings::

       sphinx-build -b html -W docs docs/_build/html

4. Add a line to the *Unreleased* section of ``CHANGELOG.md``.

5. Open a merge request against ``main``.  The CI pipeline runs the lint
   checks, the fast tests and the documentation build on it.

Code Style
----------

* **Formatter**: `black <https://black.readthedocs.io>`_ (line length 88)
* **Import order**: `isort <https://pycqa.github.io/isort/>`_ (Black-compatible profile)
* **Linter**: flake8 (configuration in ``.flake8``)
* **Type checking**: mypy on ``src/gasfir`` (configuration in ``pyproject.toml``)
* **Docstrings**: Google style, processed by Sphinx napoleon extension

Performance changes
-------------------

A change made for speed or memory needs a measurement.  Add the script to
``benchmarks/`` and the before and after numbers to a ``RESULTS_*.md`` file
there, and keep the change only if it is measured to be faster.  If a default
or constant was chosen from a measurement, name the benchmark in its docstring
so it can be measured again.

Commit Messages
---------------

Follow the `Conventional Commits <https://www.conventionalcommits.org/>`_
specification:

* ``feat:`` — new feature
* ``fix:`` — bug fix
* ``perf:`` — faster or leaner, with the measurement in the message
* ``docs:`` — documentation only
* ``refactor:`` — code restructuring without behaviour change
* ``test:`` — adding or updating tests
* ``build:`` — packaging and CI
* ``chore:`` — maintenance (dependencies, scripts)
