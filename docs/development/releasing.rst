Releasing
=========

Version
-------

The version lives in ``pyproject.toml`` and is read from installed metadata by
``docs/conf.py``, so it does not have to be remembered in two places.

Checklist
---------

.. code-block:: bash

   # 1. everything green
   black --check src tests benchmarks && isort --check-only src tests benchmarks
   flake8 src tests benchmarks && mypy
   pytest tests/ -q

   # 2. the docs build without warnings
   sphinx-build -b html -W docs docs/_build/html

   # 3. bump the version and update the changelog
   $EDITOR pyproject.toml CHANGELOG.md

   # 4. tag, with X.Y.Z the version from pyproject.toml
   git tag -a vX.Y.Z -m "..." && git push origin vX.Y.Z

CI takes it from there: a tag matching ``v*.*.*`` builds a wheel and offers a
manual PyPI publish; pre-release tags go to TestPyPI automatically.

What to put in the changelog
----------------------------

Behaviour changes, and anything a reader would otherwise discover the hard way.
Two categories that matter more here than in most packages:

**Changed defaults.**  Fast-math, spectral ``dT``, the finite-difference Jacobian
and the compilation cache being off are all defaults that change numbers or
timings.  Each belongs in the changelog with the measurement that justified it.

**Convention or model changes.**  Any release that alters a mathematical or
numerical convention should say so in the changelog, because published
parameters were fitted against a particular convention and do not transfer
across a change to it.
