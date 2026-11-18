Releasing
=========

GASFIR uses **hatchling** as its build backend and publishes to both
**TestPyPI** and **PyPI** via GitLab CI/CD.

Version Numbering
-----------------

Versions follow `SemVer <https://semver.org/>`_: ``MAJOR.MINOR.PATCH``.

The version is set in two places, which must agree::

    pyproject.toml           version = "X.Y.Z"
    src/gasfir/__init__.py   __version__ = "X.Y.Z"

The documentation reads it from the installed package.

Release Process
---------------

1. Update the version in both files.
2. Update ``CHANGELOG.md``: move the items from *Unreleased* to a new section
   for the version, with today's date.
3. Commit with message ``release: X.Y.Z`` on ``main``, push, and wait for the
   pipeline to pass.
4. Optionally, publish a release candidate to TestPyPI first.  On a commit
   that sets the version to ``X.Y.ZrcN`` in both files::

       git tag -a vX.Y.Z-rcN -m "GASFIR X.Y.Z release candidate N"
       git push origin vX.Y.Z-rcN

   Push only the tag; ``main`` keeps ``X.Y.Z``.  A version can be uploaded
   only once, so each candidate needs a new ``N``.
5. Tag ``main`` and push the tag::

       git tag -a vX.Y.Z -m "GASFIR X.Y.Z"
       git push origin vX.Y.Z

6. In GitLab, start the manual ``publish-pypi`` job of the tag's pipeline.

Fixes to version 1 are released from the ``release/1.x`` branch, with tags
``v1.1.Z``.

CI Publishing Rules
-------------------

.. list-table::
   :header-rows: 1

   * - Tag / branch
     - Published to
     - Approval required
   * - ``main`` (no tag)
     - nothing; the documentation is rebuilt on Read the Docs
     - No
   * - ``vX.Y.Z-rcN``, ``-alpha``, ``-beta``
     - TestPyPI
     - No
   * - ``vX.Y.Z`` (stable)
     - PyPI
     - **Yes — start the publish-pypi job in GitLab**

Verifying the TestPyPI Release
------------------------------

Download only the gasfir wheel from TestPyPI and take its dependencies from
PyPI, so that no other package is installed from TestPyPI::

    pip download --no-deps -d dist_test --index-url https://test.pypi.org/simple/ \
                 gasfir==X.Y.ZrcN
    pip install "dist_test/gasfir-X.Y.ZrcN-py3-none-any.whl[dev]"
    pytest -m "not slow"

Run the tests from a copy of ``tests/`` outside the source tree, so they
import the installed package.

What Goes in the Changelog
--------------------------

Changes in behaviour, changed defaults with the measurement behind them, and
any change of a numerical convention.  The published parameter sets were
fitted under a given convention and do not carry over to a different one.
