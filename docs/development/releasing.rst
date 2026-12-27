Releasing
=========

GASFIR is built with hatchling and published to TestPyPI and PyPI from GitLab
CI.  The publishing jobs run only when the ``TEST_PYPI_TOKEN`` and
``PYPI_TOKEN`` CI variables are set.

Version Numbering
-----------------

Versions follow `SemVer <https://semver.org/>`_: ``MAJOR.MINOR.PATCH``.

The version is set in one place, ``src/gasfir/__init__.py``::

    __version__ = "X.Y.Z"

hatchling reads it from there when it builds the package.  On a tag, the CI
``build`` job checks that the built version is the tag's (``vX.Y.Z`` gives
``X.Y.Z``, ``vX.Y.Z-rcN`` gives ``X.Y.ZrcN``) and fails before anything is
uploaded if they differ.

The documentation reads it from the installed package.

Release Process
---------------

1. Optionally, publish a release candidate to TestPyPI first.  On a
   temporary branch, set the version to ``X.Y.ZrcN``, commit,
   and push only the tag::

       git tag -a vX.Y.Z-rcN -m "GASFIR X.Y.Z release candidate N"
       git push origin vX.Y.Z-rcN

   The branch itself is not pushed.  A version can be uploaded only once, so
   each candidate needs a new ``N``.  Check it as described in
   `Verifying the TestPyPI release`_.
2. On ``main``, set the version to ``X.Y.Z``.
3. In ``CHANGELOG.md``, move the items from *Unreleased* to a new section for
   the version, with today's date, and set ``version`` and ``date-released``
   in ``CITATION.cff``.
4. Commit with message ``release: X.Y.Z``, push, and wait for the pipeline to
   pass.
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
     - nothing; Read the Docs rebuilds the documentation if ``RTD_TOKEN`` is
       set
     - No
   * - ``vX.Y.Z-rcN``, ``-alpha``, ``-beta``
     - TestPyPI
     - No
   * - ``vX.Y.Z`` (stable)
     - PyPI
     - Yes: start the ``publish-pypi`` job in GitLab

Verifying the TestPyPI release
------------------------------

Download only the gasfir wheel from TestPyPI and take its dependencies from
PyPI, so that no other package is installed from TestPyPI.  Then run the tests
from a copy of ``tests/`` outside the source tree, so that they import the
installed package and not ``src/``::

    pip download --no-deps -d dist_test --index-url https://test.pypi.org/simple/ \
                 gasfir==X.Y.ZrcN
    pip install "dist_test/gasfir-X.Y.ZrcN-py3-none-any.whl[dev]"
    mkdir /tmp/gasfir_check && cp -r tests /tmp/gasfir_check/
    cd /tmp/gasfir_check && pytest tests -m "not slow"

What Goes in the Changelog
--------------------------

Changes in behaviour, changed defaults with the measurement behind them, and
any change of a numerical convention.  The published parameter sets were
fitted under a given convention and do not carry over to a different one.
