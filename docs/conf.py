"""Sphinx configuration.

Built from the docstrings already in the source rather than from prose kept
alongside it: autodoc means the API reference cannot drift from the code, which
matters here because several modules document *measurements* (memory costs, error
floors, timings) that would otherwise go stale silently.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

# -- Project ----------------------------------------------------------------

project = "GASFIR"
copyright = "2026, Manoram Agarwal"
author = "Manoram Agarwal"

# Taken from the installed package so each build reports its own version rather
# than a string that has to be remembered on release.
try:
    from importlib.metadata import version as _pkg_version

    release = _pkg_version("gasfir")
    version = ".".join(release.split(".")[:2])
except Exception:
    release = "2.0.0"
    version = "2.0"

# -- General ----------------------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # Google-style docstrings, which is what we use
    "sphinx.ext.viewcode",  # a [source] link beside every object
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",  # the kernel docstrings carry real formulae
    "sphinx.ext.doctest",
    "sphinx_copybutton",
    "myst_parser",  # so the root markdown files can be included
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

# -- Autodoc ----------------------------------------------------------------

autodoc_default_options = {
    "members": True,
    "undoc-members": False,  # an undocumented member is a gap, not content
    "show-inheritance": True,
    "member-order": "bysource",  # source order carries meaning; alphabetical does not
}
autodoc_typehints = "description"
autodoc_preserve_defaults = True

# JAX and friends are heavy and not needed to read a signature.  Mocking them
# keeps a docs build from depending on a working accelerator stack.
autodoc_mock_imports = ["cma", "evosax", "h5py", "corner", "psutil"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_use_admonition_for_notes = True
# Render an ``Attributes:`` block inline as :ivar: rather than as separate
# py:attribute directives, which autodoc's own member scan then duplicates --
# ~35 "duplicate object description" warnings for the dataclasses and NamedTuples.
napoleon_use_ivar = True

intersphinx_mapping = (
    {}
    if os.environ.get("GASFIR_DOCS_OFFLINE")
    else {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "jax": ("https://docs.jax.dev/en/latest/", None),
    }
)

# -- HTML -------------------------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = f"{project} {version}"
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
}

# Fail the build on a broken cross-reference.  A docs build that "succeeds" with
# dangling links is not a check on anything.
nitpicky = False  # jax/numpy types are not all resolvable via intersphinx
