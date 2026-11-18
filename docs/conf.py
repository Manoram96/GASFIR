"""Sphinx configuration for GASFIR."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

# -- Project ----------------------------------------------------------------

project = "GASFIR"
copyright = "2026, Manoram Agarwal"
author = "Manoram Agarwal"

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
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx_copybutton",
    "myst_parser",
]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath"]

# -- Autodoc ----------------------------------------------------------------

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_preserve_defaults = True

autodoc_mock_imports = ["cma", "h5py", "corner", "psutil"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_use_admonition_for_notes = True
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
html_css_files = ["custom.css"]
html_title = f"{project} {version}"
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
}
# "Edit on GitLab" at the top of every page, linking to its source.
html_context = {
    "display_gitlab": True,
    "gitlab_host": "gitlab.mpcdf.mpg.de",
    "gitlab_user": "gaf",
    "gitlab_repo": "gasfir",
    "gitlab_version": "main",
    "conf_py_path": "/docs/",
}

nitpicky = False
