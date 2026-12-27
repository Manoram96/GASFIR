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

# Fail the build (-W in CI) on a cross-reference that does not resolve; such a
# reference renders as plain code and is otherwise invisible.
nitpicky = True
nitpick_ignore = [
    ("py:class", "gasfir.pulses._PulseDiagnosticsMixin"),
    ("py:class", "numpy._typing._array_like.ArrayLike"),
]


# -- Top-level names ----------------------------------------------------------
# api/toplevel.rst lists every name in ``gasfir.__all__`` with a link to the
# module page that documents it.  The table is generated here on every build,
# so it cannot drift from ``__all__``; with nitpicky on, a name whose target
# does not exist fails the build.


def _write_toplevel_table() -> None:
    import importlib
    import inspect
    import re

    from sphinx.pycode import ModuleAnalyzer

    import gasfir

    modules = [
        "units",
        "atomic_data",
        "normalization",
        "parameter_sets",
        "pulses",
        "grids",
        "kernel",
        "observables",
        "datasets",
        "retrieval",
        "resources",
        "keldysh",
        "quasistatic",
        "quadrature",
    ]
    attr_docs = {}
    for m in modules:
        try:
            docs = ModuleAnalyzer.for_module(f"gasfir.{m}").find_attr_docs()
        except Exception:
            continue
        for (_, name), lines in docs.items():
            attr_docs.setdefault((m, name), " ".join(lines).strip())

    def home(name, obj):
        """Module whose API page documents ``name``, and the name there."""
        if inspect.isclass(obj) or inspect.isfunction(obj):
            mod = obj.__module__.removeprefix("gasfir.")
            return mod, obj.__name__
        for m in modules:
            if (m, name) in attr_docs:
                return m, name
        for m in modules:
            if name in getattr(importlib.import_module(f"gasfir.{m}"), "__all__", ()):
                return m, name
        raise RuntimeError(f"gasfir.{name}: no module documents it")

    rows = []
    for name in sorted(gasfir.__all__, key=str.lower):
        obj = getattr(gasfir, name)
        mod, real = home(name, obj)
        if inspect.isclass(obj):
            role = "class"
        elif callable(obj):
            role = "func"
        else:
            role = "data"
        link = f":{role}:`~gasfir.{mod}.{real}`"
        if real != name:
            summary = f"Alias of {link}."
            link = f"``{name}``"
        else:
            doc = inspect.getdoc(obj) if role != "data" else attr_docs.get((mod, name))
            summary = (doc or "").strip().split("\n\n")[0].replace("\n", " ")
            summary = summary.split(". ")[0].rstrip(".") + "." if summary else ""
            # Short references in a docstring resolve only on their own page.
            summary = re.sub(r":(?!math:)\w+:`~?([^`]+)`", r"``\1``", summary)
        rows.append((link, summary, f":mod:`gasfir.{mod}`"))

    out = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 30 55 15",
        "",
        "   * - Name",
        "     - Summary",
        "     - Module",
    ]
    for link, summary, mod in rows:
        out += [f"   * - {link}", f"     - {summary}", f"     - {mod}"]
    path = os.path.join(os.path.dirname(__file__), "api", "_toplevel_table.rst")
    text = "\n".join(out) + "\n"
    if not os.path.exists(path) or open(path).read() != text:
        with open(path, "w") as f:
            f.write(text)


_write_toplevel_table()
exclude_patterns = list(globals().get("exclude_patterns", [])) + [
    "api/_toplevel_table.rst"
]
