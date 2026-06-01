# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('../src'))
sys.path.insert(0, os.path.abspath('_ext'))

# -- Project information -----------------------------------------------------

project = 'GASFIR'
copyright = '2024, Manoram Agarwal'
author = 'Manoram Agarwal'
email = 'manoram.agarwal@mpq.mpg.de'

# Version is derived from the installed package metadata so each RTD build
# (latest / stable / a specific tag) reports its own version rather than a
# hardcoded string.  Falls back gracefully for an uninstalled source checkout.
try:
    from importlib.metadata import version as _pkg_version

    release = _pkg_version("gasfir")          # full version, e.g. "1.0.0rc1"
    version = ".".join(release.split(".")[:2])  # short X.Y, e.g. "1.0"
except Exception:
    release = version = "0.0.0"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.githubpages',
    'sphinx_rtd_theme',
    'generate_parameter_table',   # auto-generates _static/parameter_table.txt
    'sphinx_autodoc_typehints',
    'sphinx_copybutton',
    'myst_parser',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# The suffix of source filenames.
source_suffix = {
    '.rst': 'restructuredtext',
    '.txt': 'markdown',
    '.md': 'markdown',
}

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = 'sphinx_rtd_theme'

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
# Only options supported by sphinx_rtd_theme are listed here.  (Options like
# github_url / use_repository_button belong to sphinx-book-theme and were
# previously emitting "unsupported theme option" warnings.)
html_theme_options = {
    'navigation_depth': 4,
    'titles_only': False,
    'collapse_navigation': False,
    'sticky_navigation': True,
    'includehidden': True,
    'logo_only': False,
    'prev_next_buttons_location': 'bottom',
    'style_external_links': True,
    'style_nav_header_background': '#2980B9',
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# Custom CSS
html_css_files = [
    'custom.css',
]

# Custom JavaScript
html_js_files = [
    'custom.js',
]

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
html_logo = '_static/logo.png'

# The name of an image file (relative to this directory) to use as a favicon of
# the docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
html_favicon = '_static/favicon.ico'

# -- Options for autodoc ----------------------------------------------------

# Automatically extract typehints when specified and place them in
# descriptions of the relevant function/method.
autodoc_typehints = 'description'

# Don't show typehints in the signature
autodoc_typehints_signature = False

# Don't show typehints in the description
autodoc_typehints_description_target = 'documented'

# Mock imports ONLY for packages that are NOT installed in the docs build.
#
# numpy / scipy / numba / pandas are CORE dependencies (installed via the
# package itself when RTD runs `pip install .[docs]`), so they must NOT be
# mocked — mocking real numpy replaces ``np.float64`` with a mock object and
# breaks every ``float | npt.NDArray[np.float64]`` union annotation, causing
# "unsupported operand type(s) for |: 'type' and 'numpy.float64'".
#
# The retrieval extras (lmfit, emcee, cma, …) and matplotlib are optional and
# are not installed in the docs environment, so they are mocked here.
autodoc_mock_imports = [
    'lmfit',
    'uncertainties',
    'asteval',
    'emcee',
    'h5py',
    'cma',
    'tqdm',
    'corner',
    'matplotlib',
]

# -- Options for autosummary -------------------------------------------------

# Generate stub files for autosummary
autosummary_generate = True

# -- Options for napoleon ---------------------------------------------------

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None

# -- Options for intersphinx -------------------------------------------------

# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

# -- Options for todo extension ----------------------------------------------

# If true, `todo` and `todoList` produce output, else they produce nothing.
todo_include_todos = True

# -- Options for copybutton extension ----------------------------------------

# Copy button settings
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True
copybutton_line_continuation_character = "\\"

# -- Options for MathJax ----------------------------------------------------

# MathJax 3 configuration (MathJax 2's mathjax_config is no longer supported).
mathjax3_config = {
    'tex': {
        'tags': 'ams',
    }
}

# -- Options for linkcheck --------------------------------------------------

# Linkcheck settings
linkcheck_ignore = [
    r'http://localhost:\d+',
    r'http://127.0.0.1:\d+',
]

# -- Options for doctest ----------------------------------------------------

# Doctest settings
doctest_global_setup = '''
import numpy as np
import gasfir
'''

# -- Options for coverage ---------------------------------------------------

# Coverage settings
coverage_show_missing_items = True

# -- Custom functions -------------------------------------------------------

def setup(app):
    """Setup function for Sphinx app."""
    app.add_css_file('custom.css')
    app.add_js_file('custom.js')
    
    # Add custom roles
    app.add_role('issue', autolink('https://gitlab.mpcdf.mpg.de/gaf/gasfir/issues/%s', 'issue %s'))
    app.add_role('pull', autolink('https://gitlab.mpcdf.mpg.de/gaf/gasfir/merge_requests/%s', 'pull request %s'))

def autolink(pattern, text):
    """Create an autolink role."""
    def role(name, rawtext, text, lineno, inliner, options={}, content=[]):
        from docutils import nodes
        from docutils.utils import relative_path
        url = pattern % text
        node = nodes.reference(rawtext, text % text, refuri=url, **options)
        return [node], []
    return role 