from pathlib import Path

import toml


from ddmd_demonstrator import __version__


with Path("../../pyproject.toml").open("r", encoding="utf-8") as f:
    pyproject = toml.load(f)

project = pyproject["project"]["name"]
copyright = "2025, FHNW"

author = ", ".join(
    f"{author['name']} <{author['email']}>"
    for author in pyproject["project"]["authors"]
)

# The full version, including alpha/beta/rc tags

release = __version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.coverage",
    "sphinx.ext.graphviz",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "sphinx_autodoc_defaultargs",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

project_description = pyproject["project"]["description"].replace("\n", " ")
rst_epilog = f".. |project_description| replace:: {project_description}"
rst_prolog = (
    """
.. |default| raw:: html

    <div class="default-value-section">"""
    + ' <span class="default-value-label">Default:</span>'
)
