# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Additional targets for convenience
clean:
	rm -rf $(BUILDDIR)/*
	rm -rf api/generated/

livehtml:
	sphinx-autobuild $(SOURCEDIR) $(BUILDDIR)/html $(SPHINXOPTS) $(O)

# Build and open in browser (macOS)
open: html
	open $(BUILDDIR)/html/index.html

# Build and open in browser (Linux)
open-linux: html
	xdg-open $(BUILDDIR)/html/index.html

# Build and open in browser (Windows)
open-windows: html
	start $(BUILDDIR)/html/index.html

# Check for broken links
linkcheck:
	$(SPHINXBUILD) -b linkcheck $(SOURCEDIR) $(BUILDDIR)/linkcheck

# Check spelling
spelling:
	$(SPHINXBUILD) -b spelling $(SOURCEDIR) $(BUILDDIR)/spelling

# Build all formats
all: html latexpdf epub

# Install dependencies for development
install-dev:
	pip install -e ".[docs]"
	pip install sphinx-autobuild sphinx-rtd-theme sphinx-autodoc-typehints sphinx-copybutton sphinx-tabs myst-parser

# Generate API documentation
api:
	@echo "Generating API documentation..."
	@mkdir -p api/generated
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O) 