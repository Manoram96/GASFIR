"""Sphinx extension: auto-generate _static/parameter_table.txt at build time.

Produces a plain-text table listing all available GASFIR parameter set keys,
grouped by type (atoms, molecules, crystals, test).  The table is included in
the docs via ``.. literalinclude:: ../_static/parameter_table.txt``.
"""

from pathlib import Path


def generate(app=None):
    """Write _static/parameter_table.txt with all available parameter keys.

    Called as a Sphinx builder-inited event handler, or standalone.
    """
    from gasfir._parameter_store import get_parameters

    if app is not None:
        docs_dir = Path(app.srcdir)
    else:
        docs_dir = Path(__file__).parent.parent

    static_dir = docs_dir / "_static"
    static_dir.mkdir(exist_ok=True)

    keys = get_parameters()  # returns list of all material keys

    lines = [
        "Available GASFIR parameter sets",
        "================================",
        "",
        "Pass any of these strings to ``get_parameters('...')``::",
        "",
    ]
    for key in sorted(keys):
        lines.append(f"    {key}")
    lines.append("")
    lines.append(f"Total: {len(keys)} parameter sets.")
    lines.append("")

    output_path = static_dir / "parameter_table.txt"
    output_path.write_text("\n".join(lines), encoding="utf-8")


def setup(app):
    """Register the generate function with Sphinx."""
    app.connect("builder-inited", generate)
    return {"version": "0.1", "parallel_read_safe": True}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    generate()
    print("Written to docs/_static/parameter_table.txt")
