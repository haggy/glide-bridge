"""Matplotlib settings for the paper's figures (IEEE conference template, ``ieeeconf``).

The template asks for figures made at their final size (no ``width=`` in
``\\includegraphics``), vector PDF, and text the size of the captions. So every figure
is created at :data:`COLUMN_IN` or :data:`TEXT_IN` wide, with 8 pt serif text, and saved
with :func:`save`.

Examples
--------
::

    from src.planner_cbf import paper_style
    paper_style.apply()
    fig, ax = plt.subplots(figsize=(paper_style.COLUMN_IN, 2.2))
    ...
    paper_style.save(fig, out_dir / "fig_sequence")      # -> fig_sequence.pdf

Notes
-----
``ieeeconf`` (letter paper, 10 pt): column width 3.5 in (252 pt), text width 7.16 in
(516 pt), captions 8 pt. Fonts are embedded as TrueType (``pdf.fonttype = 42``). Camera
images inside a figure stay raster (the template allows that for photos).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.figure

COLUMN_IN: float = 3.5      # in, one column of ieeeconf
TEXT_IN: float = 7.16       # in, both columns (figure*)
FONT_PT: float = 8.0        # pt, as the captions
LW: float = 0.5             # line-width scale for plot.draw_plan / draw_history at this size


def apply() -> None:
    """Set the rcParams for paper figures (call before creating them)."""
    matplotlib.rcParams.update({
        "font.family": "serif",
        # TrueType only (pdf.fonttype 42): Times New Roman, its metric clone Liberation Serif,
        # else STIX, which ships with matplotlib so every machine has it.
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT - 1,
        "ytick.labelsize": FONT_PT - 1,
        "legend.fontsize": FONT_PT - 1,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "savefig.dpi": 300,                 # for the raster parts (camera images)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig: matplotlib.figure.Figure, stem: Path) -> Path:
    """Save ``fig`` as ``<stem>.pdf`` (vector) and return the path.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    stem : Path
        Output path without extension; parent folders are created.

    Returns
    -------
    Path
        The PDF written.
    """
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = stem.with_suffix(".pdf")
    fig.savefig(out)
    return out
