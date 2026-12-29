"""Shared matplotlib style for the paper figures: drawn at final column width
so that the text prints at its nominal size, colour-blind-safe hues paired with
distinct line styles (readable in grayscale), recessive grid and axes."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMN_IN = 3.35   # IEEE single column width (A4 template)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 600,
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.5, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 2.4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, path_no_ext):
    fig.savefig(f"{path_no_ext}.pdf")
    fig.savefig(f"{path_no_ext}.png")
    plt.close(fig)
