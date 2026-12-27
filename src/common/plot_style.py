"""Shared NeurIPS-style publication plotting configuration (warm monochrome + beige accent).

Owner: wyf (shared across all tracks so every figure in report/figures/ matches).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Restrained near-monochrome warm-gray palette with a single beige accent
PALETTE = {
    "ink": "#2B2B2B",          # primary emphasized near-black
    "charcoal": "#5A554E",     # secondary dark warm gray
    "mid_gray": "#8E877E",     # muted warm gray
    "light_gray": "#CFCAC2",   # faded context gray
    "faded_fill": "#E2DDD5",   # light warm gray bar fill (baseline context)
    "grid": "#EBE7E0",         # subtle warm dashed grid
    "accent": "#E8D8C3",       # single warm beige accent fill
    "accent_edge": "#3A3A3A",  # crisp dark border for beige elements
    "accent_soft": "#F3EADD",  # secondary light beige highlight
    "blue_muted": "#6E6860",   # monochrome warm charcoal alias for compatibility
}


def apply_neurips_style() -> None:
    """Configure matplotlib defaults for crisp, legible NeurIPS typography."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.85,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
