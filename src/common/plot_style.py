"""Shared NeurIPS-style publication plotting configuration (warm monochrome + muted accent).

Owner: wyf (shared across all tracks so every figure in report/figures/ matches).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Restrained publication palette (grayscale-safe, colorblind-safe)
PALETTE = {
    "ink": "#1F1F1F",
    "charcoal": "#4A4A4A",
    "mid_gray": "#7A7A7A",
    "light_gray": "#C8C6C2",
    "grid": "#E6E4DF",
    "accent": "#8C5A3C",      # muted terracotta/warm brown accent
    "accent_soft": "#D9C3B0", # muted beige accent
    "blue_muted": "#3B5B78",  # muted slate blue (secondary contrast)
}


def apply_neurips_style() -> None:
    """Configure matplotlib defaults to match clean 5.5in NeurIPS typography."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "legend.fontsize": 8,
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
