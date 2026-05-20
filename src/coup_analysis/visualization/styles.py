"""Shared style configuration for publication-quality figures."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from coup_analysis.utils.helpers import load_config


def set_style() -> None:
    """Apply consistent matplotlib/seaborn style for all figures."""
    cfg = load_config()
    viz_cfg = cfg["visualization"]

    sns.set_theme(
        style="whitegrid",
        palette=viz_cfg["color_palette"],
        font=viz_cfg["font_family"],
        rc={
            "figure.dpi": viz_cfg["dpi"],
            "figure.figsize": (viz_cfg["fig_width"], viz_cfg["fig_height"]),
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )

    # Use LaTeX for math rendering if available
    try:
        plt.rcParams["text.usetex"] = False  # keep simple for portability
    except Exception:
        pass