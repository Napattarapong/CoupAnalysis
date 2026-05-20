"""Plots — generate all publication-quality figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging
from coup_analysis.visualization.styles import set_style

logger = setup_logging(__name__)


def _figure_dir() -> Path:
    cfg = load_config()
    return get_project_root() / cfg["paths"]["figure_dir"]


# ---------------------------------------------------------------------------
#  6.2 Bluff rate by agent
# ---------------------------------------------------------------------------


def plot_bluff_rate(descriptive_stats: pd.DataFrame) -> str:
    """Bar chart of bluff rate by agent.

    Returns the file path to the saved figure.
    """
    set_style()
    fig, ax = plt.subplots()
    df = descriptive_stats.sort_values("bluff_rate", ascending=False)

    bars = ax.bar(df["agent"], df["bluff_rate"], color=sns.color_palette("muted", n_colors=len(df)))
    ax.set_xlabel("Agent")
    ax.set_ylabel("Bluff Rate")
    ax.set_title("Bluff Rate by Agent")
    ax.set_ylim(0, 1)

    for bar, val in zip(bars, df["bluff_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=9,
        )

    fig.tight_layout()
    out_path = _figure_dir() / "bluff_rate_by_agent.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
#  6.3 Action distribution heatmap
# ---------------------------------------------------------------------------


def plot_action_distribution(descriptive_stats: pd.DataFrame) -> str:
    """Heatmap of action proportions (agents × actions).

    Returns the file path.
    """
    set_style()
    action_cols = [c for c in descriptive_stats.columns if c.startswith("action_")]
    if not action_cols:
        logger.warning("No action distribution columns found.")
        return ""

    df = descriptive_stats.set_index("agent")[action_cols]
    df.columns = [c.replace("action_", "") for c in df.columns]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Proportion"})
    ax.set_title("Action Distribution by Agent")
    ax.set_xlabel("Action")
    ax.set_ylabel("Agent")

    fig.tight_layout()
    out_path = _figure_dir() / "action_distribution.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
#  6.4 ROC curves for logistic regression models
# ---------------------------------------------------------------------------


def plot_roc_curves(
    turns: pd.DataFrame,
    models: dict[str, pd.DataFrame],
) -> str:
    """Plot ROC curves for fitted logistic regression models.

    Parameters
    ----------
    turns : pd.DataFrame
        Turn-level data.
    models : dict[str, pd.DataFrame]
        Mapping of model name → DataFrame with predicted probabilities.

    Returns file path.
    """
    from sklearn.metrics import roc_curve, auc

    set_style()
    fig, ax = plt.subplots()

    for model_name, pred_df in models.items():
        if "y_true" not in pred_df or "y_pred" not in pred_df:
            continue
        fpr, tpr, _ = roc_curve(pred_df["y_true"], pred_df["y_pred"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Bluff / Challenge Models")
    ax.legend(loc="lower right")

    fig.tight_layout()
    out_path = _figure_dir() / "roc_curves.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
#  6.5 Personality correlation heatmap
# ---------------------------------------------------------------------------


def plot_personality_correlation(cross_matrix: pd.DataFrame) -> str:
    """Heatmap of cross-correlation between predicted and ground-truth traits.

    Returns file path.
    """
    if cross_matrix.empty:
        logger.warning("Empty cross-correlation matrix — skipping plot.")
        return ""

    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cross_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "Pearson r"},
    )
    ax.set_title("Cross-Correlation: Predicted × Ground-Truth Personality")
    ax.set_xlabel("Ground-Truth Trait")
    ax.set_ylabel("Predicted Trait")

    fig.tight_layout()
    out_path = _figure_dir() / "personality_correlation.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
#  6.6 Directed interaction network graph
# ---------------------------------------------------------------------------


def plot_interaction_network(G: nx.DiGraph, title: str = "Interaction Network") -> str:
    """Draw a directed interaction network graph.

    Returns file path.
    """
    if G.number_of_nodes() == 0:
        logger.warning("Empty graph — skipping network plot.")
        return ""

    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    pos = nx.spring_layout(G, seed=42, k=1.5)
    weights = [G[u][v].get("weight", 1) for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=800, node_color="lightblue")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight="bold")
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=[max(0.5, w * 0.5) for w in weights],
        alpha=0.6,
        edge_color="gray",
        arrowstyle="->",
        arrowsize=15,
        connectionstyle="arc3,rad=0.1",
    )

    ax.set_title(title)
    ax.axis("off")

    fig.tight_layout()
    filename = title.lower().replace(" ", "_") + ".png"
    out_path = _figure_dir() / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
#  6.7 Metagame retaliation probability matrix
# ---------------------------------------------------------------------------


def plot_retaliation_matrix(matrix: pd.DataFrame) -> str:
    """Heatmap of retaliation probability matrix.

    Returns file path.
    """
    if matrix.empty:
        logger.warning("Empty retaliation matrix — skipping plot.")
        return ""

    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "P(Retaliation)"},
    )
    ax.set_title("Lag-1 Retaliation Probability Matrix")
    ax.set_xlabel("Target Agent")
    ax.set_ylabel("Actor (who was targeted)")

    fig.tight_layout()
    out_path = _figure_dir() / "retaliation_matrix.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return str(out_path)