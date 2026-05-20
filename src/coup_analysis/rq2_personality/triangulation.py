"""Triangulation — compare all personality scoring methods against ground truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def build_comparison_table(
    ground_truth: pd.DataFrame,
    method_scores: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a single comparison table from all methods.

    Parameters
    ----------
    ground_truth : pd.DataFrame
        Agent index, trait columns.
    method_scores : dict[str, pd.DataFrame]
        Mapping of method_name → DataFrame (agent index, trait columns).

    Returns
    -------
    pd.DataFrame
        Multi-level columns: (method, trait), agent rows.
    """
    common_agents = ground_truth.index
    for name, df in method_scores.items():
        common_agents = common_agents.intersection(df.index)

    if len(common_agents) == 0:
        logger.warning("No common agents across methods.")
        return pd.DataFrame()

    gt = ground_truth.loc[common_agents]

    # Build hierarchical columns
    tables: list[pd.DataFrame] = []
    for name, scores in method_scores.items():
        s = scores.loc[common_agents]
        s.columns = pd.MultiIndex.from_product([[name], s.columns])
        tables.append(s)

    # Add ground truth
    gt_cols = pd.MultiIndex.from_product([["ground_truth"], TRAIT_NAMES])
    gt_df = pd.DataFrame(gt[TRAIT_NAMES].values, index=gt.index, columns=gt_cols)
    tables.insert(0, gt_df)

    combined = pd.concat(tables, axis=1)
    logger.info("Comparison table: %d agents × %d method-trait columns", len(common_agents), len(combined.columns))
    return combined


def compute_method_accuracy(
    ground_truth: pd.DataFrame,
    method_scores: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute accuracy metrics (Pearson r, Spearman ρ, MAE) per method per trait."""
    common = ground_truth.index
    for df in method_scores.values():
        common = common.intersection(df.index)

    if len(common) < 3:
        return pd.DataFrame()

    gt = ground_truth.loc[common]
    rows = []

    for method_name, scores in method_scores.items():
        s = scores.loc[common]
        for trait in TRAIT_NAMES:
            if trait not in s.columns or trait not in gt.columns:
                continue
            g = gt[trait].dropna()
            p = pd.to_numeric(s[trait], errors="coerce").dropna()
            common_idx = g.index.intersection(p.index)
            if len(common_idx) < 3:
                continue

            gv = g.loc[common_idx].values
            pv = p.loc[common_idx].values

            pr, pp = pearsonr(gv, pv)
            sr, sp = spearmanr(gv, pv)
            sp = sp if not np.isnan(sp) else 1.0
            mae = float(np.mean(np.abs(gv - pv)))

            rows.append({
                "method": method_name,
                "trait": trait,
                "pearson_r": round(float(pr), 4),
                "pearson_p": round(float(pp), 4),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 4),
                "mae": round(mae, 4),
                "n_agents": len(common_idx),
            })

    result = pd.DataFrame(rows)
    logger.info("Accuracy metrics computed for %d method-trait combinations", len(result))
    return result


def rank_methods(accuracy: pd.DataFrame) -> pd.DataFrame:
    """Rank methods by mean Pearson r across all traits."""
    if accuracy.empty:
        return pd.DataFrame()
    ranking = accuracy.groupby("method")["pearson_r"].mean().sort_values(ascending=False)
    result = pd.DataFrame({"method": ranking.index, "mean_pearson_r": ranking.values})
    logger.info("Method ranking:\n%s", result.to_string(index=False))
    return result


def plot_method_comparison(accuracy: pd.DataFrame, output_path: str | Path | None = None) -> str:
    """Generate grouped bar chart comparing methods across traits.

    Returns the file path of the saved figure.
    """
    from coup_analysis.visualization.styles import set_style
    import matplotlib.pyplot as plt
    import seaborn as sns

    if accuracy.empty:
        logger.warning("Empty accuracy data — skipping plot.")
        return ""

    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    # Prepare data
    plot_data = accuracy[accuracy["trait"].isin(TRAIT_NAMES)].copy()
    plot_data["trait_label"] = plot_data["trait"].str.capitalize()

    sns.barplot(
        data=plot_data,
        x="trait_label",
        y="pearson_r",
        hue="method",
        ax=ax,
        palette="muted",
    )
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Big Five Trait")
    ax.set_ylabel("Pearson r (vs Ground Truth)")
    ax.set_title("Personality Scoring Methods — Correlation with Ground Truth")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    fig.tight_layout()
    if output_path is None:
        output_path = get_project_root() / "figures" / "personality_method_comparison.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved method comparison plot: %s", output_path)
    return str(output_path)


def plot_correlation_heatmap(accuracy: pd.DataFrame) -> str:
    """Heatmap of method × trait Pearson r values."""
    from coup_analysis.visualization.styles import set_style
    import matplotlib.pyplot as plt
    import seaborn as sns

    if accuracy.empty:
        return ""

    set_style()
    pivot = accuracy.pivot_table(
        index="method", columns="trait", values="pearson_r", aggfunc="first"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, ax=ax,
        cbar_kws={"label": "Pearson r"},
    )
    ax.set_title("Method × Trait Correlation with Ground Truth")
    fig.tight_layout()

    out_path = get_project_root() / "figures" / "method_trait_heatmap.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info("Saved: %s", out_path)
    return str(out_path)


def export_method_tables(
    accuracy: pd.DataFrame,
    ranking: pd.DataFrame,
) -> None:
    """Export method comparison tables to CSV and LaTeX."""
    table_dir = get_project_root() / "results" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    # Accuracy
    acc_csv = table_dir / "method_accuracy.csv"
    accuracy.to_csv(acc_csv, index=False)
    logger.info("Exported %s", acc_csv)

    acc_tex = table_dir / "method_accuracy.tex"
    accuracy.to_latex(acc_tex, index=False, float_format="%.4f",
                       caption="Personality Method Accuracy vs Ground Truth")
    logger.info("Exported %s", acc_tex)

    # Ranking
    rank_csv = table_dir / "method_ranking.csv"
    ranking.to_csv(rank_csv, index=False)
    logger.info("Exported %s", rank_csv)