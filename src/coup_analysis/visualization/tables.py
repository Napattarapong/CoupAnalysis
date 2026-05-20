"""Tables — export results to LaTeX and CSV formats."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def _tables_dir() -> Path:
    cfg = load_config()
    return get_project_root() / cfg["paths"]["output_dir"] / "tables"


def export_descriptive_stats(descriptive: pd.DataFrame) -> None:
    """Export descriptive statistics to LaTeX and CSV."""
    if descriptive.empty:
        logger.warning("Empty descriptive stats — skipping export.")
        return

    table_dir = _tables_dir()
    table_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = table_dir / "descriptive_stats.csv"
    descriptive.to_csv(csv_path, index=False)
    logger.info("Exported %s", csv_path)

    # LaTeX
    latex_path = table_dir / "descriptive_stats.tex"
    latex = descriptive.to_latex(index=False, float_format="%.4f", caption="Per-Agent Descriptive Gameplay Statistics")
    with open(latex_path, "w", encoding="utf-8") as fh:
        fh.write(latex)
    logger.info("Exported %s", latex_path)


def export_regression_results(model_summaries: list[tuple[str, str]]) -> None:
    """Export regression summary tables to LaTeX.

    Parameters
    ----------
    model_summaries : list[tuple[str, str]]
        List of (model_name, summary_text) pairs.
    """
    table_dir = _tables_dir()
    table_dir.mkdir(parents=True, exist_ok=True)

    combined = "# Regression Results\n\n"
    for name, summary in model_summaries:
        combined += f"## {name}\n\n```\n{summary}\n```\n\n"

    out_path = table_dir / "regression_results.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(combined)
    logger.info("Exported %s", out_path)


def export_correlation_table(correlation: pd.DataFrame) -> None:
    """Export per-trait correlation table to LaTeX and CSV."""
    if correlation.empty:
        logger.warning("Empty correlation table — skipping export.")
        return

    table_dir = _tables_dir()
    table_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = table_dir / "personality_correlation.csv"
    correlation.to_csv(csv_path, index=False)
    logger.info("Exported %s", csv_path)

    # LaTeX
    latex_path = table_dir / "personality_correlation.tex"
    latex = correlation.to_latex(index=False, float_format="%.4f", caption="Big Five Personality: Predicted vs Ground-Truth Correlation")
    with open(latex_path, "w", encoding="utf-8") as fh:
        fh.write(latex)
    logger.info("Exported %s", latex_path)