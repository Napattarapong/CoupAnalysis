"""Report — generate a summary Markdown report with findings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)


def _tables_dir() -> Path:
    cfg = load_config()
    return get_project_root() / cfg["paths"]["output_dir"] / "tables"


def _figures_dir() -> Path:
    cfg = load_config()
    return get_project_root() / cfg["paths"]["figure_dir"]


def generate_report(
    descriptive: pd.DataFrame | None = None,
    bluff_model_summary: str | None = None,
    challenge_model_summary: str | None = None,
    correlation_table: pd.DataFrame | None = None,
    method_accuracy: pd.DataFrame | None = None,
    group_comparisons: list[dict] | None = None,
    retaliation_matrix: pd.DataFrame | None = None,
) -> str:
    """Generate a Markdown report summarizing all findings.

    Parameters
    ----------
    descriptive : pd.DataFrame, optional
        Per-agent descriptive statistics.
    bluff_model_summary : str, optional
        Bluff regression summary text.
    challenge_model_summary : str, optional
        Challenge regression summary text.
    correlation_table : pd.DataFrame, optional
        Personality correlation results.
    group_comparisons : list[dict], optional
        T-test results from RQ3 group comparisons.
    retaliation_matrix : pd.DataFrame, optional
        Lag-1 retaliation probability matrix.

    Returns
    -------
    str
        Path to the generated report file.
    """
    lines: list[str] = []
    lines.append("# Coup Analysis Pipeline — Results Report")
    lines.append("")
    lines.append("> *Automatically generated report from the Coup Analysis Pipeline.*")
    lines.append("")

    # === RQ1 ===
    lines.append("## RQ1: Influence of Cognitive Differences")
    lines.append("")
    lines.append("### Descriptive Statistics")
    lines.append("")
    if descriptive is not None and not descriptive.empty:
        lines.append("| Agent | Actions | Bluff Rate | Challenge Rate | Win Rate | Survival Rate |")
        lines.append("|-------|---------|------------|----------------|----------|---------------|")
        for _, row in descriptive.iterrows():
            lines.append(
                f"| {row['agent']} | {row['n_actions']} | {row['bluff_rate']:.2f} | "
                f"{row['challenge_rate']:.2f} | {row['win_rate']:.2f} | {row['survival_rate']:.2f} |"
            )
        lines.append("")

    lines.append("### Logistic Regression — Bluff Model")
    lines.append("")
    lines.append("Equation: $Logit(P) = \\beta_0 + \\beta_1(S1\\_Weight) + \\beta_2(S2\\_Weight) + \\epsilon$")
    lines.append("")
    if bluff_model_summary:
        lines.append(f"```\n{bluff_model_summary}\n```")
    lines.append("")

    lines.append("### Logistic Regression — Challenge Model")
    lines.append("")
    if challenge_model_summary:
        lines.append(f"```\n{challenge_model_summary}\n```")
    lines.append("")

    lines.append("### Figures")
    lines.append("")
    fig_dir = _figures_dir()
    # Check for expected figures
    expected_figs = [
        ("bluff_rate_by_agent.png", "Bluff Rate by Agent"),
        ("action_distribution.png", "Action Distribution Heatmap"),
        ("roc_curves.png", "ROC Curves"),
    ]
    for fname, caption in expected_figs:
        fpath = fig_dir / fname
        if fpath.exists():
            lines.append(f"![{caption}]({fpath})")
            lines.append("")
    lines.append("")

    # === RQ2 ===
    lines.append("## RQ2: Personality Manifestation")
    lines.append("")
    lines.append("### Predicted vs Ground-Truth Correlation")
    lines.append("")
    if correlation_table is not None and not correlation_table.empty:
        lines.append(correlation_table.to_markdown(index=False))
        lines.append("")

    # Method comparison
    if method_accuracy is not None and not method_accuracy.empty:
        lines.append("### Method Comparison: BERT vs Behavioral Proxy")
        lines.append("")
        # Pivot for cleaner display
        pivot = method_accuracy.pivot_table(
            index="method", columns="trait", values="pearson_r", aggfunc="first"
        )
        lines.append(pivot.to_markdown())
        lines.append("")

    comp_fig = fig_dir / "personality_method_comparison.png"
    if comp_fig.exists():
        lines.append(f"![Method Comparison]({comp_fig})")
        lines.append("")

    corr_fig = fig_dir / "personality_correlation.png"
    if corr_fig.exists():
        lines.append(f"![Personality Correlation Heatmap]({corr_fig})")
        lines.append("")
    lines.append("")

    # === RQ3 ===
    lines.append("## RQ3: Emergent Social Behaviors")
    lines.append("")
    lines.append("### Group Comparisons")
    lines.append("")
    if group_comparisons:
        for comp in group_comparisons:
            lines.append(f"- **{comp.get('trait', '?').title()} × {comp.get('behavior', '?')}**: "
                         f"t({comp.get('t_statistic', '?')}) = {comp.get('t_statistic', '?')}, "
                         f"p = {comp.get('p_value', '?')}")
        lines.append("")

    lines.append("### Metagame Retaliation Analysis")
    lines.append("")
    if retaliation_matrix is not None and not retaliation_matrix.empty:
        lines.append(retaliation_matrix.to_markdown())
        lines.append("")

    ret_fig = fig_dir / "retaliation_matrix.png"
    if ret_fig.exists():
        lines.append(f"![Retaliation Matrix]({ret_fig})")
        lines.append("")

    net_fig = fig_dir / "interaction_network.png"
    if net_fig.exists():
        lines.append(f"![Interaction Network]({net_fig})")
        lines.append("")

    # === Footer ===
    lines.append("---")
    lines.append("")
    lines.append("*Generated by Coup Analysis Pipeline v0.1.0*")

    report = "\n".join(lines)
    out_path = get_project_root() / "results" / "report.md"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    logger.info("Report generated: %s", out_path)
    return str(out_path)