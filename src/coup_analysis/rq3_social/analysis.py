"""Social dynamics analysis — group comparisons and metagame patterns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from coup_analysis.utils.helpers import setup_logging

logger = setup_logging(__name__)


def _compute_persuasion_rate(chat: pd.DataFrame, agent: str) -> float:
    """Compute persuasion rate for a single agent from LLM-judged intents."""
    agent_msgs = chat[chat["sender"] == agent]
    if len(agent_msgs) == 0:
        return 0.0
    persuasion_count = agent_msgs["llm_intents"].str.contains(
        "Persuasion", case=False, na=False
    ).sum()
    return persuasion_count / len(agent_msgs)


def _compute_retaliation_rate(chat: pd.DataFrame, agent: str) -> float:
    """Compute retaliation rate for a single agent."""
    agent_msgs = chat[chat["sender"] == agent]
    if len(agent_msgs) == 0:
        return 0.0
    retaliation_count = agent_msgs["llm_intents"].str.contains(
        "Retaliation", case=False, na=False
    ).sum()
    return retaliation_count / len(agent_msgs)


def compare_extraversion_persuasion(
    chat: pd.DataFrame,
    personality_scores: pd.DataFrame,
    trait: str = "extraversion",
) -> dict:
    """Compare persuasion rates between high/low Extraversion groups.

    Parameters
    ----------
    chat : pd.DataFrame
        Chat-level DataFrame with llm_intents column.
    personality_scores : pd.DataFrame
        DataFrame with agents as index and trait columns.
    trait : str
        Trait name for median split.

    Returns
    -------
    dict
        Group statistics and t-test results.
    """
    if trait not in personality_scores.columns:
        logger.warning("Trait '%s' not found in personality scores.", trait)
        return {}

    scores = personality_scores[trait].dropna()
    if len(scores) < 4:
        logger.warning("Fewer than 4 agents with '%s' scores.", trait)
        return {}

    median = scores.median()
    high_group = scores[scores >= median].index.tolist()
    low_group = scores[scores < median].index.tolist()

    high_rates = [_compute_persuasion_rate(chat, a) for a in high_group]
    low_rates = [_compute_persuasion_rate(chat, a) for a in low_group]

    if len(high_rates) < 2 or len(low_rates) < 2:
        logger.warning("Groups too small for t-test.")
        return {}

    t_stat, p_val = ttest_ind(high_rates, low_rates)

    result = {
        "trait": trait,
        "behavior": "persuasion_rate",
        "median_split": median,
        "high_group": high_group,
        "low_group": low_group,
        "high_mean": round(float(np.mean(high_rates)), 4),
        "high_std": round(float(np.std(high_rates, ddof=1)), 4),
        "low_mean": round(float(np.mean(low_rates)), 4),
        "low_std": round(float(np.std(low_rates, ddof=1)), 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }
    logger.info(
        "Extraversion × Persuasion: t=%.4f, p=%.4f (high n=%d, low n=%d)",
        t_stat, p_val, len(high_rates), len(low_rates),
    )
    return result


def compare_agreeableness_retaliation(
    chat: pd.DataFrame,
    personality_scores: pd.DataFrame,
    trait: str = "agreeableness",
) -> dict:
    """Compare retaliation rates between high/low Agreeableness groups."""
    if trait not in personality_scores.columns:
        logger.warning("Trait '%s' not found in personality scores.", trait)
        return {}

    scores = personality_scores[trait].dropna()
    if len(scores) < 4:
        return {}

    median = scores.median()
    high_group = scores[scores >= median].index.tolist()
    low_group = scores[scores < median].index.tolist()

    high_rates = [_compute_retaliation_rate(chat, a) for a in high_group]
    low_rates = [_compute_retaliation_rate(chat, a) for a in low_group]

    if len(high_rates) < 2 or len(low_rates) < 2:
        return {}

    t_stat, p_val = ttest_ind(high_rates, low_rates)

    result = {
        "trait": trait,
        "behavior": "retaliation_rate",
        "median_split": median,
        "high_group": high_group,
        "low_group": low_group,
        "high_mean": round(float(np.mean(high_rates)), 4),
        "high_std": round(float(np.std(high_rates, ddof=1)), 4),
        "low_mean": round(float(np.mean(low_rates)), 4),
        "low_std": round(float(np.std(low_rates, ddof=1)), 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
    }
    logger.info(
        "Agreeableness × Retaliation: t=%.4f, p=%.4f (high n=%d, low n=%d)",
        t_stat, p_val, len(high_rates), len(low_rates),
    )
    return result


def compute_lag1_retaliation_probability(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    """Compute lag-1 retaliation probability matrix.

    P(A targets B at t+1 | B targeted A at t).

    Parameters
    ----------
    interactions : pd.DataFrame
        Interaction-level DataFrame with columns: game_id, turn, actor,
        target, interaction_type.

    Returns
    -------
    pd.DataFrame
        Matrix where P[row_targets_col] = probability.
    """
    if interactions.empty:
        return pd.DataFrame()

    df = interactions.sort_values(["game_id", "turn"]).copy()
    all_agents = sorted(set(df["actor"].unique()) | set(df["target"].unique()))

    # For each game, find pairs (t, t+1) where victim at t becomes actor at t+1
    retaliation_pairs: list[tuple[str, str]] = []
    total_opportunities: dict[tuple[str, str], int] = {}

    for gid, grp in df.groupby("game_id"):
        grp = grp.sort_values("turn")
        prev_targets: set[str] = set()
        prev_actors: set[str] = set()

        for _, row in grp.iterrows():
            current_actor = row["actor"]
            current_target = row["target"]

            # Check if this is a retaliation: current_actor was a target in previous turns
            if current_actor in prev_targets:
                # Find who targeted them
                for prev_actor in prev_actors:
                    pair = (prev_actor, current_actor)  # prev_actor targeted current_actor
                    total_opportunities[pair] = total_opportunities.get(pair, 0) + 1
                    if current_target:
                        retaliation_pairs.append((prev_actor, current_actor))

            prev_targets.add(current_target)
            prev_actors.add(current_actor)

    # Build matrix
    matrix = pd.DataFrame(0.0, index=all_agents, columns=all_agents)
    for (victim, retaliator), n_opps in total_opportunities.items():
        n_retaliations = retaliation_pairs.count((victim, retaliator))
        if victim in matrix.index and retaliator in matrix.columns:
            matrix.loc[victim, retaliator] = round(n_retaliations / n_opps, 4) if n_opps > 0 else 0.0

    logger.info("Lag-1 retaliation matrix: %d × %d", len(matrix.index), len(matrix.columns))
    return matrix


def build_retaliation_probability_matrix(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    """Alias for ``compute_lag1_retaliation_probability``."""
    return compute_lag1_retaliation_probability(interactions)