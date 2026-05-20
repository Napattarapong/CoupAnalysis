"""Behavioral proxy — extract personality-relevant features from chat text."""

from __future__ import annotations

import pandas as pd
import numpy as np

from coup_analysis.utils.helpers import setup_logging

logger = setup_logging(__name__)

# Keyword lists for behavioral analysis
THREAT_KEYWORDS = [
    "remember", "regret", "pay", "revenge", "target", "destroy",
    "eliminate", "enemy", "threat", "blood", "hunt", "finish",
    "watch out", "mark my", "never forget", "you'll", "your loss",
]

COOPERATION_KEYWORDS = [
    "together", "ally", "alliance", "trust", "friend", "help",
    "cooperate", "team", "partner", "protect", "safe", "peace",
    "fair", "deal", "agree", "respect", "collaborate",
]

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def extract_features(chat: pd.DataFrame) -> pd.DataFrame:
    """Extract message-level behavioral features.

    Adds columns: msg_length, sentiment, first_person_rate,
    question_rate, exclamation_rate, threat_score, cooperation_score.

    Parameters
    ----------
    chat : pd.DataFrame
        Must have ``sender`` and ``message`` columns.

    Returns
    -------
    pd.DataFrame
        Original chat with feature columns appended.
    """
    df = chat.copy()
    messages = df["message"].astype(str)

    df["msg_length"] = messages.str.len()
    df["word_count"] = messages.str.split().str.len()

    # Simple sentiment proxy: ratio of positive to negative words
    # Using a small built-in lexicon
    positive_words = {
        "good", "great", "nice", "happy", "love", "wonderful", "excellent",
        "safe", "peace", "friend", "trust", "fair", "agree", "smart",
        "confident", "calm", "easy", "smooth",
    }
    negative_words = {
        "bad", "worse", "terrible", "hate", "angry", "stupid", "wrong",
        "threat", "danger", "fear", "afraid", "risk", "lose", "loss",
        "dead", "die", "kill", "destroy", "regret", "revenge",
    }

    def _sentiment(text: str) -> float:
        words = set(text.lower().split())
        pos = sum(1 for w in words if w in positive_words)
        neg = sum(1 for w in words if w in negative_words)
        total = pos + neg
        return (pos - neg) / total if total > 0 else 0.0

    df["sentiment"] = messages.apply(_sentiment)

    # First-person pronoun rate
    def _first_person_rate(text: str) -> float:
        words = text.lower().split()
        if not words:
            return 0.0
        first_person = sum(1 for w in words if w in ("i", "me", "my", "mine", "myself"))
        return first_person / len(words)

    df["first_person_rate"] = messages.apply(_first_person_rate)

    # Question rate
    df["question_rate"] = messages.str.count(r"\?") / (df["word_count"].replace(0, 1))

    # Exclamation rate
    df["exclamation_rate"] = messages.str.count(r"!") / (df["word_count"].replace(0, 1))

    # Threat keyword score
    def _threat_score(text: str) -> float:
        text_lower = text.lower()
        return sum(1 for kw in THREAT_KEYWORDS if kw in text_lower)

    df["threat_score"] = messages.apply(_threat_score)

    # Cooperation keyword score
    def _cooperation_score(text: str) -> float:
        text_lower = text.lower()
        return sum(1 for kw in COOPERATION_KEYWORDS if kw in text_lower)

    df["cooperation_score"] = messages.apply(_cooperation_score)

    logger.info("Behavioral features extracted: %d messages", len(df))
    return df


FEATURE_NAMES = [
    "msg_length", "word_count", "sentiment", "first_person_rate",
    "question_rate", "exclamation_rate", "threat_score", "cooperation_score",
]


def aggregate_features(chat_with_features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-message features to per-agent (mean + std).

    Returns a DataFrame with agents as index and 16 columns
    (8 features × {mean, std}).
    """
    if chat_with_features.empty:
        return pd.DataFrame()

    grouped = chat_with_features.groupby("sender")
    rows = []
    for agent, grp in grouped:
        row = {"agent": agent}
        for feat in FEATURE_NAMES:
            if feat in grp.columns:
                row[f"{feat}_mean"] = round(float(grp[feat].mean()), 4)
                row[f"{feat}_std"] = round(float(grp[feat].std()), 4)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("agent")
    logger.info("Behavioral profiles aggregated for %d agents", len(df))
    return df


def correlate_with_ground_truth(
    behavioral: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> pd.DataFrame:
    """Compute correlation matrix (behavioral features × ground-truth traits)."""
    from scipy.stats import pearsonr

    common = behavioral.index.intersection(ground_truth.index)
    if len(common) < 3:
        return pd.DataFrame()

    b = behavioral.loc[common]
    gt = ground_truth.loc[common]

    rows = []
    for feat in behavioral.columns:
        for trait in TRAIT_NAMES:
            if trait not in gt.columns:
                continue
            x = pd.to_numeric(b[feat], errors="coerce").dropna()
            y = pd.to_numeric(gt[trait], errors="coerce").dropna()
            common_idx = x.index.intersection(y.index)
            if len(common_idx) >= 3:
                r, p = pearsonr(x.loc[common_idx], y.loc[common_idx])
                rows.append({
                    "behavioral_feature": feat,
                    "personality_trait": trait,
                    "pearson_r": round(float(r), 4),
                    "p_value": round(float(p), 4),
                })

    return pd.DataFrame(rows)


def best_proxy_scores(
    correlation: pd.DataFrame,
    behavioral: pd.DataFrame,
) -> pd.DataFrame:
    """For each trait, pick the behavioral feature with strongest |r| and use it as proxy.

    Returns a DataFrame with agents as index and trait columns.
    """
    if correlation.empty:
        return pd.DataFrame()

    rows = []
    for trait in TRAIT_NAMES:
        trait_corrs = correlation[correlation["personality_trait"] == trait]
        if trait_corrs.empty:
            continue
        # Pick feature with highest absolute r
        best = trait_corrs.loc[trait_corrs["pearson_r"].abs().idxmax()]
        best_feat = best["behavioral_feature"]
        # Normalize that feature to [0, 1] across agents
        if best_feat in behavioral.columns:
            vals = behavioral[best_feat]
            normalized = (vals - vals.min()) / (vals.max() - vals.min()) if vals.max() > vals.min() else pd.Series(0.5, index=vals.index)
            for agent, score in normalized.items():
                rows.append({
                    "agent": agent,
                    "trait": trait,
                    "proxy_feature": best_feat,
                    "proxy_r": best["pearson_r"],
                    "proxy_score": round(float(score), 4),
                })

    if not rows:
        return pd.DataFrame()

    # Pivot to agent × trait
    df = pd.DataFrame(rows)
    pivoted = df.pivot_table(index="agent", columns="trait", values="proxy_score", aggfunc="first")
    logger.info("Best behavioral proxy scores computed for %d traits", len(pivoted.columns))
    return pivoted