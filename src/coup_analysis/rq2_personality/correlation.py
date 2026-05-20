"""Correlation — compare predicted vs ground-truth personality scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from coup_analysis.utils.helpers import setup_logging

logger = setup_logging(__name__)

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def compute_per_trait_correlation(
    predicted: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlation per Big Five trait.

    Both DataFrames must have agents as index and matching trait columns.
    Only agents present in *both* DataFrames are included.

    Returns
    -------
    pd.DataFrame
        Columns: trait, n_agents, pearson_r, pearson_p, spearman_rho, spearman_p.
    """
    common_agents = predicted.index.intersection(ground_truth.index)
    if len(common_agents) < 3:
        logger.warning("Fewer than 3 common agents (%d) — correlations unreliable.", len(common_agents))
        return pd.DataFrame()

    pred = predicted.loc[common_agents]
    gt = ground_truth.loc[common_agents]

    rows: list[dict] = []
    for trait in TRAIT_NAMES:
        if trait not in pred.columns or trait not in gt.columns:
            logger.warning("Trait '%s' missing from one DataFrame.", trait)
            continue

        p_vals = pd.to_numeric(pred[trait], errors="coerce").dropna()
        g_vals = pd.to_numeric(gt[trait], errors="coerce").dropna()
        common_idx = p_vals.index.intersection(g_vals.index)
        if len(common_idx) < 3:
            rows.append(
                {
                    "trait": trait,
                    "n_agents": len(common_idx),
                    "pearson_r": float("nan"),
                    "pearson_p": float("nan"),
                    "spearman_rho": float("nan"),
                    "spearman_p": float("nan"),
                }
            )
            continue

        p_arr = p_vals.loc[common_idx].values
        g_arr = g_vals.loc[common_idx].values

        pr, pp = pearsonr(p_arr, g_arr)
        sr, sp = spearmanr(p_arr, g_arr)
        sp = sp if not np.isnan(sp) else 1.0  # spearmanr returns nan when n is small

        rows.append(
            {
                "trait": trait,
                "n_agents": len(common_idx),
                "pearson_r": round(float(pr), 4),
                "pearson_p": round(float(pp), 4),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 4),
            }
        )

    df = pd.DataFrame(rows)
    logger.info("Correlation computed for %d traits", len(df))
    return df


def compute_cross_correlation_matrix(
    predicted: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 10×10 cross-correlation matrix (5 predicted × 5 ground-truth traits).

    Returns a DataFrame with predicted traits as rows and ground-truth traits
    as columns, containing Pearson r values.
    """
    common_agents = predicted.index.intersection(ground_truth.index)
    if len(common_agents) < 3:
        return pd.DataFrame()

    pred = predicted.loc[common_agents]
    gt = ground_truth.loc[common_agents]

    matrix: dict[str, list] = {}
    for gt_trait in TRAIT_NAMES:
        col_vals: list[float] = []
        for p_trait in TRAIT_NAMES:
            if p_trait in pred.columns and gt_trait in gt.columns:
                p_arr = pd.to_numeric(pred[p_trait], errors="coerce").dropna().values
                g_arr = pd.to_numeric(gt[gt_trait], errors="coerce").dropna().values
                min_len = min(len(p_arr), len(g_arr))
                if min_len >= 3:
                    r, _ = pearsonr(p_arr[:min_len], g_arr[:min_len])
                    col_vals.append(round(float(r), 4))
                else:
                    col_vals.append(float("nan"))
            else:
                col_vals.append(float("nan"))
        matrix[gt_trait] = col_vals

    return pd.DataFrame(matrix, index=TRAIT_NAMES)