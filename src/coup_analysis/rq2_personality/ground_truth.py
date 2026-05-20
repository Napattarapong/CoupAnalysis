"""Ground truth — load agent personality scores from CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)


def load_ground_truth(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the agent personality ground-truth CSV.

    Returns a DataFrame with agent as index and Big Five trait columns:
    ``openness``, ``conscientiousness``, ``extraversion``,
    ``agreeableness``, ``neuroticism`` — all in [0, 1] range.
    """
    if csv_path is None:
        cfg = load_config()
        csv_path = get_project_root() / cfg["personality"]["ground_truth_csv"]
    csv_path = Path(csv_path)

    if not csv_path.exists():
        logger.warning("Ground truth CSV not found at %s — returning empty DataFrame.", csv_path)
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    df = df.set_index("agent")
    logger.info("Loaded ground-truth personalities for %d agents", len(df))
    return df