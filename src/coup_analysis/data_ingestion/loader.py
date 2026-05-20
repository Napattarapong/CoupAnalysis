"""Loader — discover and load JSON game files from the ``scheduled/`` directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from coup_analysis.utils.helpers import get_project_root, load_config, setup_logging

logger = setup_logging(__name__)


def discover_game_files(data_dir: str | Path | None = None) -> list[Path]:
    """Return a sorted list of game JSON file paths.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory containing game JSON files.  If *None*, resolved from
        ``config/config.yaml`` → ``paths.data_dir``.
    """
    cfg = load_config()
    if data_dir is None:
        data_dir = get_project_root() / cfg["paths"]["data_dir"]
    else:
        data_dir = Path(data_dir)

    pattern = cfg["paths"]["game_pattern"]
    files = sorted(data_dir.glob(pattern))
    if not files:
        logger.warning("No game files found matching '%s' in %s", pattern, data_dir)
    else:
        logger.info("Discovered %d game file(s) in %s", len(files), data_dir)
    return files


def load_game_file(path: Path) -> dict[str, Any] | None:
    """Load a single game JSON file and return the parsed dict.

    Returns *None* (and logs a warning) if the file is malformed.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        logger.debug("Loaded %s", path.name)
        return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Skipping malformed file %s: %s", path.name, exc)
        return None


def load_all_games(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Discover and load *all* valid game JSON files.

    Returns a list of parsed game dicts (skipping malformed files).
    """
    files = discover_game_files(data_dir)
    games: list[dict[str, Any]] = []
    for fpath in files:
        game = load_game_file(fpath)
        if game is not None:
            games.append(game)
    logger.info("Successfully loaded %d / %d games", len(games), len(files))
    return games
