"""Utility helpers — path resolution, logging, configuration."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT: Path | None = None


def get_project_root() -> Path:
    """Resolve the project root directory relative to this source file.

    Uses ``src/coup_analysis/utils/`` → project root traversal,
    making the pipeline immune to the working directory at runtime.
    """
    global _PROJECT_ROOT
    if _PROJECT_ROOT is None:
        _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    return _PROJECT_ROOT


def load_config() -> dict[str, Any]:
    """Load ``config/config.yaml`` from the project root."""
    config_path = get_project_root() / "config" / "config.yaml"
    with open(config_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def setup_logging(name: str = "coup_analysis", level: int = logging.INFO) -> logging.Logger:
    """Configure a logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
