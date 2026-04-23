"""Logging utilities for experiments and scripts."""

from __future__ import annotations

import logging


def setup_logger(
    name: str = "mdp_project",
    level: str | int = "INFO",
) -> logging.Logger:
    """Create or update a project logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
