"""Random seed utilities."""

from __future__ import annotations

import random

import numpy as np


def set_random_seed(seed: int) -> None:
    """Set common random seeds used by this project."""
    random.seed(seed)
    np.random.seed(seed)
