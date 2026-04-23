"""Finite-horizon MDP specialization."""

from __future__ import annotations

from abc import ABC
from typing import Generic

from mdp_project.core.types import ActionT, StateT, TimeIndex
from mdp_project.models.base_mdp import BaseMDP


class FiniteHorizonMDP(BaseMDP[StateT, ActionT], ABC, Generic[StateT, ActionT]):
    """Base class for finite-horizon MDPs.

    Stages are indexed ``0, ..., horizon - 1`` and terminal value is evaluated
    at ``time == horizon``. This convention matches standard backward induction.
    """

    def __init__(self, horizon: int, discount_factor: float = 1.0) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        if not 0.0 <= discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1].")
        self.horizon = horizon
        self.discount_factor = discount_factor

    def stages(self) -> range:
        """Return decision stages in chronological order."""
        return range(self.horizon)

    def backward_stages(self) -> range:
        """Return decision stages in reverse order for dynamic programming."""
        return range(self.horizon - 1, -1, -1)

    def validate_time_index(self, time: TimeIndex) -> None:
        """Raise if ``time`` is outside the finite-horizon convention."""
        if time < 0 or time > self.horizon:
            raise ValueError(f"time must be between 0 and {self.horizon}, got {time}.")

    def is_terminal(self, state: StateT, time: TimeIndex) -> bool:
        """Terminal states occur at or beyond the planning horizon by default."""
        del state
        return time >= self.horizon
