"""Abstract base interface for Markov Decision Processes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Generic

from mdp_project.core.types import ActionT, Reward, StateT, TimeIndex, TransitionList


class BaseMDP(ABC, Generic[StateT, ActionT]):
    """Common interface for MDP models.

    Implementations must encode the Markov property: transition probabilities
    and rewards at time ``t`` depend on the current state and action, not on the
    full historical trajectory.
    """

    @abstractmethod
    def initial_state(self) -> StateT:
        """Return the starting state used by default experiments."""

    @abstractmethod
    def actions(self, state: StateT, time: TimeIndex) -> Sequence[ActionT]:
        """Return feasible actions in ``state`` at stage ``time``."""

    @abstractmethod
    def transition_probabilities(
        self,
        state: StateT,
        action: ActionT,
        time: TimeIndex,
    ) -> TransitionList[StateT]:
        """Return ``(next_state, probability)`` pairs for one transition step."""

    @abstractmethod
    def reward(
        self,
        state: StateT,
        action: ActionT,
        next_state: StateT,
        time: TimeIndex,
    ) -> Reward:
        """Return the one-step reward for ``state -> next_state`` under ``action``."""

    @abstractmethod
    def is_terminal(self, state: StateT, time: TimeIndex) -> bool:
        """Return whether no further decisions should be made."""
