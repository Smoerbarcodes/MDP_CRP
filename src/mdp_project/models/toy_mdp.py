"""Tiny fully specified finite-horizon MDP used to validate the code path.

This module is intentionally separate from the crop-rotation scaffold. Its
purpose is only to verify that configuration, solving, rollout, evaluation,
tests, and scripts all work end to end on a small exact example.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mdp_project.core.states import GenericState
from mdp_project.core.types import Reward, TimeIndex, TransitionList
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP


@dataclass(frozen=True)
class ToyAction:
    """Small hashable action for the toy validation model."""

    name: str


class ToyMDP(FiniteHorizonMDP[GenericState, ToyAction]):
    """A tiny exact MDP for milestone-one integration tests.

    The model has two states:
    - ``low``: the system has not been prepared yet.
    - ``goal``: the system is ready to yield reward.

    For the default horizon ``2``, the optimal plan is:
    1. ``invest`` at time 0, paying a cost of ``-1`` and moving to ``goal``.
    2. ``harvest`` at time 1, receiving reward ``+3``.

    The resulting optimal value from the initial state is therefore ``2``.
    """

    def __init__(self, horizon: int = 2, discount_factor: float = 1.0) -> None:
        super().__init__(horizon=horizon, discount_factor=discount_factor)
        self.low = GenericState("low")
        self.goal = GenericState("goal")
        self.invest = ToyAction("invest")
        self.wait = ToyAction("wait")
        self.harvest = ToyAction("harvest")
        self.rest = ToyAction("rest")

    def initial_state(self) -> GenericState:
        """Return the initial state for the toy problem."""
        return self.low

    def actions(self, state: GenericState, time: TimeIndex) -> Sequence[ToyAction]:
        """Return the small action set for the current toy state."""
        self.validate_time_index(time)
        if self.is_terminal(state, time):
            return ()
        if state == self.low:
            return (self.invest, self.wait)
        if state == self.goal:
            return (self.harvest, self.rest)
        raise KeyError(f"Unknown toy state: {state!r}")

    def transition_probabilities(
        self,
        state: GenericState,
        action: ToyAction,
        time: TimeIndex,
    ) -> TransitionList[GenericState]:
        """Return deterministic transitions for the toy validation model."""
        self.validate_time_index(time)
        del time
        if state == self.low and action == self.invest:
            return ((self.goal, 1.0),)
        if state == self.low and action == self.wait:
            return ((self.low, 1.0),)
        if state == self.goal and action in (self.harvest, self.rest):
            return ((self.goal, 1.0),)
        raise KeyError(f"Invalid toy transition for state={state!r}, action={action!r}")

    def reward(
        self,
        state: GenericState,
        action: ToyAction,
        next_state: GenericState,
        time: TimeIndex,
    ) -> Reward:
        """Return the one-step reward used in hand-checkable tests."""
        del next_state, time
        if state == self.low and action == self.invest:
            return -1.0
        if state == self.low and action == self.wait:
            return 0.0
        if state == self.goal and action == self.harvest:
            return 3.0
        if state == self.goal and action == self.rest:
            return 0.0
        raise KeyError(
            f"Invalid toy reward lookup for state={state!r}, action={action!r}"
        )

    def states(self) -> tuple[GenericState, ...]:
        """Return the full enumerable toy state space."""
        return (self.low, self.goal)
