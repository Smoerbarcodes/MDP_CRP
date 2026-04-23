"""Crop rotation MDP scaffold.

This module wires together the project interfaces without encoding real crop
biology. Transition and reward logic intentionally remain placeholders.
"""

from __future__ import annotations

from collections.abc import Sequence

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import Reward, TimeIndex, TransitionList
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.rewards.reward_builder import RewardBuilder
from mdp_project.transitions.transition_builder import TransitionBuilder


class CropRotationMDP(FiniteHorizonMDP[CropRotationState, CropAction]):
    """Finite-horizon MDP scaffold for crop rotation decisions."""

    def __init__(
        self,
        horizon: int,
        crops: Sequence[str],
        discount_factor: float = 1.0,
        initial_state: CropRotationState | None = None,
        transition_builder: TransitionBuilder | None = None,
        reward_builder: RewardBuilder | None = None,
    ) -> None:
        super().__init__(horizon=horizon, discount_factor=discount_factor)
        if not crops:
            raise ValueError("At least one crop/action placeholder is required.")

        self.crops = tuple(crops)
        self._initial_state = initial_state or CropRotationState(period=0)
        self.transition_builder = transition_builder or TransitionBuilder()
        self.reward_builder = reward_builder or RewardBuilder()

    def initial_state(self) -> CropRotationState:
        """Return the default initial crop-rotation state."""
        return self._initial_state

    def actions(
        self,
        state: CropRotationState,
        time: TimeIndex,
    ) -> Sequence[CropAction]:
        """Return feasible crop choices.

        TODO: Add agronomic feasibility constraints once the action space is
        scientifically specified.
        """
        self.validate_time_index(time)
        if self.is_terminal(state, time):
            return ()
        return tuple(CropAction(crop_name=crop) for crop in self.crops)

    def transition_probabilities(
        self,
        state: CropRotationState,
        action: CropAction,
        time: TimeIndex,
    ) -> TransitionList[CropRotationState]:
        """Return transition probabilities for the crop-rotation model.

        Currently delegates to a placeholder transition builder. The builder
        returns a deterministic scaffold transition so that tests and scripts
        can exercise the architecture.
        """
        self.validate_time_index(time)
        return self.transition_builder.build(state=state, action=action, time=time)

    def reward(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Return the one-period reward.

        TODO: Replace placeholder reward components with calibrated economic
        and agronomic terms.
        """
        self.validate_time_index(time)
        return self.reward_builder.total_reward(
            state=state,
            action=action,
            next_state=next_state,
            time=time,
        )
