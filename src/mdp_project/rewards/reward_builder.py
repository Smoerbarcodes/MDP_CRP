"""Reward composition scaffold."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import Reward, TimeIndex


@dataclass
class RewardBuilder:
    """Compose one-period rewards from named placeholder components.

    The current methods return zero-valued placeholders. They exist to make the
    later scientific reward decomposition explicit without inventing formulas.
    """

    include_profit: bool = True
    include_disease_penalty: bool = True
    include_soil_penalty: bool = True

    def total_reward(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Return the sum of active reward components."""
        components = self.component_rewards(state, action, next_state, time)
        return sum(components.values())

    def component_rewards(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> dict[str, Reward]:
        """Return named reward components for diagnostics."""
        components: dict[str, Reward] = {}
        if self.include_profit:
            components["profit"] = self.profit_term(state, action, next_state, time)
        if self.include_disease_penalty:
            components["disease_penalty"] = self.disease_penalty(
                state,
                action,
                next_state,
                time,
            )
        if self.include_soil_penalty:
            components["soil_penalty"] = self.soil_penalty(
                state,
                action,
                next_state,
                time,
            )
        return components

    def profit_term(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Placeholder economic return term.

        TODO: Replace with calibrated gross margin, cost, and price logic.
        """
        del state, action, next_state, time
        return 0.0

    def disease_penalty(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Placeholder disease-related penalty.

        TODO: Replace with a scientifically specified disease damage function.
        """
        del state, action, next_state, time
        return 0.0

    def soil_penalty(
        self,
        state: CropRotationState,
        action: CropAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Placeholder soil-related penalty or bonus.

        TODO: Replace with a specified soil health or nutrient term.
        """
        del state, action, next_state, time
        return 0.0
