"""Soil dynamics placeholders."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import TimeIndex


@dataclass
class SoilDynamics:
    """Placeholder for soil-related state evolution."""

    def next_soil_health_index(
        self,
        state: CropRotationState,
        action: CropAction,
        time: TimeIndex,
    ) -> float:
        """Return the next soil health placeholder.

        TODO: Implement soil nutrient, structure, or health dynamics after the
        state variables and empirical assumptions are chosen.
        """
        del action, time
        return state.soil_health_index
