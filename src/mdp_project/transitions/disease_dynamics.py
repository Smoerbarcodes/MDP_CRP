"""Disease dynamics placeholders."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import TimeIndex


@dataclass
class DiseaseDynamics:
    """Placeholder for disease-related state evolution."""

    def next_disease_pressure(
        self,
        state: CropRotationState,
        action: CropAction,
        time: TimeIndex,
    ) -> float:
        """Return the next disease pressure placeholder.

        TODO: Implement disease carryover, crop susceptibility, and uncertainty
        only after the scientific model has been specified.
        """
        del action, time
        return state.disease_pressure
