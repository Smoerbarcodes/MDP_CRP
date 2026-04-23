"""Transition law composition scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import TimeIndex, TransitionList
from mdp_project.transitions.disease_dynamics import DiseaseDynamics
from mdp_project.transitions.soil_dynamics import SoilDynamics


@dataclass
class TransitionBuilder:
    """Combine transition components into a full MDP transition law."""

    disease_dynamics: DiseaseDynamics = field(default_factory=DiseaseDynamics)
    soil_dynamics: SoilDynamics = field(default_factory=SoilDynamics)

    def build(
        self,
        state: CropRotationState,
        action: CropAction,
        time: TimeIndex,
    ) -> TransitionList[CropRotationState]:
        """Return placeholder transition probabilities.

        TODO: Replace the deterministic scaffold with a scientifically defined
        joint transition over crop, disease, soil, and other state variables.
        """
        next_disease_pressure = self.disease_dynamics.next_disease_pressure(
            state=state,
            action=action,
            time=time,
        )
        next_soil_health_index = self.soil_dynamics.next_soil_health_index(
            state=state,
            action=action,
            time=time,
        )
        next_state = CropRotationState(
            period=time + 1,
            last_crop=action.crop_name,
            disease_pressure=next_disease_pressure,
            soil_health_index=next_soil_health_index,
        )
        return ((next_state, 1.0),)
