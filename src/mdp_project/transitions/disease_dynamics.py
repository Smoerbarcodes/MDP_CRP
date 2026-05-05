"""Potato-health pressure dynamics for the baseline crop-rotation model."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_params import (
    HealthTransitionParameters,
    StructuralParameters,
)


@dataclass(frozen=True, slots=True)
class DiseaseDynamics:
    """Local carryover and within-year spatial pressure components."""

    structural: StructuralParameters
    health: HealthTransitionParameters

    def local_carryover_distribution(
        self,
        z: int,
        q: int,
        crop: CropRegime,
    ) -> tuple[float, ...]:
        """Return ``p_s(q_tilde | z, q, k)``."""
        return self.health.local_carryover[(z, q, crop)]

    def incoming_spatial_pressure(
        self,
        intermediate_q: tuple[int, ...],
        action: CropRotationAction,
        field_index: int,
    ) -> float:
        """Return incoming spatial pressure for one field."""
        if action.crops[field_index] != CropRegime.POTATO:
            return 0.0

        pressure = 0.0
        for source_index, source_crop in enumerate(action.crops):
            if source_index == field_index or source_crop != CropRegime.POTATO:
                continue
            pressure += (
                intermediate_q[source_index]
                * self.health.infection_matrix[field_index][source_index]
            )
        return pressure

    def pressure_class(self, pressure: float) -> str:
        """Discretise incoming pressure into low, medium, or high."""
        if pressure <= self.health.delta_1:
            return "low"
        if pressure <= self.health.delta_2:
            return "medium"
        return "high"

    def spatial_contribution_distribution(
        self,
        pressure_class: str,
        crop: CropRegime,
    ) -> tuple[float, ...]:
        """Return the distribution of the within-year spatial contribution."""
        if crop == CropRegime.WHEAT:
            return (1.0, 0.0, 0.0)
        return self.health.spatial_probabilities[pressure_class]

    def realised_pressure_distribution(
        self,
        intermediate_q: int,
        pressure_class: str,
        crop: CropRegime,
    ) -> tuple[float, ...]:
        """Return ``psi(q | q_tilde, pressure_class, crop)``."""
        spatial_distribution = self.spatial_contribution_distribution(
            pressure_class=pressure_class,
            crop=crop,
        )
        probabilities: list[float] = []
        for q in self.structural.q_levels:
            if q < intermediate_q:
                probabilities.append(0.0)
            elif q == intermediate_q:
                probabilities.append(
                    sum(
                        spatial_distribution[a]
                        for a in self.structural.q_levels
                        if a <= intermediate_q
                    )
                )
            else:
                probabilities.append(spatial_distribution[q])
        return tuple(probabilities)

    def intermediate_probability(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        intermediate_q: tuple[int, ...],
    ) -> float:
        """Return the independent local carryover probability of a q-vector."""
        probability = 1.0
        for field, crop, q_tilde in zip(
            state.fields,
            action.crops,
            intermediate_q,
            strict=True,
        ):
            local_distribution = self.local_carryover_distribution(
                z=field.z,
                q=field.q,
                crop=crop,
            )
            probability *= local_distribution[q_tilde]
        return probability
