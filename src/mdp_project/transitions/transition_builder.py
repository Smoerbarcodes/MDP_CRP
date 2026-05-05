"""Transition law composition for the baseline crop-rotation model."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState, FieldState
from mdp_project.core.types import TimeIndex, TransitionList
from mdp_project.models.crop_rotation_params import CropRotationParameters
from mdp_project.transitions.disease_dynamics import DiseaseDynamics
from mdp_project.transitions.soil_dynamics import SoilDynamics


@dataclass(slots=True)
class TransitionBuilder:
    """Combine deterministic intensity and stochastic health dynamics."""

    parameters: CropRotationParameters
    disease_dynamics: DiseaseDynamics = field(init=False)
    soil_dynamics: SoilDynamics = field(init=False)
    _q_vectors: tuple[tuple[int, ...], ...] = field(init=False)
    _spatial_matrix_cache: dict[tuple[CropRegime, ...], Any] = field(
        default_factory=dict,
        init=False,
    )
    _spatial_distribution_cache: dict[
        tuple[tuple[int, ...], tuple[CropRegime, ...]],
        tuple[tuple[float, ...], ...],
    ] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.disease_dynamics = DiseaseDynamics(
            structural=self.parameters.structural,
            health=self.parameters.health,
        )
        self.soil_dynamics = SoilDynamics(parameters=self.parameters.structural)
        self._q_vectors = tuple(
            tuple(q_vector)
            for q_vector in product(
                self.parameters.structural.q_levels,
                repeat=self.parameters.structural.num_fields,
            )
        )

    def build(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
    ) -> TransitionList[CropRotationState]:
        """Return the full farm-level transition kernel.

        The local carryover vector is enumerated first. Conditional on each
        intermediate vector, the spatial component couples fields through the
        incoming pressure calculation before realised health pressure is drawn.
        """
        del time
        self._validate_state_action(state, action)

        z_next = tuple(
            self.soil_dynamics.next_intensity(field.z, crop)
            for field, crop in zip(state.fields, action.crops, strict=True)
        )
        local_probabilities = np.fromiter(
            (
                self.disease_dynamics.intermediate_probability(
                    state=state,
                    action=action,
                    intermediate_q=intermediate_q,
                )
                for intermediate_q in self._q_vectors
            ),
            dtype=float,
            count=len(self._q_vectors),
        )
        final_probabilities = local_probabilities @ self._spatial_matrix(action)

        return tuple(
            (
                CropRotationState(
                    tuple(
                        FieldState(z=z, q=q)
                        for z, q in zip(z_next, realised_q, strict=True)
                    )
                ),
                float(probability),
            )
            for realised_q, probability in zip(
                self._q_vectors,
                final_probabilities,
                strict=True,
            )
            if probability > 0.0
        )

    def _spatial_matrix(self, action: CropRotationAction) -> Any:
        """Return matrix P(realised q | intermediate q) for an action."""
        cache_key = tuple(action.crops)
        if cache_key not in self._spatial_matrix_cache:
            matrix = np.zeros((len(self._q_vectors), len(self._q_vectors)), dtype=float)
            for row_index, intermediate_q in enumerate(self._q_vectors):
                realised_distributions = self._realised_distributions(
                    intermediate_q=intermediate_q,
                    action=action,
                    num_fields=self.parameters.structural.num_fields,
                )
                for column_index, realised_q in enumerate(self._q_vectors):
                    probability = 1.0
                    for field_index, q in enumerate(realised_q):
                        probability *= realised_distributions[field_index][q]
                    matrix[row_index, column_index] = probability
            self._spatial_matrix_cache[cache_key] = matrix
        return self._spatial_matrix_cache[cache_key]

    def _realised_distributions(
        self,
        intermediate_q: tuple[int, ...],
        action: CropRotationAction,
        num_fields: int,
    ) -> tuple[tuple[float, ...], ...]:
        cache_key = (intermediate_q, tuple(action.crops))
        if cache_key not in self._spatial_distribution_cache:
            self._spatial_distribution_cache[cache_key] = tuple(
                self.disease_dynamics.realised_pressure_distribution(
                    intermediate_q=intermediate_q[field_index],
                    pressure_class=self.disease_dynamics.pressure_class(
                        self.disease_dynamics.incoming_spatial_pressure(
                            intermediate_q=intermediate_q,
                            action=action,
                            field_index=field_index,
                        )
                    ),
                    crop=action.crops[field_index],
                )
                for field_index in range(num_fields)
            )
        return self._spatial_distribution_cache[cache_key]

    def _validate_state_action(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> None:
        if state.num_fields != self.parameters.structural.num_fields:
            raise ValueError("State field count does not match model parameters.")
        if len(action.crops) != self.parameters.structural.num_fields:
            raise ValueError("Action field count does not match model parameters.")
