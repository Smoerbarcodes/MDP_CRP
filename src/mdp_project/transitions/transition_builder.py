"""Transition law composition for the baseline crop-rotation model."""

from __future__ import annotations

from collections.abc import Callable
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
    _field_state_cache: dict[tuple[int, int], FieldState] = field(
        default_factory=dict,
        init=False,
    )
    _state_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], CropRotationState] = (
        field(default_factory=dict, init=False)
    )
    _next_intensity_cache: dict[tuple[int, CropRegime], int] = field(
        default_factory=dict,
        init=False,
    )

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
        self._field_state_cache = {
            (z, q): FieldState(z=z, q=q)
            for z in self.parameters.structural.z_levels
            for q in self.parameters.structural.q_levels
        }
        self._next_intensity_cache = {
            (z, crop): self.soil_dynamics.next_intensity(z, crop)
            for z in self.parameters.structural.z_levels
            for crop in CropRegime
        }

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
            self._next_intensity_cache[(field.z, crop)]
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
                self._state(z_next, realised_q),
                float(probability),
            )
            for realised_q, probability in zip(
                self._q_vectors,
                final_probabilities,
                strict=True,
            )
            if probability > 0.0
        )

    def build_indexed(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
        state_index: Callable[[tuple[int, ...], tuple[int, ...]], int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return next-state indices and probabilities for the transition kernel."""
        next_indices, probabilities, _q_marginals = self.build_indexed_with_marginals(
            state=state,
            action=action,
            time=time,
            state_index=state_index,
        )
        return next_indices, probabilities

    def build_indexed_with_marginals(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
        state_index: Callable[[tuple[int, ...], tuple[int, ...]], int],
    ) -> tuple[np.ndarray, np.ndarray, tuple[tuple[float, ...], ...]]:
        """Return indexed transitions plus field-level next-q marginals."""
        del time
        self._validate_state_action(state, action)

        z_next = tuple(
            self._next_intensity_cache[(field.z, crop)]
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
        positive = final_probabilities > 0.0
        next_indices = np.fromiter(
            (
                state_index(z_next, realised_q)
                for realised_q, keep in zip(self._q_vectors, positive, strict=True)
                if keep
            ),
            dtype=np.int32,
            count=int(positive.sum()),
        )
        probabilities = final_probabilities[positive].astype(float, copy=False)
        q_marginals = [
            [0.0 for _q in self.parameters.structural.q_levels]
            for _field in range(self.parameters.structural.num_fields)
        ]
        for realised_q, probability in zip(
            self._q_vectors,
            final_probabilities,
            strict=True,
        ):
            if probability <= 0.0:
                continue
            for field_index, q in enumerate(realised_q):
                q_marginals[field_index][q] += float(probability)
        return (
            next_indices,
            probabilities,
            tuple(tuple(field_marginal) for field_marginal in q_marginals),
        )

    def _state(
        self,
        z_values: tuple[int, ...],
        q_values: tuple[int, ...],
    ) -> CropRotationState:
        cache_key = (z_values, q_values)
        if cache_key not in self._state_cache:
            self._state_cache[cache_key] = CropRotationState(
                tuple(
                    self._field_state_cache[(z, q)]
                    for z, q in zip(z_values, q_values, strict=True)
                )
            )
        return self._state_cache[cache_key]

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
