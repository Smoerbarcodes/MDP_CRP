"""Nitrogen-constrained crop-rotation MDP variant."""

from __future__ import annotations

from itertools import product

import numpy as np

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState, FieldState
from mdp_project.core.types import TimeIndex, TransitionList
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import CropRotationParameters
from mdp_project.utils.validation import validate_transition_probabilities


def total_nitrogen_from_z(
    z_values: tuple[int, ...],
    parameters: CropRotationParameters,
) -> float:
    """Return potato-equivalent nitrogen implied by an intensity vector."""
    production = parameters.production
    structural = parameters.structural
    if len(z_values) != structural.num_fields:
        raise ValueError("Potato-intensity vector length must match num_fields.")
    return sum(
        field.area
        * production.nitrogen[CropRegime.POTATO]
        * production.nitrogen_adjustment[CropRegime.POTATO][z]
        for z, field in zip(z_values, structural.field_parameters, strict=True)
    )


def total_nitrogen_from_action_current_z(
    action: CropRotationAction,
    z_values: tuple[int, ...],
    parameters: CropRotationParameters,
) -> float:
    """Return nitrogen input induced by an action at current intensity."""
    production = parameters.production
    structural = parameters.structural
    if len(z_values) != structural.num_fields:
        raise ValueError("Potato-intensity vector length must match num_fields.")
    if len(action.crops) != structural.num_fields:
        raise ValueError("Action length must match num_fields.")
    return sum(
        field.area
        * production.nitrogen[crop]
        * production.nitrogen_adjustment[crop][z]
        for z, crop, field in zip(
            z_values,
            action.crops,
            structural.field_parameters,
            strict=True,
        )
    )


def is_nitrogen_feasible_z(
    z_values: tuple[int, ...],
    parameters: CropRotationParameters,
    nitrogen_limit: float,
    *,
    tolerance: float = 1e-9,
) -> bool:
    """Return whether ``z_values`` satisfies the configured nitrogen limit."""
    return total_nitrogen_from_z(z_values, parameters) <= nitrogen_limit + tolerance


class NitrogenLimitCropRotationMDP(CropRotationMDP):
    """Crop-rotation MDP with a farm-level nitrogen limit on state-action pairs."""

    def __init__(
        self,
        parameters: CropRotationParameters,
        nitrogen_limit: float,
        horizon: int = 5,
        discount_factor: float = 1.0,
    ) -> None:
        super().__init__(
            parameters=parameters,
            horizon=horizon,
            discount_factor=discount_factor,
        )
        self.nitrogen_limit = float(nitrogen_limit)
        self._z_feasibility_cache: dict[tuple[int, ...], bool] = {}
        self._next_z_cache: dict[
            tuple[CropRotationState, CropRotationAction],
            tuple[int, ...],
        ] = {}
        self._action_nitrogen_cache: dict[
            tuple[CropRotationState, CropRotationAction],
            float,
        ] = {}

    def actions(
        self,
        state: CropRotationState,
        time: TimeIndex,
    ) -> tuple[CropRotationAction, ...]:
        """Return actions whose planting-time nitrogen input is feasible."""
        actions = tuple(super().actions(state, time))
        if not actions:
            return actions
        return tuple(
            action
            for action in actions
            if self.is_nitrogen_feasible_action(state, action)
        )

    def transition_probabilities(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
    ) -> TransitionList[CropRotationState]:
        """Return transitions, rejecting actions that violate the nitrogen limit."""
        self._validate_nitrogen_feasible_action(state, action)
        key = (state, action)
        if key not in self._transition_cache:
            transitions = self.transition_builder.build(
                state=state,
                action=action,
                time=time,
            )
            validate_transition_probabilities(transitions)
            self._transition_cache[key] = transitions
        return self._transition_cache[key]

    def transition_indices_probabilities(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return indexed transitions for nitrogen-feasible state-action pairs."""
        self._validate_nitrogen_feasible_action(state, action)
        return super().transition_indices_probabilities(state, action, time)

    def states(self) -> tuple[CropRotationState, ...]:
        """Enumerate states reachable through nitrogen-feasible actions."""
        if self._reachable_states_cache is None:
            seen: set[CropRotationState] = {self.initial_state()}
            frontier: set[CropRotationState] = {self.initial_state()}
            for time in self.stages():
                next_frontier: set[CropRotationState] = set()
                for state in frontier:
                    for action in self.actions(state, time):
                        for next_state, _probability in self.transition_probabilities(
                            state,
                            action,
                            time,
                        ):
                            if next_state not in seen:
                                seen.add(next_state)
                                next_frontier.add(next_state)
                frontier = next_frontier
            self._reachable_states_cache = tuple(seen)
        return self._reachable_states_cache

    def state_indices_by_time(self) -> dict[TimeIndex, tuple[int, ...]]:
        """Return indices reachable through nitrogen-feasible actions."""
        if self._state_indices_by_time_cache is not None:
            return self._state_indices_by_time_cache

        structural = self.parameters.structural
        full_state_indices = tuple(range(self.num_indexed_states))
        initial_z = tuple(field.z for field in self.initial_state().fields)
        reachable_z_by_time: dict[TimeIndex, set[tuple[int, ...]]] = {0: {initial_z}}
        distributions: dict[TimeIndex, tuple[int, ...]] = {
            0: (self.state_index(self.initial_state()),)
        }
        for time in self.stages():
            next_z_values: set[tuple[int, ...]] = set()
            for z_values in reachable_z_by_time[time]:
                state = CropRotationState(
                    tuple(FieldState(z=z, q=0) for z in z_values)
                )
                for action in self.actions(state, time):
                    next_z_values.add(self._next_z_values(state, action))
            reachable_z_by_time[time + 1] = next_z_values
            next_indices = {
                self._state_index_from_components(z_values, q_values)
                for z_values in next_z_values
                for q_values in product(
                    structural.q_levels,
                    repeat=structural.num_fields,
                )
            }
            distributions[time + 1] = tuple(next_indices)
            if len(next_indices) == self.num_indexed_states:
                for future_time in range(time + 2, self.horizon + 1):
                    distributions[future_time] = full_state_indices
                break

        self._state_indices_by_time_cache = distributions
        return self._state_indices_by_time_cache

    def state_from_index(self, state_index: int) -> CropRotationState:
        """Return the state represented by ``state_index``."""
        if self._state_by_index_cache is None:
            structural = self.parameters.structural
            local_states = tuple(
                FieldState(z=z, q=q)
                for z in structural.z_levels
                for q in structural.q_levels
            )
            all_states: list[CropRotationState] = []
            for fields in product(local_states, repeat=structural.num_fields):
                state = CropRotationState(tuple(fields))
                if (
                    state == self.initial_state()
                    or self.is_nitrogen_feasible_state(state)
                ):
                    all_states.append(state)
                else:
                    all_states.append(state)
            self._state_by_index_cache = tuple(all_states)
        return self._state_by_index_cache[state_index]

    def is_nitrogen_feasible_state(self, state: CropRotationState) -> bool:
        """Return whether a state satisfies the legacy potato-equivalent limit."""
        return self.is_nitrogen_feasible_z(tuple(field.z for field in state.fields))

    def is_nitrogen_feasible_z(self, z_values: tuple[int, ...]) -> bool:
        """Return whether an intensity vector satisfies the nitrogen limit."""
        if z_values not in self._z_feasibility_cache:
            self._z_feasibility_cache[z_values] = is_nitrogen_feasible_z(
                z_values,
                self.parameters,
                self.nitrogen_limit,
            )
        return self._z_feasibility_cache[z_values]

    def total_nitrogen_from_z(self, z_values: tuple[int, ...]) -> float:
        """Return potato-equivalent nitrogen implied by ``z_values``."""
        return total_nitrogen_from_z(z_values, self.parameters)

    def total_nitrogen_input(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> float:
        """Return action-specific nitrogen using current planting conditions."""
        key = (state, action)
        if key not in self._action_nitrogen_cache:
            self._action_nitrogen_cache[key] = total_nitrogen_from_action_current_z(
                action=action,
                z_values=tuple(field.z for field in state.fields),
                parameters=self.parameters,
            )
        return self._action_nitrogen_cache[key]

    def is_nitrogen_feasible_action(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> bool:
        """Return whether an action satisfies the annual nitrogen limit."""
        return self.total_nitrogen_input(state, action) <= self.nitrogen_limit + 1e-9

    def _next_z_values(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> tuple[int, ...]:
        key = (state, action)
        if key not in self._next_z_cache:
            self._next_z_cache[key] = tuple(
                self.transition_builder.soil_dynamics.next_intensity(field.z, crop)
                for field, crop in zip(state.fields, action.crops, strict=True)
            )
        return self._next_z_cache[key]

    def _validate_nitrogen_feasible_action(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> None:
        if not self.is_nitrogen_feasible_action(state, action):
            raise ValueError(
                "Action violates nitrogen limit through its crop-specific "
                "planting-time nitrogen input."
            )
