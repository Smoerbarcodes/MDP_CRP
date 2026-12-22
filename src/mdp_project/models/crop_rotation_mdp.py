"""Finite-horizon baseline crop-rotation MDP."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState, FieldState
from mdp_project.core.types import Reward, TimeIndex, TransitionList
from mdp_project.models.crop_rotation_params import CropRotationParameters
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.rewards.reward_builder import RewardBuilder, StageObjectives
from mdp_project.transitions.transition_builder import TransitionBuilder
from mdp_project.utils.validation import validate_transition_probabilities


class CropRotationMDP(FiniteHorizonMDP[CropRotationState, CropRotationAction]):
    """Exact finite-horizon MDP for the baseline potato rotation problem."""

    def __init__(
        self,
        parameters: CropRotationParameters,
        horizon: int = 5,
        discount_factor: float = 1.0,
        transition_builder: TransitionBuilder | None = None,
        reward_builder: RewardBuilder | None = None,
    ) -> None:
        super().__init__(horizon=horizon, discount_factor=discount_factor)
        self.parameters = parameters
        self.transition_builder = transition_builder or TransitionBuilder(
            self.parameters
        )
        self.reward_builder = reward_builder or RewardBuilder(self.parameters)
        self._transition_cache: dict[
            tuple[CropRotationState, CropRotationAction],
            TransitionList[CropRotationState],
        ] = {}
        self._expected_objective_cache: dict[
            tuple[CropRotationState, CropRotationAction],
            StageObjectives,
        ] = {}
        self._action_cache: dict[CropRotationState, tuple[CropRotationAction, ...]] = {}
        self._reachable_states_cache: tuple[CropRotationState, ...] | None = None
        self._states_by_time_cache: (
            dict[TimeIndex, tuple[CropRotationState, ...]] | None
        ) = None
        self._state_indices_by_time_cache: (
            dict[TimeIndex, tuple[int, ...]] | None
        ) = None
        self._state_by_index_cache: tuple[CropRotationState, ...] | None = None
        self._transition_index_cache: dict[
            tuple[CropRotationState, CropRotationAction],
            tuple[np.ndarray, np.ndarray],
        ] = {}
        structural = self.parameters.structural
        self._local_state_count = len(structural.z_levels) * len(structural.q_levels)
        self._z_position = {z: index for index, z in enumerate(structural.z_levels)}
        self._q_position = {q: index for index, q in enumerate(structural.q_levels)}
        self.num_indexed_states = self._local_state_count ** structural.num_fields
        self.transitions_are_validated = True

    def initial_state(self) -> CropRotationState:
        """Return the configured baseline initial state."""
        return self.parameters.structural.initial_state

    def actions(
        self,
        state: CropRotationState,
        time: TimeIndex,
    ) -> Sequence[CropRotationAction]:
        """Return state-dependent admissible crop allocations."""
        self.validate_time_index(time)
        if self.is_terminal(state, time):
            return ()

        if state in self._action_cache:
            return self._action_cache[state]

        crop_options_by_field: list[tuple[CropRegime, ...]] = []
        for field in state.fields:
            if field.z <= self.parameters.structural.z_bar:
                crop_options_by_field.append((CropRegime.POTATO, CropRegime.WHEAT))
            else:
                crop_options_by_field.append((CropRegime.WHEAT,))
        actions = tuple(
            CropRotationAction(tuple(crops))
            for crops in product(*crop_options_by_field)
        )
        self._action_cache[state] = actions
        return actions

    def transition_probabilities(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
    ) -> TransitionList[CropRotationState]:
        """Return transition probabilities for the crop-rotation model."""
        self.validate_time_index(time)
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
        """Return indexed transition probabilities for dynamic programming."""
        self.validate_time_index(time)
        key = (state, action)
        if key not in self._transition_index_cache:
            next_indices, probabilities, next_q_marginals = (
                self.transition_builder.build_indexed_with_marginals(
                    state=state,
                    action=action,
                    time=time,
                    state_index=self._state_index_from_components,
                )
            )
            probability_sum = float(probabilities.sum())
            if not np.isclose(probability_sum, 1.0, atol=1e-8):
                raise ValueError(
                    "Transition probabilities must sum to 1.0, "
                    f"got {probability_sum}."
                )
            if bool(np.any(probabilities < -1e-12)):
                raise ValueError("Transition probabilities must be non-negative.")
            self._transition_index_cache[key] = (next_indices, probabilities)
            if key not in self._expected_objective_cache:
                self._expected_objective_cache[key] = (
                    self.reward_builder.expected_objective_vector(
                        state=state,
                        action=action,
                        next_q_marginals=next_q_marginals,
                        time=time,
                    )
                )
        return self._transition_index_cache[key]

    def reward(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Return the default scalar reward, expected gross margin."""
        self.validate_time_index(time)
        return self.reward_builder.total_reward(
            state=state,
            action=action,
            next_state=next_state,
            time=time,
        )

    def objective_vector(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> StageObjectives:
        """Return the explicit vector-valued stage objective."""
        self.validate_time_index(time)
        return self.reward_builder.objective_vector(
            state=state,
            action=action,
            next_state=next_state,
            time=time,
        )

    def expected_objective_vector(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        time: TimeIndex,
    ) -> StageObjectives:
        """Return expected stage objectives for one state-action pair."""
        self.validate_time_index(time)
        key = (state, action)
        if key not in self._expected_objective_cache:
            self._expected_objective_cache[key] = (
                self.reward_builder.expected_objective_vector(
                    state=state,
                    action=action,
                    next_q_marginals=self._next_q_marginals(state, action),
                    time=time,
                )
            )
        return self._expected_objective_cache[key]

    def state_index(self, state: CropRotationState) -> int:
        """Return the compact integer index for a crop-rotation state."""
        index = 0
        for field in state.fields:
            local_index = (
                self._z_position[field.z] * len(self.parameters.structural.q_levels)
                + self._q_position[field.q]
            )
            index = index * self._local_state_count + local_index
        return index

    def state_from_index(self, state_index: int) -> CropRotationState:
        """Return the state represented by ``state_index``."""
        if self._state_by_index_cache is None:
            structural = self.parameters.structural
            local_states = tuple(
                FieldState(z=z, q=q)
                for z in structural.z_levels
                for q in structural.q_levels
            )
            self._state_by_index_cache = tuple(
                CropRotationState(tuple(fields))
                for fields in product(local_states, repeat=structural.num_fields)
            )
        return self._state_by_index_cache[state_index]

    def states(self) -> tuple[CropRotationState, ...]:
        """Enumerate states reachable from the configured initial condition."""
        if self._reachable_states_cache is None:
            structural = self.parameters.structural
            if structural.z_bar >= max(structural.z_levels):
                local_states = tuple(
                    FieldState(z=z, q=q)
                    for z in structural.z_levels
                    for q in structural.q_levels
                )
                self._reachable_states_cache = tuple(
                    CropRotationState(tuple(fields))
                    for fields in product(local_states, repeat=structural.num_fields)
                )
                return self._reachable_states_cache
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

    def states_by_time(self) -> dict[TimeIndex, tuple[CropRotationState, ...]]:
        if self._states_by_time_cache is None:
            indices_by_time = self.state_indices_by_time()
            self._states_by_time_cache = {
                time: tuple(self.state_from_index(index) for index in indices)
                for time, indices in indices_by_time.items()
            }
        return self._states_by_time_cache

    def state_indices_by_time(self) -> dict[TimeIndex, tuple[int, ...]]:
        """Return compact state indices reachable at each time."""
        if self._state_indices_by_time_cache is not None:
            return self._state_indices_by_time_cache

        full_state_indices = tuple(range(self.num_indexed_states))
        distributions: dict[TimeIndex, tuple[int, ...]] = {
            0: (self.state_index(self.initial_state()),)
        }

        for time in self.stages():
            next_indices: set[int] = set()
            for state in distributions[time]:
                state_object = self.state_from_index(state)
                for action in self.actions(state_object, time):
                    indices, _probabilities = self.transition_indices_probabilities(
                        state_object, action, time
                    )
                    next_indices.update(int(index) for index in indices)
            distributions[time + 1] = tuple(next_indices)
            if len(next_indices) == self.num_indexed_states:
                for future_time in range(time + 2, self.horizon + 1):
                    distributions[future_time] = full_state_indices
                break

        self._state_indices_by_time_cache = distributions
        return self._state_indices_by_time_cache

    def _state_index_from_components(
        self,
        z_values: tuple[int, ...],
        q_values: tuple[int, ...],
    ) -> int:
        index = 0
        q_level_count = len(self.parameters.structural.q_levels)
        for z, q in zip(z_values, q_values, strict=True):
            local_index = self._z_position[z] * q_level_count + self._q_position[q]
            index = index * self._local_state_count + local_index
        return index

    def _next_q_marginals(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> tuple[tuple[float, ...], ...]:
        structural = self.parameters.structural
        marginals = [
            [0.0 for _q in structural.q_levels]
            for _field in range(structural.num_fields)
        ]
        for intermediate_q in self.transition_builder._q_vectors:
            local_probability = (
                self.transition_builder.disease_dynamics.intermediate_probability(
                    state=state,
                    action=action,
                    intermediate_q=intermediate_q,
                )
            )
            if local_probability <= 0.0:
                continue
            realised_distributions = self.transition_builder._realised_distributions(
                intermediate_q=intermediate_q,
                action=action,
                num_fields=structural.num_fields,
            )
            for field_index, distribution in enumerate(realised_distributions):
                for q in structural.q_levels:
                    marginals[field_index][q] += local_probability * distribution[q]
        return tuple(tuple(field_marginal) for field_marginal in marginals)
