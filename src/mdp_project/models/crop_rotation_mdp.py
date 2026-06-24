"""Finite-horizon baseline crop-rotation MDP."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState, FieldState
from mdp_project.core.types import Reward, TimeIndex, TransitionList
from mdp_project.models.crop_rotation_params import CropRotationParameters
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.rewards.reward_builder import RewardBuilder, StageObjectives
from mdp_project.transitions.transition_builder import TransitionBuilder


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
        self._reachable_states_cache: tuple[CropRotationState, ...] | None = None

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

        crop_options_by_field: list[tuple[CropRegime, ...]] = []
        for field in state.fields:
            if field.z <= self.parameters.structural.z_bar:
                crop_options_by_field.append((CropRegime.POTATO, CropRegime.WHEAT))
            else:
                crop_options_by_field.append((CropRegime.WHEAT,))
        return tuple(
            CropRotationAction(tuple(crops))
            for crops in product(*crop_options_by_field)
        )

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
            self._transition_cache[key] = self.transition_builder.build(
                state=state,
                action=action,
                time=time,
            )
        return self._transition_cache[key]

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
        distributions: dict[TimeIndex, set[CropRotationState]] = {
            0: {self.initial_state()}
        }

        for time in self.stages():
            next_states: set[CropRotationState] = set()
            for state in distributions[time]:
                for action in self.actions(state, time):
                    for next_state, _probability in self.transition_probabilities(
                        state, action, time
                    ):
                        next_states.add(next_state)
            distributions[time + 1] = next_states

        return {time: tuple(states) for time, states in distributions.items()}
