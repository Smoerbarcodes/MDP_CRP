"""Multi-objective meta-solver built from scalar backward induction runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Generic

from mdp_project.core.types import ActionT, StateT, TimeIndex
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.base_solver import SolverResult
from mdp_project.utils.validation import validate_transition_probabilities


@dataclass(frozen=True, slots=True)
class WeightedSumScalarization:
    """Weighted-sum scalarization of named stage objective components."""

    name: str
    weights: Mapping[str, float]
    component_discounts: Mapping[str, float] = field(default_factory=dict)

    def scalarize(self, objectives: Mapping[str, float], time: TimeIndex) -> float:
        """Return the scalar stage reward at ``time``."""
        scalar_reward = 0.0
        for component_name, weight in self.weights.items():
            discount = self.component_discounts.get(component_name, 1.0)
            scalar_reward += (
                weight
                * (discount**time)
                * objectives.get(component_name, 0.0)
            )
        return scalar_reward

    def scalarize_object(self, objectives: object, time: TimeIndex) -> float:
        """Return the scalar reward from an object with objective attributes."""
        scalar_reward = 0.0
        for component_name, weight in self.weights.items():
            discount = self.component_discounts.get(component_name, 1.0)
            scalar_reward += (
                weight
                * (discount**time)
                * float(getattr(objectives, component_name, 0.0))
            )
        return scalar_reward


@dataclass(frozen=True, slots=True)
class MultiObjectiveSolverResult(Generic[StateT, ActionT]):
    """Collection of scalar solver outputs keyed by scalarization name."""

    results: Mapping[str, SolverResult[StateT, ActionT]]
    scalarizations: Mapping[str, WeightedSumScalarization]
    metadata: Mapping[str, object] = field(default_factory=dict)


class ScalarizedMDPView(FiniteHorizonMDP[StateT, ActionT], Generic[StateT, ActionT]):
    """Scalar-reward view of an MDP exposing ``objective_vector``."""

    def __init__(
        self,
        mdp: FiniteHorizonMDP[StateT, ActionT],
        scalarization: WeightedSumScalarization,
    ) -> None:
        super().__init__(horizon=mdp.horizon, discount_factor=1.0)
        self.mdp = mdp
        self.scalarization = scalarization
        self.transitions_are_validated = getattr(
            mdp,
            "transitions_are_validated",
            False,
        )

    def initial_state(self) -> StateT:
        return self.mdp.initial_state()

    def actions(self, state: StateT, time: TimeIndex) -> Sequence[ActionT]:
        return self.mdp.actions(state, time)

    def transition_probabilities(
        self,
        state: StateT,
        action: ActionT,
        time: TimeIndex,
    ):
        return self.mdp.transition_probabilities(state, action, time)

    def transition_indices_probabilities(
        self,
        state: StateT,
        action: ActionT,
        time: TimeIndex,
    ):
        transition_indices = getattr(self.mdp, "transition_indices_probabilities", None)
        if not callable(transition_indices):
            raise AttributeError("Underlying MDP does not expose indexed transitions.")
        return transition_indices(state, action, time)

    def reward(
        self,
        state: StateT,
        action: ActionT,
        next_state: StateT,
        time: TimeIndex,
    ) -> float:
        objectives = self.mdp.objective_vector(
            state,
            action,
            next_state,
            time,
        )
        return self.scalarization.scalarize_object(objectives, time)

    def expected_reward(
        self,
        state: StateT,
        action: ActionT,
        time: TimeIndex,
    ) -> float:
        expected_objective_vector = getattr(self.mdp, "expected_objective_vector", None)
        if callable(expected_objective_vector):
            objectives = expected_objective_vector(state, action, time)
            return self.scalarization.scalarize_object(objectives, time)

        expected_value = 0.0
        for next_state, probability in self.transition_probabilities(
            state, action, time
        ):
            expected_value += probability * self.reward(state, action, next_state, time)
        return expected_value

    def is_terminal(self, state: StateT, time: TimeIndex) -> bool:
        return self.mdp.is_terminal(state, time)

    def states(self) -> tuple[StateT, ...]:
        state_method = getattr(self.mdp, "states", None)
        if callable(state_method):
            return tuple(state_method())
        return self._collect_reachable_states()

    def states_by_time(self) -> dict[TimeIndex, tuple[StateT, ...]]:
        states_by_time_method = getattr(self.mdp, "states_by_time", None)
        if callable(states_by_time_method):
            return states_by_time_method()
        states = self.states()
        return {time: states for time in range(self.horizon + 1)}

    def state_indices_by_time(self) -> dict[TimeIndex, tuple[int, ...]]:
        state_indices_by_time_method = getattr(self.mdp, "state_indices_by_time", None)
        if not callable(state_indices_by_time_method):
            raise AttributeError("Underlying MDP does not expose indexed states.")
        return state_indices_by_time_method()

    def state_from_index(self, state_index: int) -> StateT:
        state_from_index_method = getattr(self.mdp, "state_from_index", None)
        if not callable(state_from_index_method):
            raise AttributeError("Underlying MDP does not expose indexed states.")
        return state_from_index_method(state_index)

    def state_index(self, state: StateT) -> int:
        state_index_method = getattr(self.mdp, "state_index", None)
        if not callable(state_index_method):
            raise AttributeError("Underlying MDP does not expose indexed states.")
        return state_index_method(state)

    @property
    def num_indexed_states(self) -> int:
        return int(self.mdp.num_indexed_states)

    def _collect_reachable_states(self) -> tuple[StateT, ...]:
        seen: set[StateT] = {self.initial_state()}
        frontier: set[StateT] = {self.initial_state()}
        for time in self.stages():
            next_frontier: set[StateT] = set()
            for state in frontier:
                for action in self.actions(state, time):
                    transitions = self.transition_probabilities(state, action, time)
                    validate_transition_probabilities(transitions)
                    for next_state, _probability in transitions:
                        if next_state not in seen:
                            seen.add(next_state)
                            next_frontier.add(next_state)
            frontier = next_frontier
        return tuple(seen)


class MultiObjectiveBackwardInductionSolver(Generic[StateT, ActionT]):
    """Run backward induction once for each scalarization specification."""

    def __init__(
        self,
        scalarizations: Iterable[WeightedSumScalarization],
        states: Iterable[StateT] | None = None,
    ) -> None:
        self.scalarizations = tuple(scalarizations)
        if not self.scalarizations:
            raise ValueError("At least one scalarization is required.")
        self.states = tuple(states) if states is not None else None

    def solve(
        self,
        mdp: FiniteHorizonMDP[StateT, ActionT],
    ) -> MultiObjectiveSolverResult[StateT, ActionT]:
        """Solve the same underlying MDP under each scalarization."""
        results: dict[str, SolverResult[StateT, ActionT]] = {}
        scalarization_by_name: dict[str, WeightedSumScalarization] = {}

        states = self.states
        if states is None:
            state_method = getattr(mdp, "states", None)
            states = tuple(state_method()) if callable(state_method) else None

        for scalarization in self.scalarizations:
            scalarized_mdp = ScalarizedMDPView(mdp=mdp, scalarization=scalarization)
            result = BackwardInductionSolver(states=states).solve(scalarized_mdp)
            result.metadata["scalarization"] = scalarization.name
            result.metadata["weights"] = dict(scalarization.weights)
            results[scalarization.name] = result
            scalarization_by_name[scalarization.name] = scalarization

        return MultiObjectiveSolverResult(
            results=results,
            scalarizations=scalarization_by_name,
            metadata={
                "solver": "multiobjective_backward_induction",
                "num_scalarizations": len(self.scalarizations),
            },
        )
