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
        ).as_dict()
        return self.scalarization.scalarize(objectives, time)

    def is_terminal(self, state: StateT, time: TimeIndex) -> bool:
        return self.mdp.is_terminal(state, time)

    def states(self) -> tuple[StateT, ...]:
        state_method = getattr(self.mdp, "states", None)
        if callable(state_method):
            return tuple(state_method())
        return self._collect_reachable_states()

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
