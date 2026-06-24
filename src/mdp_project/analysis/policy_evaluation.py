"""Policy evaluation utilities for finite-horizon MDPs.

The functions in this module are analysis-side consumers of the existing MDP
interface. They do not alter model rewards, transitions, admissible actions, or
solver behavior.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from mdp_project.core.actions import CropRotationAction
from mdp_project.core.policies import BasePolicy
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import ActionT, StateT, TimeIndex
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.utils.validation import validate_transition_probabilities

if TYPE_CHECKING:
    from mdp_project.policies.policy_factory import BuiltPolicy


@dataclass(frozen=True)
class PolicyEvaluationResult:
    """Machine-readable exact or simulated evaluation of a policy."""

    policy_name: str
    policy_type: str
    method: str
    objective_totals: dict[str, float]
    stage_objective_totals: dict[TimeIndex, dict[str, float]]
    state_distributions: dict[TimeIndex, dict[StateT, float]]
    action_distributions: dict[TimeIndex, dict[ActionT, float]]
    crop_counts: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    simulation_trajectories: list[dict[str, Any]] = field(default_factory=list)


def evaluate_all_policies(
    mdp: Any,
    policies: list[BuiltPolicy],
    compare_config: dict[str, Any],
    objective_names: list[str],
) -> dict[str, list[PolicyEvaluationResult]]:
    evaluation = dict(compare_config.get("evaluation", {}))
    mode = evaluation.get("method", "exact")
    run_exact = mode in {"exact", "both", "auto"} or bool(
        evaluation.get("exact", False)
    )
    run_simulation = mode in {"simulation", "both"} or bool(
        evaluation.get("simulation", False)
    )
    if not run_exact and not run_simulation:
        raise ValueError(
            "Comparison evaluation must request exact, simulation, or both."
        )

    exact_results: list[PolicyEvaluationResult] = []
    simulation_results: list[PolicyEvaluationResult] = []
    for index, built_policy in enumerate(policies):
        if run_exact:
            exact_results.append(
                evaluate_policy_exact(
                    mdp,
                    built_policy.policy,
                    policy_name=built_policy.name,
                    policy_type=built_policy.policy_type,
                    objective_names=objective_names,
                )
            )
        if run_simulation:
            simulation_results.append(
                evaluate_policy_simulation(
                    mdp,
                    built_policy.policy,
                    policy_name=built_policy.name,
                    policy_type=built_policy.policy_type,
                    num_replications=int(evaluation.get("num_replications", 100)),
                    seed=int(evaluation.get("random_seed", 123)) + index,
                    objective_names=objective_names,
                )
            )
    return {"exact": exact_results, "simulation": simulation_results}


def evaluate_policy_exact(
    mdp: FiniteHorizonMDP[StateT, ActionT],
    policy: BasePolicy,
    policy_name: str,
    policy_type: str,
    objective_names: list[str] | None = None,
) -> PolicyEvaluationResult:
    """Evaluate a policy by exact forward propagation of state distributions."""
    state_distributions: dict[TimeIndex, dict[StateT, float]] = {
        0: {mdp.initial_state(): 1.0}
    }
    action_distributions: dict[TimeIndex, dict[ActionT, float]] = {}
    objective_totals: defaultdict[str, float] = defaultdict(float)
    stage_objective_totals: dict[TimeIndex, defaultdict[str, float]] = {}
    crop_counts: defaultdict[str, float] = defaultdict(float)
    skipped_terminal_mass = 0.0

    for time in mdp.stages():
        current_distribution = state_distributions.get(time, {})
        next_distribution: defaultdict[StateT, float] = defaultdict(float)
        action_distribution: defaultdict[ActionT, float] = defaultdict(float)
        stage_totals: defaultdict[str, float] = defaultdict(float)

        for state, state_probability in current_distribution.items():
            if state_probability <= 0.0:
                continue
            if mdp.is_terminal(state, time):
                next_distribution[state] += state_probability
                skipped_terminal_mass += state_probability
                continue

            available_actions = mdp.actions(state, time)
            if not available_actions:
                next_distribution[state] += state_probability
                continue

            action = policy.action(state, time, available_actions)
            if action not in available_actions:
                raise ValueError(
                    f"Policy {policy_name!r} selected infeasible action "
                    f"{action!r} at time={time}, state={state!r}."
                )
            action_distribution[action] += state_probability
            _accumulate_crop_counts(crop_counts, action, state_probability)

            transitions = mdp.transition_probabilities(state, action, time)
            validate_transition_probabilities(transitions)
            for next_state, transition_probability in transitions:
                path_probability = state_probability * transition_probability
                next_distribution[next_state] += path_probability
                objectives = _objective_vector_as_dict(
                    mdp, state, action, next_state, time
                )
                for objective_name, value in objectives.items():
                    if objective_names is None or objective_name in objective_names:
                        expected_value = path_probability * value
                        objective_totals[objective_name] += expected_value
                        stage_totals[objective_name] += expected_value

        state_distributions[time + 1] = dict(next_distribution)
        action_distributions[time] = dict(action_distribution)
        stage_objective_totals[time] = stage_totals

    return PolicyEvaluationResult(
        policy_name=policy_name,
        policy_type=policy_type,
        method="exact_forward",
        objective_totals=dict(objective_totals),
        stage_objective_totals={
            time: dict(totals) for time, totals in stage_objective_totals.items()
        },
        state_distributions=state_distributions,
        action_distributions=action_distributions,
        crop_counts=dict(crop_counts),
        metadata={
            "horizon": mdp.horizon,
            "num_fields": _num_fields(mdp.initial_state()),
            "initial_state": repr(mdp.initial_state()),
            "skipped_terminal_mass": skipped_terminal_mass,
        },
    )


def evaluate_policy_simulation(
    mdp: FiniteHorizonMDP[StateT, ActionT],
    policy: BasePolicy,
    policy_name: str,
    policy_type: str,
    num_replications: int,
    seed: int,
    objective_names: list[str] | None = None,
) -> PolicyEvaluationResult:
    """Evaluate a policy by repeated trajectory simulation."""
    if num_replications < 1:
        raise ValueError("num_replications must be at least 1.")

    rng = random.Random(seed)
    trajectory_rows: list[dict[str, Any]] = []
    totals_by_replication: list[dict[str, float]] = []
    stage_totals_by_replication: dict[int, list[dict[str, float]]] = defaultdict(list)
    crop_counts: defaultdict[str, float] = defaultdict(float)

    for replication in range(num_replications):
        state = mdp.initial_state()
        objective_totals: defaultdict[str, float] = defaultdict(float)
        for time in mdp.stages():
            available_actions = mdp.actions(state, time)
            action = policy.action(state, time, available_actions)
            transitions = mdp.transition_probabilities(state, action, time)
            validate_transition_probabilities(transitions)
            next_state = _sample_next_state(transitions, rng)
            objectives = _objective_vector_as_dict(mdp, state, action, next_state, time)

            for objective_name, value in objectives.items():
                if objective_names is None or objective_name in objective_names:
                    objective_totals[objective_name] += value
            stage_totals_by_replication[time].append(
                {
                    objective_name: value
                    for objective_name, value in objectives.items()
                    if objective_names is None or objective_name in objective_names
                }
            )
            _accumulate_crop_counts(crop_counts, action, 1.0 / num_replications)
            trajectory_rows.append(
                {
                    "policy_name": policy_name,
                    "policy_type": policy_type,
                    "replication": replication,
                    "time": time,
                    "state": _state_label(state),
                    "action": _action_label(action),
                    "next_state": _state_label(next_state),
                    **objectives,
                }
            )
            state = next_state
        totals_by_replication.append(dict(objective_totals))

    objective_totals = {
        objective_name: sum(
            row.get(objective_name, 0.0) for row in totals_by_replication
        )
        / num_replications
        for objective_name in sorted(
            {key for row in totals_by_replication for key in row.keys()}
        )
    }
    stage_objective_totals = {
        time: {
            objective_name: sum(row.get(objective_name, 0.0) for row in rows)
            / num_replications
            for objective_name in sorted({key for row in rows for key in row.keys()})
        }
        for time, rows in stage_totals_by_replication.items()
    }

    return PolicyEvaluationResult(
        policy_name=policy_name,
        policy_type=policy_type,
        method="simulation",
        objective_totals=objective_totals,
        stage_objective_totals=stage_objective_totals,
        state_distributions={},
        action_distributions={},
        crop_counts=dict(crop_counts),
        metadata={
            "num_replications": num_replications,
            "seed": seed,
            "horizon": mdp.horizon,
            "num_fields": _num_fields(mdp.initial_state()),
        },
        simulation_trajectories=trajectory_rows,
    )


def objective_totals_frame(results: list[PolicyEvaluationResult]) -> pd.DataFrame:
    """Return one row per policy with full expected objective totals."""
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.append(
            {
                "policy_name": result.policy_name,
                "policy_type": result.policy_type,
                "evaluation_method": result.method,
                **result.objective_totals,
            }
        )
    return pd.DataFrame(rows)


def objective_by_time_frame(results: list[PolicyEvaluationResult]) -> pd.DataFrame:
    """Return expected objective totals by policy and time."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for time, objectives in result.stage_objective_totals.items():
            rows.append(
                {
                    "policy_name": result.policy_name,
                    "policy_type": result.policy_type,
                    "evaluation_method": result.method,
                    "time": time,
                    **objectives,
                }
            )
    return pd.DataFrame(rows)


def state_marginals_frame(result: PolicyEvaluationResult) -> pd.DataFrame:
    """Return marginal distributions over known crop-state components."""
    rows: list[dict[str, Any]] = []
    for time, distribution in result.state_distributions.items():
        component_marginals: defaultdict[tuple[str, int], float] = defaultdict(float)
        for state, probability in distribution.items():
            if not isinstance(state, CropRotationState):
                continue
            for field_index, local_field in enumerate(state.fields):
                component_marginals[(f"field_{field_index}_z", local_field.z)] += (
                    probability
                )
                component_marginals[(f"field_{field_index}_q", local_field.q)] += (
                    probability
                )
        for (component, value), probability in component_marginals.items():
            rows.append(
                {
                    "policy_name": result.policy_name,
                    "time": time,
                    "component": component,
                    "value": value,
                    "probability": probability,
                }
            )
    return pd.DataFrame(rows)


def trajectory_summary_frame(result: PolicyEvaluationResult) -> pd.DataFrame:
    """Return expected crop and crop-state summaries by time."""
    rows: list[dict[str, Any]] = []
    for time, distribution in result.state_distributions.items():
        row: dict[str, Any] = {
            "policy_name": result.policy_name,
            "time": time,
            "state_probability_mass": sum(distribution.values()),
        }
        expected_z = 0.0
        expected_q = 0.0
        severe_q_probability = 0.0
        field_count = 0
        max_q = _max_q_level(distribution)
        for state, probability in distribution.items():
            if not isinstance(state, CropRotationState):
                continue
            field_count = max(field_count, state.num_fields)
            for local_field in state.fields:
                expected_z += probability * local_field.z
                expected_q += probability * local_field.q
                if max_q is not None and local_field.q == max_q:
                    severe_q_probability += probability
        if field_count:
            row["expected_z_per_field"] = expected_z / field_count
            row["expected_q_per_field"] = expected_q / field_count
            row["probability_severe_q_per_field"] = severe_q_probability / field_count

        action_distribution = result.action_distributions.get(time)
        if action_distribution:
            crop_mass: defaultdict[str, float] = defaultdict(float)
            for action, probability in action_distribution.items():
                if isinstance(action, CropRotationAction):
                    for crop in action.crops:
                        crop_mass[str(crop.value)] += probability
            for crop, mass in crop_mass.items():
                row[f"expected_{crop}_fields"] = mass
        rows.append(row)
    return pd.DataFrame(rows)


def terminal_distribution_frame(result: PolicyEvaluationResult) -> pd.DataFrame:
    """Return terminal state probabilities."""
    if not result.state_distributions:
        return pd.DataFrame()
    terminal_time = max(result.state_distributions)
    rows = [
        {
            "policy_name": result.policy_name,
            "time": terminal_time,
            "state": _state_label(state),
            "probability": probability,
        }
        for state, probability in result.state_distributions[terminal_time].items()
    ]
    return pd.DataFrame(rows)


def _objective_vector_as_dict(
    mdp: FiniteHorizonMDP[StateT, ActionT],
    state: StateT,
    action: ActionT,
    next_state: StateT,
    time: TimeIndex,
) -> dict[str, float]:
    objective_vector = getattr(mdp, "objective_vector", None)
    if callable(objective_vector):
        return dict(objective_vector(state, action, next_state, time).as_dict())
    return {"reward": mdp.reward(state, action, next_state, time)}


def _accumulate_crop_counts(
    crop_counts: defaultdict[str, float],
    action: ActionT,
    probability: float,
) -> None:
    if not isinstance(action, CropRotationAction):
        return
    for crop in action.crops:
        crop_counts[str(crop.value)] += probability


def _sample_next_state(
    transitions: list[tuple[StateT, float]] | tuple[tuple[StateT, float], ...],
    rng: random.Random,
) -> StateT:
    """Sample a next state from normalized transition probabilities."""
    draw = rng.random()
    cumulative_probability = 0.0
    for next_state, probability in transitions:
        cumulative_probability += probability
        if draw <= cumulative_probability:
            return next_state
    return transitions[-1][0]


def _state_label(state: object) -> str:
    if isinstance(state, CropRotationState):
        return str(state.as_tuples())
    return repr(state)


def _action_label(action: object) -> str:
    if isinstance(action, CropRotationAction):
        return "".join(action.as_strings())
    return repr(action)


def _max_q_level(distribution: dict[StateT, float]) -> int | None:
    q_values = [
        field.q
        for state in distribution
        if isinstance(state, CropRotationState)
        for field in state.fields
    ]
    return max(q_values) if q_values else None


def _num_fields(state: object) -> int | None:
    if isinstance(state, CropRotationState):
        return state.num_fields
    return None
