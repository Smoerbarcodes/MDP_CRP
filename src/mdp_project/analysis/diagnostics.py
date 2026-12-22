"""Mechanism diagnostics for solved scalarized policies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from mdp_project.analysis.plot_style import state_variable_display_name
from mdp_project.core.actions import CropRotationAction
from mdp_project.core.states import CropRotationState
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def action_gap_frame(
    mdp: FiniteHorizonMDP,
    value_function: Mapping[tuple[int, object], float],
    scalarization: WeightedSumScalarization,
    states: list[object],
    times: list[int],
) -> pd.DataFrame:
    """Report chosen-vs-second-best action gaps for selected states and times."""
    rows: list[dict[str, Any]] = []
    for time in times:
        for state in states:
            available_actions = mdp.actions(state, time)
            if len(available_actions) < 2:
                continue
            action_values = [
                (
                    action,
                    _q_value(mdp, state, action, time, value_function, scalarization),
                )
                for action in available_actions
            ]
            action_values.sort(key=lambda item: item[1], reverse=True)
            chosen_action, chosen_value = action_values[0]
            second_action, second_value = action_values[1]
            rows.append(
                {
                    "scalarization": scalarization.name,
                    "time": time,
                    "state": _state_label(state),
                    "chosen_action": _action_label(chosen_action),
                    "second_best_action": _action_label(second_action),
                    "chosen_action_value": chosen_value,
                    "second_best_action_value": second_value,
                    "action_gap": chosen_value - second_value,
                    **{
                        f"weight_{name}": value
                        for name, value in scalarization.weights.items()
                    },
                }
            )
    return pd.DataFrame(rows)


def marginal_value_frame(
    mdp: FiniteHorizonMDP,
    value_function: Mapping[tuple[int, object], float],
    scalarization_name: str,
    selected_field: int,
    component: str,
    times: list[int],
    fixed_values: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compare value-function entries across states differing in one component."""
    initial_state = mdp.initial_state()
    if not isinstance(initial_state, CropRotationState):
        return pd.DataFrame()

    levels = _component_levels(mdp, component)
    rows: list[dict[str, Any]] = []
    for time in times:
        previous_state = None
        previous_value = None
        previous_level = None
        for level in levels:
            state = _state_with_component(
                initial_state,
                selected_field,
                component,
                int(level),
                fixed_values or {},
            )
            value = value_function.get((time, state))
            rows.append(
                {
                    "scalarization": scalarization_name,
                    "time": time,
                    "selected_field": selected_field,
                    "component": state_variable_display_name(component),
                    "level": level,
                    "state": _state_label(state),
                    "value": value,
                    "previous_level": previous_level,
                    "previous_state": _state_label(previous_state)
                    if previous_state is not None
                    else None,
                    "marginal_value": (
                        value - previous_value
                        if value is not None and previous_value is not None
                        else None
                    ),
                }
            )
            previous_state = state
            previous_value = value
            previous_level = level
    return pd.DataFrame(rows)


def _q_value(
    mdp: FiniteHorizonMDP,
    state: object,
    action: object,
    time: int,
    value_function: Mapping[tuple[int, object], float],
    scalarization: WeightedSumScalarization,
) -> float:
    objective_vector = getattr(mdp, "objective_vector", None)
    value = 0.0
    for next_state, probability in mdp.transition_probabilities(state, action, time):
        if callable(objective_vector):
            objectives = objective_vector(state, action, next_state, time).as_dict()
            reward = scalarization.scalarize(objectives, time)
        else:
            reward = mdp.reward(state, action, next_state, time)
        continuation = value_function.get((time + 1, next_state), 0.0)
        value += probability * (reward + continuation)
    return value


def _component_levels(mdp: FiniteHorizonMDP, component: str) -> tuple[int, ...]:
    parameters = getattr(mdp, "parameters", None)
    structural = getattr(parameters, "structural", None)
    if structural is not None and component == "z":
        return tuple(structural.z_levels)
    if structural is not None and component == "q":
        return tuple(structural.q_levels)
    return ()


def _state_with_component(
    initial_state: CropRotationState,
    selected_field: int,
    component: str,
    level: int,
    fixed_values: dict[str, Any],
) -> CropRotationState:
    fields = [[field.z, field.q] for field in initial_state.fields]
    for dimension, value in fixed_values.items():
        field_index, fixed_component = _parse_dimension(dimension, selected_field)
        fields[field_index][0 if fixed_component == "z" else 1] = int(value)
    fields[selected_field][0 if component == "z" else 1] = level
    return CropRotationState.from_tuples(tuple((z, q) for z, q in fields))


def _parse_dimension(dimension: str, selected_field: int) -> tuple[int, str]:
    if dimension in {"z", "q"}:
        return selected_field, dimension
    parts = dimension.split("_")
    if len(parts) == 3 and parts[0] == "field" and parts[2] in {"z", "q"}:
        return int(parts[1]), parts[2]
    raise ValueError(f"Unsupported state dimension: {dimension!r}")


def _state_label(state: object) -> str:
    if isinstance(state, CropRotationState):
        return str(state.as_tuples())
    return repr(state)


def _action_label(action: object) -> str:
    if isinstance(action, CropRotationAction):
        return "".join(action.as_strings())
    return repr(action)
