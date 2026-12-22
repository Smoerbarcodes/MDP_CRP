"""Policy heatmap data adapters for crop-rotation states and actions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from mdp_project.analysis.plot_style import state_variable_output_name
from mdp_project.core.actions import CropRotationAction
from mdp_project.core.policies import BasePolicy
from mdp_project.core.states import CropRotationState
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP


def policy_heatmap_frame(
    mdp: FiniteHorizonMDP,
    policy: BasePolicy,
    policy_name: str,
    time: int,
    selected_field: int,
    x_dimension: str,
    y_dimension: str,
    fixed_values: dict[str, Any] | None = None,
    check_reachability: bool = True,
) -> pd.DataFrame:
    """Build policy heatmap data by varying two crop-state dimensions."""
    initial_state = mdp.initial_state()
    if not isinstance(initial_state, CropRotationState):
        return pd.DataFrame()

    if check_reachability:
        reachable_states = (
            set(mdp.states()) if callable(getattr(mdp, "states", None)) else None
        )
    else:
        reachable_states = None
    x_values = _dimension_values(mdp, x_dimension, selected_field)
    y_values = _dimension_values(mdp, y_dimension, selected_field)
    rows: list[dict[str, Any]] = []

    for y_value in y_values:
        for x_value in x_values:
            state = _state_from_dimensions(
                initial_state=initial_state,
                selected_field=selected_field,
                fixed_values=fixed_values or {},
                overrides={x_dimension: x_value, y_dimension: y_value},
            )
            row: dict[str, Any] = {
                "policy_name": policy_name,
                "time": time,
                "selected_field": selected_field,
                x_dimension: x_value,
                y_dimension: y_value,
                "state": str(state.as_tuples()),
                "valid": True,
                "skip_reason": "",
            }
            if reachable_states is not None and state not in reachable_states:
                row["valid"] = False
                row["skip_reason"] = "state_not_reachable_from_configured_initial_state"
                rows.append(row)
                continue
            action_table = getattr(policy, "action_table", None)
            if action_table is not None and (time, state) not in action_table:
                row["valid"] = False
                row["skip_reason"] = "state_not_in_policy_table"
                rows.append(row)
                continue
            available_actions = mdp.actions(state, time)
            if not available_actions:
                row["valid"] = False
                row["skip_reason"] = "no_available_actions"
                rows.append(row)
                continue
            action = policy.action(state, time, available_actions)
            if not isinstance(action, CropRotationAction):
                row["valid"] = False
                row["skip_reason"] = "non_crop_rotation_action"
                rows.append(row)
                continue
            row["action"] = "".join(action.as_strings())
            row["selected_crop"] = action.as_strings()[selected_field]
            rows.append(row)
    return pd.DataFrame(rows)


def heatmap_output_frame(
    frame: pd.DataFrame,
    x_dimension: str,
    y_dimension: str,
) -> pd.DataFrame:
    """Return heatmap data with user-facing state-variable column names."""
    rename_map = {
        dimension: state_variable_output_name(dimension)
        for dimension in (x_dimension, y_dimension)
    }
    return frame.rename(columns=rename_map)


def _state_from_dimensions(
    initial_state: CropRotationState,
    selected_field: int,
    fixed_values: dict[str, Any],
    overrides: dict[str, Any],
) -> CropRotationState:
    fields = [[field.z, field.q] for field in initial_state.fields]
    for dimension, value in {**fixed_values, **overrides}.items():
        field_index, component = _parse_dimension(dimension, selected_field)
        if component == "z":
            fields[field_index][0] = int(value)
        elif component == "q":
            fields[field_index][1] = int(value)
        else:
            raise ValueError(f"Unsupported state component in dimension {dimension!r}.")
    return CropRotationState.from_tuples(tuple((z, q) for z, q in fields))


def _dimension_values(
    mdp: FiniteHorizonMDP,
    dimension: str,
    selected_field: int,
) -> Sequence[int]:
    _field_index, component = _parse_dimension(dimension, selected_field)
    parameters = getattr(mdp, "parameters", None)
    structural = getattr(parameters, "structural", None)
    if component == "z" and structural is not None:
        return tuple(structural.z_levels)
    if component == "q" and structural is not None:
        return tuple(structural.q_levels)

    states = mdp.states() if callable(getattr(mdp, "states", None)) else ()
    values = sorted(
        {
            getattr(state.fields[_field_index], component)
            for state in states
            if isinstance(state, CropRotationState)
        }
    )
    return tuple(values)


def _parse_dimension(dimension: str, selected_field: int) -> tuple[int, str]:
    if dimension in {"z", "q"}:
        return selected_field, dimension
    parts = dimension.split("_")
    if len(parts) == 3 and parts[0] == "field" and parts[2] in {"z", "q"}:
        return int(parts[1]), parts[2]
    raise ValueError(
        "Heatmap dimensions must be 'z', 'q', or field-specific names such as "
        "'field_0_z' and 'field_0_q'."
    )
