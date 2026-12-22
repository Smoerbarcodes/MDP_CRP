"""Interpretable policy summaries for crop-rotation analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

from mdp_project.analysis.plot_style import state_variable_output_name
from mdp_project.analysis.policy_evaluation import PolicyEvaluationResult
from mdp_project.core.states import CropRotationState
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def policy_summary_frame(
    results: list[PolicyEvaluationResult],
    scalarizations: list[WeightedSumScalarization],
    potato_crop: str = "P",
    wheat_crop: str = "W",
) -> pd.DataFrame:
    """Return one comparison row per policy."""
    rows: list[dict[str, Any]] = []
    for result in results:
        horizon = int(result.metadata.get("horizon", 0) or 0)
        num_fields = int(result.metadata.get("num_fields", 0) or 0)
        field_years = horizon * num_fields if horizon and num_fields else None
        row: dict[str, Any] = {
            "policy_name": result.policy_name,
            "policy_type": result.policy_type,
            "evaluation_method": result.method,
        }
        row.update(result.objective_totals)

        for scalarization in scalarizations:
            row[f"scalarized_value_{scalarization.name}"] = scalarized_policy_value(
                result,
                scalarization,
            )

        for crop, count in result.crop_counts.items():
            row[f"expected_{crop}_field_years"] = count
            if field_years:
                row[f"{crop}_frequency"] = count / field_years

        potato_count = result.crop_counts.get(potato_crop, 0.0)
        wheat_count = result.crop_counts.get(wheat_crop, 0.0)
        row["expected_potato_field_years"] = potato_count
        row["expected_wheat_field_years"] = wheat_count
        if field_years:
            potato_frequency = potato_count / field_years
            wheat_frequency = wheat_count / field_years
            row["expected_potato_frequency"] = potato_frequency
            row["expected_wheat_frequency"] = wheat_frequency
            row["expected_return_time_to_potato"] = (
                1.0 / potato_frequency if potato_frequency > 0.0 else None
            )

        disease_metrics = disease_summary_metrics(result)
        row.update(disease_metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def scalarized_policy_value(
    result: PolicyEvaluationResult,
    scalarization: WeightedSumScalarization,
) -> float:
    """Apply a scalarization to expected stage objective totals."""
    value = 0.0
    for time, objectives in result.stage_objective_totals.items():
        value += scalarization.scalarize(objectives, time)
    return value


def disease_summary_metrics(result: PolicyEvaluationResult) -> dict[str, float | None]:
    """Compute disease-pressure metrics when crop states expose disease levels."""
    if not result.state_distributions:
        return {}

    terminal_time = max(result.state_distributions)
    terminal_distribution = result.state_distributions[terminal_time]
    max_q = _max_q_level(result)
    if max_q is None:
        return {}

    terminal_expected_q = _expected_component(terminal_distribution, "q")
    terminal_severe_probability = _probability_component_equals(
        terminal_distribution, "q", max_q
    )
    high_risk_field_years = 0.0
    for time, distribution in result.state_distributions.items():
        if time == terminal_time:
            continue
        high_risk_field_years += _expected_count_component_equals(
            distribution, "q", max_q
        )
    return {
        "expected_terminal_potato_disease_level": terminal_expected_q,
        "terminal_severe_disease_probability_per_field": terminal_severe_probability,
        "expected_high_risk_disease_field_years": high_risk_field_years,
    }


def expected_component_by_time_frame(
    results: list[PolicyEvaluationResult],
) -> pd.DataFrame:
    """Return expected crop-state components over time for policies with crop states."""
    rows: list[dict[str, Any]] = []
    for result in results:
        for time, distribution in result.state_distributions.items():
            expected = _expected_components(distribution)
            if not expected:
                continue
            rows.append(
                {
                    "policy_name": result.policy_name,
                    "policy_type": result.policy_type,
                    "time": time,
                    **expected,
                }
            )
    return pd.DataFrame(rows)


def _expected_components(
    distribution: dict[object, float],
) -> dict[str, float]:
    totals: defaultdict[str, float] = defaultdict(float)
    fields_seen = 0
    for state, probability in distribution.items():
        if not isinstance(state, CropRotationState):
            continue
        fields_seen = max(fields_seen, state.num_fields)
        for field in state.fields:
            totals[f"expected_{state_variable_output_name('z')}_per_field"] += (
                probability * field.z
            )
            totals[f"expected_{state_variable_output_name('q')}_per_field"] += (
                probability * field.q
            )
    if not fields_seen:
        return {}
    return {key: value / fields_seen for key, value in totals.items()}


def _expected_component(distribution: dict[object, float], component: str) -> float:
    total = 0.0
    fields_seen = 0
    for state, probability in distribution.items():
        if not isinstance(state, CropRotationState):
            continue
        fields_seen = max(fields_seen, state.num_fields)
        for field in state.fields:
            total += probability * float(getattr(field, component))
    return total / fields_seen if fields_seen else 0.0


def _probability_component_equals(
    distribution: dict[object, float],
    component: str,
    value: int,
) -> float:
    total = _expected_count_component_equals(distribution, component, value)
    fields_seen = _field_count(distribution)
    return total / fields_seen if fields_seen else 0.0


def _expected_count_component_equals(
    distribution: dict[object, float],
    component: str,
    value: int,
) -> float:
    total = 0.0
    for state, probability in distribution.items():
        if not isinstance(state, CropRotationState):
            continue
        for field in state.fields:
            if getattr(field, component) == value:
                total += probability
    return total


def _field_count(distribution: dict[object, float]) -> int:
    for state in distribution:
        if isinstance(state, CropRotationState):
            return state.num_fields
    return 0


def _max_q_level(result: PolicyEvaluationResult) -> int | None:
    values = [
        field.q
        for distribution in result.state_distributions.values()
        for state in distribution
        if isinstance(state, CropRotationState)
        for field in state.fields
    ]
    return max(values) if values else None
