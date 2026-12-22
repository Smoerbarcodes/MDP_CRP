"""Approximate Pareto-frontier helpers from weighted-sum policy runs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from mdp_project.analysis.policy_evaluation import PolicyEvaluationResult
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def pareto_points_frame(
    optimized_results: list[PolicyEvaluationResult],
    scalarizations: dict[str, WeightedSumScalarization],
    objective_names: list[str],
    classification_config: object | None = None,
    objective_directions: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return one Pareto point per optimized scalarization run."""
    del classification_config, objective_directions
    rows: list[dict[str, Any]] = []
    for result in optimized_results:
        scalarization = scalarizations[result.policy_name]
        row: dict[str, Any] = {
            "policy_name": result.policy_name,
            "policy_type": result.policy_type,
        }
        for objective_name in objective_names:
            row[objective_name] = result.objective_totals.get(objective_name, 0.0)
            row[f"weight_{objective_name}"] = scalarization.weights.get(
                objective_name, 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)
