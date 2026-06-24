"""Approximate Pareto-frontier helpers from weighted-sum policy runs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from mdp_project.analysis.policy_evaluation import PolicyEvaluationResult
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def classify_regime(
    scalarization: WeightedSumScalarization,
    balanced_tolerance: float = 0.15,
    dominance_ratio: float = 1.5,
) -> str:
    """Classify a policy regime from transparent scalarization-weight rules."""
    weights = {name: abs(float(value)) for name, value in scalarization.weights.items()}
    if not weights:
        return "unweighted"
    max_weight = max(weights.values())
    if max_weight == 0.0:
        return "balanced"

    normalized = {name: value / max_weight for name, value in weights.items()}
    if max(normalized.values()) - min(normalized.values()) <= balanced_tolerance:
        return "balanced"

    ranked = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
    # Use a small floor so an otherwise-zero second weight remains comparable.
    if len(ranked) == 1 or ranked[0][1] >= dominance_ratio * max(
        ranked[1][1],
        1e-12,
    ):
        return f"dominant_{ranked[0][0]}"
    return "mixed"


def pareto_points_frame(
    optimized_results: list[PolicyEvaluationResult],
    scalarizations: dict[str, WeightedSumScalarization],
    objective_names: list[str],
    classification_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Return one approximate Pareto point per optimized scalarization run."""
    classification_config = classification_config or {}
    rows: list[dict[str, Any]] = []
    for result in optimized_results:
        scalarization = scalarizations[result.policy_name]
        row: dict[str, Any] = {
            "policy_name": result.policy_name,
            "regime": classify_regime(
                scalarization,
                balanced_tolerance=float(
                    classification_config.get("balanced_tolerance", 0.15)
                ),
                dominance_ratio=float(
                    classification_config.get("dominance_ratio", 1.5)
                ),
            ),
        }
        for objective_name in objective_names:
            row[objective_name] = result.objective_totals.get(objective_name, 0.0)
            row[f"weight_{objective_name}"] = scalarization.weights.get(
                objective_name, 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def regime_classification_frame(pareto_points: pd.DataFrame) -> pd.DataFrame:
    """Return policy-to-regime labels."""
    columns = ["policy_name", "regime"]
    if set(columns) <= set(pareto_points):
        return pareto_points[columns].copy()
    return pd.DataFrame()
