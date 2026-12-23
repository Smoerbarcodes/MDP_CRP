"""Dichotomic search for supported bi-objective Pareto points."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isclose
from typing import Any

from mdp_project.analysis.policy_evaluation import (
    PolicyEvaluationResult,
    evaluate_policy_exact,
)
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.base_solver import SolverResult
from mdp_project.solvers.complete_policy import CompletePolicyView
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


@dataclass(frozen=True)
class DichotomicParetoPoint:
    """One supported policy and its evaluated objective vector."""

    policy_name: str
    scalarization: WeightedSumScalarization
    solver_result: SolverResult
    evaluation_result: PolicyEvaluationResult
    value_pair: tuple[float, float]
    oriented_value_pair: tuple[float, float]
    lambda_weight: float
    trial: int = 0


ScalarizationSolver = Callable[[WeightedSumScalarization], SolverResult]
ScalarizationNameFactory = Callable[[float, Mapping[str, float]], str]


def dichotomic_search(
    mdp: FiniteHorizonMDP,
    objective_pair: tuple[str, str],
    *,
    objective_directions: Mapping[str, str] | None = None,
    epsilon: float = 0.1,
    value_tolerance: float = 1e-7,
    max_iterations: int = 100,
    evaluation_objectives: list[str] | None = None,
    solver: ScalarizationSolver | None = None,
    name_factory: ScalarizationNameFactory | None = None,
    on_evaluated: Callable[[DichotomicParetoPoint], None] | None = None,
) -> list[DichotomicParetoPoint]:
    """Return supported deterministic policies found by dichotomic search.

    The search is performed in oriented coordinates where every objective is
    maximized. Raw minimization objectives keep their normal reporting sign in
    ``value_pair`` but receive a negative scalarization weight and a negated
    internal value in ``oriented_value_pair``.
    """
    if epsilon < 0.0:
        raise ValueError("epsilon must be non-negative.")
    if len(objective_pair) != 2:
        raise ValueError("objective_pair must contain exactly two objectives.")
    if value_tolerance <= 0.0:
        raise ValueError("value_tolerance must be positive.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    directions = objective_directions or {}
    objective_signs = tuple(
        _objective_sign(name, directions) for name in objective_pair
    )
    objectives = evaluation_objectives or list(objective_pair)
    for objective_name in objective_pair:
        if objective_name not in objectives:
            objectives.append(objective_name)

    solve = solver or _default_solver(mdp)
    make_name = name_factory or _default_name_factory(objective_pair)

    left = _solve_weight(
        mdp,
        objective_pair,
        objective_signs,
        lambda_weight=0.0,
        trial=0,
        evaluation_objectives=objectives,
        solve=solve,
        make_name=make_name,
        on_evaluated=on_evaluated,
    )
    right = _solve_weight(
        mdp,
        objective_pair,
        objective_signs,
        lambda_weight=1.0,
        trial=1,
        evaluation_objectives=objectives,
        solve=solve,
        make_name=make_name,
        on_evaluated=on_evaluated,
    )

    points = _sorted_unique_points([left, right], value_tolerance)
    if len(points) == 1:
        return points

    index = 0
    iterations = 0
    while index < len(points) - 1 and iterations < max_iterations:
        iterations += 1
        left = points[index]
        right = points[index + 1]

        delta_1 = right.oriented_value_pair[0] - left.oriented_value_pair[0]
        delta_2 = left.oriented_value_pair[1] - right.oriented_value_pair[1]
        denominator = delta_1 + delta_2
        if denominator <= value_tolerance:
            index += 1
            continue

        lambda_weight = delta_2 / denominator
        if lambda_weight <= value_tolerance or lambda_weight >= 1.0 - value_tolerance:
            index += 1
            continue
        candidate = _solve_weight(
            mdp,
            objective_pair,
            objective_signs,
            lambda_weight=lambda_weight,
            trial=iterations + 1,
            evaluation_objectives=objectives,
            solve=solve,
            make_name=make_name,
            on_evaluated=on_evaluated,
        )

        if _contains_point(points, candidate, value_tolerance):
            index += 1
            continue

        candidate_scalar_value = _scalar_value(
            candidate.oriented_value_pair,
            lambda_weight,
        )
        left_scalar_value = _scalar_value(left.oriented_value_pair, lambda_weight)
        if candidate_scalar_value > left_scalar_value + epsilon:
            points = _sorted_unique_points([*points, candidate], value_tolerance)
        else:
            index += 1

    return points


def _solve_weight(
    mdp: FiniteHorizonMDP,
    objective_pair: tuple[str, str],
    objective_signs: tuple[float, float],
    *,
    lambda_weight: float,
    trial: int,
    evaluation_objectives: list[str],
    solve: ScalarizationSolver,
    make_name: ScalarizationNameFactory,
    on_evaluated: Callable[[DichotomicParetoPoint], None] | None,
) -> DichotomicParetoPoint:
    weights = {
        objective_pair[0]: lambda_weight * objective_signs[0],
        objective_pair[1]: (1.0 - lambda_weight) * objective_signs[1],
    }
    name = make_name(lambda_weight, weights)
    scalarization = WeightedSumScalarization(name=name, weights=weights)
    solver_result = solve(scalarization)
    evaluation_result = evaluate_policy_exact(
        mdp,
        solver_result.policy,
        policy_name=name,
        policy_type="optimized",
        objective_names=evaluation_objectives,
    )
    value_pair = (
        float(evaluation_result.objective_totals.get(objective_pair[0], 0.0)),
        float(evaluation_result.objective_totals.get(objective_pair[1], 0.0)),
    )
    oriented_value_pair = (
        objective_signs[0] * value_pair[0],
        objective_signs[1] * value_pair[1],
    )
    point = DichotomicParetoPoint(
        policy_name=name,
        scalarization=scalarization,
        solver_result=solver_result,
        evaluation_result=evaluation_result,
        value_pair=value_pair,
        oriented_value_pair=oriented_value_pair,
        lambda_weight=lambda_weight,
        trial=trial,
    )
    if on_evaluated is not None:
        on_evaluated(point)
    return point


def _default_solver(mdp: FiniteHorizonMDP) -> ScalarizationSolver:
    states = tuple(mdp.states()) if callable(getattr(mdp, "states", None)) else None

    def solve(scalarization: WeightedSumScalarization) -> SolverResult:
        scalarized_mdp = CompletePolicyView(mdp=mdp, scalarization=scalarization)
        result = BackwardInductionSolver(states=states).solve(scalarized_mdp)
        result.metadata["scalarization"] = scalarization.name
        result.metadata["weights"] = dict(scalarization.weights)
        return result

    return solve


def _default_name_factory(
    objective_pair: tuple[str, str],
) -> ScalarizationNameFactory:
    def make_name(lambda_weight: float, weights: Mapping[str, float]) -> str:
        del weights
        if isclose(lambda_weight, 1.0, abs_tol=1e-12):
            return f"{objective_pair[0]}_only"
        if isclose(lambda_weight, 0.0, abs_tol=1e-12):
            return f"{objective_pair[1]}_only"
        return (
            f"dichotomic_{_safe_name(objective_pair[0])}_"
            f"{lambda_weight:.6f}_{_safe_name(objective_pair[1])}_"
            f"{1.0 - lambda_weight:.6f}"
        )

    return make_name


def _sorted_unique_points(
    points: list[DichotomicParetoPoint],
    value_tolerance: float,
) -> list[DichotomicParetoPoint]:
    result: list[DichotomicParetoPoint] = []
    for point in sorted(points, key=lambda item: item.oriented_value_pair[0]):
        if not _contains_point(result, point, value_tolerance):
            result.append(point)
    return result


def _contains_point(
    points: list[DichotomicParetoPoint],
    candidate: DichotomicParetoPoint,
    value_tolerance: float,
) -> bool:
    candidate_signature = _policy_signature(candidate.solver_result.policy)
    for point in points:
        if _values_close(
            point.oriented_value_pair,
            candidate.oriented_value_pair,
            value_tolerance,
        ):
            return True
        if _policy_signature(point.solver_result.policy) == candidate_signature:
            return True
    return False


def _values_close(
    left: tuple[float, float],
    right: tuple[float, float],
    tolerance: float,
) -> bool:
    return all(
        isclose(left_value, right_value, rel_tol=tolerance, abs_tol=tolerance)
        for left_value, right_value in zip(left, right, strict=True)
    )


def _policy_signature(policy: Any) -> tuple[Any, ...]:
    action_table = getattr(policy, "action_table", None)
    if isinstance(action_table, Mapping):
        return tuple(
            sorted(
                (repr(time), repr(state), repr(action))
                for (time, state), action in action_table.items()
            )
        )
    return (policy.__class__.__module__, policy.__class__.__name__, repr(policy))


def _scalar_value(value_pair: tuple[float, float], lambda_weight: float) -> float:
    return lambda_weight * value_pair[0] + (1.0 - lambda_weight) * value_pair[1]


def _objective_sign(
    objective_name: str,
    objective_directions: Mapping[str, str],
) -> float:
    direction = str(objective_directions.get(objective_name, "maximize")).lower()
    if direction in {"maximize", "max", "benefit", "positive"}:
        return 1.0
    if direction in {"minimize", "min", "cost", "penalty", "negative"}:
        return -1.0
    raise ValueError(
        f"Unknown direction {direction!r} for objective {objective_name!r}."
    )


def _safe_name(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").lower()
