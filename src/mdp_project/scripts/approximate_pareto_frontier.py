"""Approximate a Pareto frontier by dichotomic bi-objective search."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.analysis.dichotomic_pareto import (
    DichotomicParetoPoint,
    dichotomic_search,
)
from mdp_project.analysis.paper_policy_artifacts import PolicyRecorder
from mdp_project.analysis.pareto_analysis import (
    pareto_points_frame,
)
from mdp_project.analysis.plotting import plot_pareto_pairs
from mdp_project.analysis.policy_evaluation import (
    evaluate_policy_exact,
    objective_totals_frame,
)
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import (
    evaluation_objectives,
    load_config_resolving_base,
    pareto_scalarizations_from_config,
    require_model_config_path,
    resolve_path,
    validate_objective_pairs,
    workflow_section,
)
from mdp_project.io.policy_io import load_policy_artifact, save_policy_artifact
from mdp_project.policies.policy_factory import build_policy_from_config
from mdp_project.solvers.base_solver import SolverResult
from mdp_project.solvers.complete_policy import CompletePolicyView
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def run_pareto_frontier(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    policy_dir: str | Path | None = None,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Run dichotomic Pareto search and write workflow-compatible outputs."""
    config_path = Path(config_path)
    workflow_config = load_config_resolving_base(config_path)
    pareto_config = workflow_section(workflow_config, "pareto")
    model_config = load_model_config(
        resolve_path(require_model_config_path(workflow_config), config_path.parent)
    )
    mdp = build_mdp(model_config)
    if pareto_config.get("solver_name", "backward_induction") != "backward_induction":
        raise ValueError("Only backward_induction solver is currently supported.")

    evaluation_objective_names = evaluation_objectives(pareto_config, model_config)
    objective_directions = dict(pareto_config.get("objective_directions", {}))
    objective_pairs = [
        tuple(pair)
        for pair in pareto_config.get("pareto_plots", {}).get(
            "objective_pairs",
            [],
        )
    ]
    search_objective_pair = _search_objective_pair(
        pareto_config,
        evaluation_objective_names,
        objective_pairs,
    )
    validate_objective_pairs([list(search_objective_pair)], evaluation_objective_names)
    if objective_pairs:
        validate_objective_pairs(
            [list(pair) for pair in objective_pairs],
            evaluation_objective_names,
        )
    output_dir = Path(output_dir or pareto_config.get("output_dir", "outputs/pareto"))
    run_name = str(pareto_config.get("pareto_run_name", "pareto_run"))
    run_dir = output_dir / run_name
    configured_policies_dir = policy_dir or pareto_config.get("policy_artifacts_dir")
    policies_dir = (
        Path(configured_policies_dir)
        if configured_policies_dir
        else run_dir / "solved_policies"
    )
    plots_dir = run_dir / "plots"
    for directory in (run_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if policy_recorder is None:
        policies_dir.mkdir(parents=True, exist_ok=True)

    pareto_plot_config = dict(pareto_config.get("pareto_plots", {}))
    configured_policy_configs = list(pareto_plot_config.get("policies", ()))
    if configured_policy_configs and pareto_plot_config.get("plot_configured_policies", True):
        configured_policies = [
            build_policy_from_config(
                dict(policy_config),
                mdp,
                base_dir=config_path.parent,
                model_config=model_config,
                model_config_sha256=str(model_config.get("_model_config_sha256")),
                model_implementation_sha256=str(
                    model_config.get("_model_implementation_sha256")
                ),
            )
            for policy_config in configured_policy_configs
        ]

        configured_policy_results = [
            evaluate_policy_exact(
                mdp,
                configured_policy.policy,
                policy_name=configured_policy.name,
                policy_type=configured_policy.policy_type,
                objective_names=evaluation_objective_names,
            )
            for configured_policy in configured_policies
        ]
        if policy_recorder is not None:
            for built, settings, evaluation in zip(
                configured_policies, configured_policy_configs, configured_policy_results, strict=True
            ):
                policy_recorder.record(
                    mdp, model_config, built.policy, evaluation,
                    scalarization=built.artifact.scalarization if built.artifact else None,
                    role="fixed_rotation_benchmark", scenario="potato_intensity",
                    **{key: settings[key] for key in ("break_years", "potato_crop", "wheat_crop", "start_with")
                       if key in settings},
                )

        configured_policy_objectives = objective_totals_frame(configured_policy_results)
        configured_policy_objectives = _attach_configured_policy_metadata(
            configured_policy_objectives,
            configured_policy_configs,
        )
    else:
        configured_policy_objectives = None

    optimized_results = []
    save_policies = bool(pareto_config.get("save_policy_artifacts", True))
    save_value_function = bool(pareto_config.get("save_value_function", True))
    configured_scalarizations = _configured_scalarizations(pareto_config)
    name_factory = _legacy_name_factory(
        search_objective_pair,
        configured_scalarizations,
    )

    if policy_recorder is None:
        solver = _artifact_aware_solver(
            mdp, policies_dir, model_config=model_config,
            model_config_sha256=str(model_config.get("_model_config_sha256")),
            model_implementation_sha256=str(model_config.get("_model_implementation_sha256")),
        )
        on_evaluated = None
    else:
        solver = partial(_solve_one, mdp)
        on_evaluated = partial(
            policy_recorder.record_trial, mdp, model_config, scenario="potato_intensity"
        )
    search_points = dichotomic_search(
        mdp,
        search_objective_pair,
        objective_directions=objective_directions,
        epsilon=float(pareto_config.get("epsilon", 0.0)),
        value_tolerance=float(pareto_config.get("value_tolerance", 1e-7)),
        max_iterations=int(pareto_config.get("max_iterations", 100)),
        evaluation_objectives=evaluation_objective_names,
        solver=solver,
        name_factory=name_factory,
        on_evaluated=on_evaluated,
    )
    if policy_recorder is not None:
        policy_recorder.mark_frontier(search_points, "potato_intensity")

    for point in search_points:
        policy_artifact = policies_dir / point.scalarization.name
        should_save_policy = (
            not policy_artifact.exists()
            or point.solver_result.metadata.get("solver") != "loaded_policy_artifact"
        )
        if policy_recorder is None and save_policies and should_save_policy:
            save_policy_artifact(
                artifact_dir=policy_artifact,
                policy=point.solver_result.policy,
                scalarization=point.scalarization,
                objective_names=list(point.scalarization.weights.keys()),
                horizon=mdp.horizon,
                model_name=str(model_config.get("model_name", "unknown")),
                config=model_config,
                run_name=point.scalarization.name,
                model_config_path=str(model_config.get("_model_config_path")),
                model_config_sha256=str(model_config.get("_model_config_sha256")),
                model_implementation_sha256=str(
                    model_config.get("_model_implementation_sha256")
                ),
                solve_config_snapshot=workflow_config,
                solver_metadata=dict(point.solver_result.metadata),
                objective_value=point.solver_result.objective_value,
                value_function=point.solver_result.value_function
                if save_value_function
                else None,
                q_values=None,
            )
        optimized_results.append(point.evaluation_result)

    scalarization_by_name = {
        point.scalarization.name: point.scalarization for point in search_points
    }

    pareto_points = pareto_points_frame(
        optimized_results,
        scalarization_by_name,
        evaluation_objective_names,
        objective_directions=objective_directions,
    )
    pareto_points = _attach_dichotomic_metadata(pareto_points, search_points)
    pareto_points.to_csv(run_dir / "pareto_points.csv", index=False)
    _scalarization_weights_frame(
        [point.scalarization for point in search_points]
    ).to_csv(
        run_dir / "scalarization_weights.csv",
        index=False,
    )

    plot_pareto_pairs(
        pareto_points,
        evaluation_objective_names,
        objective_directions,
        plots_dir,
        objective_pairs=list(objective_pairs) or None,
        configured_rotations=configured_policy_objectives,
    )

    metadata = {
        "pareto_run_name": run_name,
        "output_directory": str(run_dir),
        "model_config_path": str(model_config.get("_model_config_path")),
        "model_config_sha256": str(model_config.get("_model_config_sha256")),
        "model_implementation_sha256": str(
            model_config.get("_model_implementation_sha256")
        ),
        "solver_called": True,
        "num_scalarizations": len(search_points),
        "num_dichotomic_points": len(search_points),
        "search_objective_pair": list(search_objective_pair),
        "epsilon": float(pareto_config.get("epsilon", 0.0)),
        "evaluation_objectives": evaluation_objective_names,
        "solved_policy_directory": str(
            policy_recorder.root / "policies" if policy_recorder is not None else policies_dir
        ),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def _solve_one(mdp: Any, scalarization: WeightedSumScalarization) -> Any:
    scalarized_mdp = CompletePolicyView(mdp=mdp, scalarization=scalarization)
    from mdp_project.solvers.backward_induction import BackwardInductionSolver

    return BackwardInductionSolver().solve(scalarized_mdp)


def _artifact_aware_solver(
    mdp: Any,
    policies_dir: Path,
    *,
    model_config: dict[str, Any],
    model_config_sha256: str,
    model_implementation_sha256: str,
) -> Any:
    def solve(scalarization: WeightedSumScalarization) -> SolverResult:
        artifact_dir = policies_dir / scalarization.name
        if artifact_dir.exists():
            try:
                artifact = load_policy_artifact(
                    artifact_dir,
                    mdp=mdp,
                    objective_names=list(scalarization.weights.keys()),
                    scalarization=scalarization,
                    model_config=model_config,
                    model_config_sha256=model_config_sha256,
                    model_implementation_sha256=model_implementation_sha256,
                )
                return SolverResult(
                    policy=artifact.policy,
                    value_function=artifact.value_function or {},
                    objective_value=artifact.metadata.get("objective_value"),
                    metadata={
                        "solver": "loaded_policy_artifact",
                        "artifact_dir": str(artifact_dir),
                        "scalarization": scalarization.name,
                        "weights": dict(scalarization.weights),
                    },
                )
            except (FileNotFoundError, ValueError, TypeError):
                pass
        result = _solve_one(mdp, scalarization)
        result.metadata["scalarization"] = scalarization.name
        result.metadata["weights"] = dict(scalarization.weights)
        return result

    return solve


def _scalarization_weights_frame(
    scalarizations: list[WeightedSumScalarization],
) -> pd.DataFrame:
    rows = []
    for scalarization in scalarizations:
        row: dict[str, Any] = {"scalarization": scalarization.name}
        row.update(
            {
                f"weight_{objective_name}": weight
                for objective_name, weight in scalarization.weights.items()
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)

def _attach_configured_policy_metadata(
    objective_totals: pd.DataFrame,
    policy_configs: list[Any],
) -> pd.DataFrame:
    frame = objective_totals.copy()
    metadata_by_name = {
        str(policy_config.get("name")): dict(policy_config)
        for policy_config in policy_configs
        if isinstance(policy_config, dict)
    }
    frame["break_years"] = frame["policy_name"].map(
        {
            policy_name: metadata.get("break_years")
            for policy_name, metadata in metadata_by_name.items()
        }
    )
    return frame


def _search_objective_pair(
    pareto_config: dict[str, Any],
    evaluation_objective_names: list[str],
    objective_pairs: list[tuple[str, str]],
) -> tuple[str, str]:
    configured_pair = pareto_config.get("objective_pair")
    if configured_pair:
        pair = tuple(str(value) for value in configured_pair)
        if len(pair) != 2:
            raise ValueError("pareto.objective_pair must contain exactly two names.")
        return pair  # type: ignore[return-value]

    scalarizations = dict(pareto_config.get("scalarizations", {}))
    scalarization_objectives = [
        str(value) for value in scalarizations.get("objective_names", ())
    ]
    if len(scalarization_objectives) == 2:
        return (scalarization_objectives[0], scalarization_objectives[1])
    if objective_pairs:
        return objective_pairs[0]
    if len(evaluation_objective_names) >= 2:
        return (evaluation_objective_names[0], evaluation_objective_names[1])
    raise ValueError("Pareto search requires at least two evaluation objectives.")


def _configured_scalarizations(
    pareto_config: dict[str, Any],
) -> list[WeightedSumScalarization]:
    try:
        return pareto_scalarizations_from_config(pareto_config)
    except ValueError:
        return []


def _legacy_name_factory(
    objective_pair: tuple[str, str],
    configured_scalarizations: list[WeightedSumScalarization],
) -> Any:
    default_name_factory = _default_dichotomic_name_factory(objective_pair)

    def make_name(lambda_weight: float, weights: dict[str, float]) -> str:
        normalized = _normalized_weights(weights)
        for scalarization in configured_scalarizations:
            candidate_weights = {
                name: float(scalarization.weights.get(name, 0.0))
                for name in objective_pair
            }
            if _weights_match(normalized, _normalized_weights(candidate_weights)):
                return scalarization.name
        return default_name_factory(lambda_weight, weights)

    return make_name


def _default_dichotomic_name_factory(objective_pair: tuple[str, str]) -> Any:
    def make_name(lambda_weight: float, weights: dict[str, float]) -> str:
        del weights
        if abs(lambda_weight - 1.0) <= 1e-12:
            return f"{objective_pair[0]}_only"
        if abs(lambda_weight) <= 1e-12:
            return f"{objective_pair[1]}_only"
        return (
            f"dichotomic_{_safe_name(objective_pair[0])}_{lambda_weight:.6f}_"
            f"{_safe_name(objective_pair[1])}_{1.0 - lambda_weight:.6f}"
        )

    return make_name


def _normalized_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(abs(float(value)) for value in weights.values())
    if total <= 1e-12:
        return {name: 0.0 for name in weights}
    return {name: float(value) / total for name, value in weights.items()}


def _weights_match(
    left: dict[str, float],
    right: dict[str, float],
    *,
    tolerance: float = 1e-9,
) -> bool:
    return all(
        abs(left.get(key, 0.0) - right.get(key, 0.0)) <= tolerance
        for key in left
    )


def _attach_dichotomic_metadata(
    pareto_points: pd.DataFrame,
    search_points: list[DichotomicParetoPoint],
) -> pd.DataFrame:
    metadata = {
        point.policy_name: {
            "lambda_weight": point.lambda_weight,
            "oriented_value_1": point.oriented_value_pair[0],
            "oriented_value_2": point.oriented_value_pair[1],
        }
        for point in search_points
    }
    frame = pareto_points.copy()
    frame["lambda_weight"] = frame["policy_name"].map(
        {name: row["lambda_weight"] for name, row in metadata.items()}
    )
    frame["oriented_value_1"] = frame["policy_name"].map(
        {name: row["oriented_value_1"] for name, row in metadata.items()}
    )
    frame["oriented_value_2"] = frame["policy_name"].map(
        {name: row["oriented_value_2"] for name, row in metadata.items()}
    )
    return frame


def _safe_name(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").lower()
