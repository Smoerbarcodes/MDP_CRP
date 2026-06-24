"""Approximate a Pareto frontier by solving configured scalarizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.analysis.pareto_analysis import (
    pareto_points_frame,
    regime_classification_frame,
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
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.multiobjective_backward_induction import (
    ScalarizedMDPView,
    WeightedSumScalarization,
)
from mdp_project.utils.random_seeds import set_random_seed


def run_pareto_frontier(config_path: str | Path) -> dict[str, Any]:
    """Solve the Pareto scalarization set and write outputs."""
    config_path = Path(config_path)
    workflow_config = load_config_resolving_base(config_path)
    pareto_config = workflow_section(workflow_config, "pareto")
    model_config = load_model_config(
        resolve_path(require_model_config_path(workflow_config), config_path.parent)
    )
    mdp = build_mdp(model_config)
    if pareto_config.get("solver_name", "backward_induction") != "backward_induction":
        raise ValueError("Only backward_induction solver is currently supported.")

    seed = int(pareto_config.get("random_seed", model_config.get("seed", 123)))
    set_random_seed(seed)
    scalarizations = pareto_scalarizations_from_config(pareto_config)
    evaluation_objective_names = evaluation_objectives(pareto_config, model_config)
    objective_directions = dict(pareto_config.get("objective_directions", {}))
    objective_pairs = [
        tuple(pair)
        for pair in pareto_config.get("pareto_plots", {}).get(
            "objective_pairs",
            [],
        )
    ]
    if objective_pairs:
        validate_objective_pairs(
            [list(pair) for pair in objective_pairs],
            evaluation_objective_names,
        )
    output_dir = Path(pareto_config.get("output_dir", "outputs/pareto"))
    run_name = str(pareto_config.get("pareto_run_name", "pareto_run"))
    run_dir = output_dir / run_name
    configured_policies_dir = pareto_config.get("solved_policies_dir")
    policies_dir = (
        Path(configured_policies_dir)
        if configured_policies_dir
        else run_dir / "solved_policies"
    )
    plots_dir = run_dir / "plots"
    for directory in (run_dir, policies_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pareto_plot_config = dict(pareto_config.get("pareto_plots", {}))
    if bool(pareto_plot_config.get("plot_configured_policies", False)):
        configured_policy_configs = list(pareto_plot_config.get("policies", ()))
        configured_policies = [
            build_policy_from_config(
                dict(policy_config),
                mdp,
                base_dir=config_path.parent,
                evaluation_objectives=evaluation_objective_names,
                model_config_sha256=str(model_config.get("_model_config_sha256")),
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

        configured_policy_objectives = objective_totals_frame(configured_policy_results)
    else:
        configured_policy_objectives = None

    optimized_results = []
    scalarization_by_name = {
        scalarization.name: scalarization for scalarization in scalarizations
    }
    save_policies = bool(pareto_config.get("save_policy_artifacts", True))
    save_value_function = bool(pareto_config.get("save_value_function", True))

    for scalarization in scalarizations:
        policy_artifact = policies_dir / scalarization.name
        if policy_artifact.exists():
            result = load_policy_artifact(policy_artifact)
        else:
            result = _solve_one(mdp, scalarization)
            if save_policies:
                save_policy_artifact(
                    artifact_dir=policies_dir / scalarization.name,
                    policy=result.policy,
                    scalarization=scalarization,
                    objective_names=list(scalarization.weights.keys()),
                    horizon=mdp.horizon,
                    model_name=str(model_config.get("model_name", "unknown")),
                    config=model_config,
                    run_name=scalarization.name,
                    model_config_path=str(model_config.get("_model_config_path")),
                    model_config_sha256=str(model_config.get("_model_config_sha256")),
                    solve_config_snapshot=workflow_config,
                    solver_metadata=dict(result.metadata),
                    objective_value=result.objective_value,
                    value_function=result.value_function
                    if save_value_function
                    else None,
                    q_values=None,
                )
        optimized_results.append(
            evaluate_policy_exact(
                mdp,
                result.policy,
                policy_name=scalarization.name,
                policy_type="optimized",
                objective_names=evaluation_objective_names,
            )
        )

    pareto_points = pareto_points_frame(
        optimized_results,
        scalarization_by_name,
        evaluation_objective_names,
        dict(pareto_config.get("policy_regime", {})),
    )
    pareto_points.to_csv(run_dir / "pareto_points.csv", index=False)
    regime_classification_frame(pareto_points).to_csv(
        run_dir / "regime_classification.csv",
        index=False,
    )
    _scalarization_weights_frame(scalarizations).to_csv(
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
        "solver_called": True,
        "num_scalarizations": len(scalarizations),
        "evaluation_objectives": evaluation_objective_names,
        "solved_policy_directory": str(policies_dir),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def _solve_one(mdp: Any, scalarization: WeightedSumScalarization) -> Any:
    scalarized_mdp = ScalarizedMDPView(mdp=mdp, scalarization=scalarization)
    return BackwardInductionSolver().solve(scalarized_mdp)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/pareto/pareto_frontier_example.yaml",
        help="Path to Pareto-frontier YAML configuration.",
    )
    args = parser.parse_args()
    metadata = run_pareto_frontier(args.config)
    print(f"Pareto outputs saved to {metadata['output_directory']}")


if __name__ == "__main__":
    main()
