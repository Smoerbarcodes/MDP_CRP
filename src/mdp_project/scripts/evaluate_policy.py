"""Evaluate and analyze one configured policy without optimizing it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.analysis.diagnostics import action_gap_frame, marginal_value_frame
from mdp_project.analysis.latex_tables import write_policy_performance_table
from mdp_project.analysis.paper_policy_artifacts import policy_metadata
from mdp_project.analysis.plotting import (
    plot_expected_components,
    plot_heatmaps_combined,
    plot_objectives_by_time,
)
from mdp_project.analysis.policy_evaluation import (
    PolicyEvaluationResult,
    evaluate_policy_exact,
    evaluate_policy_simulation,
    objective_by_time_frame,
    objective_totals_frame,
    state_marginals_frame,
    terminal_distribution_frame,
    trajectory_summary_frame,
)
from mdp_project.analysis.policy_heatmaps import (
    heatmap_output_frame,
    policy_heatmap_frame,
)
from mdp_project.analysis.policy_summaries import (
    expected_component_by_time_frame,
    policy_summary_frame,
)
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import (
    CONFIG_ROOT,
    GENERAL_OUTPUTS,
    evaluation_objectives,
    load_config_resolving_base,
    require_model_config_path,
    resolve_path,
    run_directory,
    validate_heatmap_config,
    workflow_section,
)
from mdp_project.policies.policy_factory import BuiltPolicy, build_policy_from_config


def evaluate_configured_policy(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Run single-policy evaluation from an explicit evaluation config."""
    config_path = Path(config_path)
    workflow_config = load_config_resolving_base(config_path)
    evaluate_config = workflow_section(workflow_config, "evaluate")
    model_config = load_model_config(
        resolve_path(require_model_config_path(workflow_config), config_path.parent)
    )
    mdp = build_mdp(model_config)
    objectives = evaluation_objectives(evaluate_config, model_config)
    heatmap_config = dict(evaluate_config.get("heatmaps", {}))
    validate_heatmap_config(
        heatmap_config,
        horizon=mdp.horizon,
        num_fields=dict(model_config.get("model", {})).get("num_fields"),
    )
    policy_config = dict(evaluate_config["policy"])
    if policy_path is not None:
        policy_config.update(type="saved_artifact", path=policy_path.resolve())
    built_policy = build_policy_from_config(
        policy_config,
        mdp,
        base_dir=config_path.parent,
        model_config=model_config,
        model_config_sha256=str(model_config.get("_model_config_sha256")),
        model_implementation_sha256=str(
            model_config.get("_model_implementation_sha256")
        ),
    )

    output_dir = output_dir or evaluate_config.get(
        "output_dir", GENERAL_OUTPUTS / "evaluations"
    )
    run_name = str(evaluate_config.get("evaluation_run_name", built_policy.name))
    run_dir = run_directory(output_dir, run_name)
    tables_dir = run_dir
    heatmap_dir = run_dir / "heatmaps"
    diagnostics_dir = run_dir / "mechanism_diagnostics"
    plots_dir = run_dir / "plots"
    for directory in (tables_dir, heatmap_dir, diagnostics_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    identity, _ = policy_metadata(
        mdp,
        model_config,
        built_policy.policy,
        saved=built_policy.artifact.metadata if built_policy.artifact else None,
    )
    results = _evaluate_policy(mdp, built_policy, objectives, evaluate_config)
    primary_result = results[0]
    _write_single_policy_outputs(
        mdp,
        built_policy,
        primary_result,
        identity,
        [result for result in results if result.method == "simulation"],
        evaluate_config,
        run_dir,
        heatmap_dir,
        diagnostics_dir,
        plots_dir,
    )

    metadata = {
        **identity,
        "evaluation_run_name": run_name,
        "policy_name": built_policy.name,
        "policy_type": built_policy.policy_type,
        "output_directory": str(run_dir),
        "model_config_path": str(model_config.get("_model_config_path")),
        "model_config_sha256": str(model_config.get("_model_config_sha256")),
        "model_implementation_sha256": str(
            model_config.get("_model_implementation_sha256")
        ),
        "solver_called": False,
        "evaluation_methods": [result.method for result in results],
        "skipped_metrics": [
            "Field health is not exposed separately; potato-disease level is used "
            "for disease pressure.",
            "Low terminal health is skipped unless a health component is added.",
        ],
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def _evaluate_policy(
    mdp: Any,
    built_policy: BuiltPolicy,
    objectives: list[str],
    evaluate_config: dict[str, Any],
) -> list[PolicyEvaluationResult]:
    evaluation = dict(evaluate_config.get("evaluation", {}))
    mode = evaluation.get("method", "exact")
    run_exact = mode in {"exact", "both", "auto"} or bool(
        evaluation.get("exact", False)
    )
    run_simulation = mode in {"simulation", "both"} or bool(
        evaluation.get("simulation", False)
    )
    if not run_exact and not run_simulation:
        raise ValueError("Evaluation config must request exact, simulation, or both.")

    results: list[PolicyEvaluationResult] = []
    if run_exact:
        results.append(
            evaluate_policy_exact(
                mdp,
                built_policy.policy,
                policy_name=built_policy.name,
                policy_type=built_policy.policy_type,
                objective_names=objectives,
            )
        )
    if run_simulation:
        results.append(
            evaluate_policy_simulation(
                mdp,
                built_policy.policy,
                policy_name=built_policy.name,
                policy_type=built_policy.policy_type,
                num_replications=int(evaluation.get("num_replications", 100)),
                seed=int(evaluation.get("random_seed", 123)),
                objective_names=objectives,
            )
        )
    return results


def _write_single_policy_outputs(
    mdp: Any,
    built_policy: BuiltPolicy,
    primary_result: PolicyEvaluationResult,
    identity: dict[str, Any],
    simulation_results: list[PolicyEvaluationResult],
    evaluate_config: dict[str, Any],
    run_dir: Path,
    heatmap_dir: Path,
    diagnostics_dir: Path,
    plots_dir: Path,
) -> None:
    objective_totals_frame([primary_result]).assign(**identity).to_csv(
        run_dir / "objective_evaluation.csv",
        index=False,
    )
    objective_by_time = objective_by_time_frame([primary_result])
    objective_by_time.to_csv(run_dir / "objective_by_time.csv", index=False)
    plot_objectives_by_time(objective_by_time, plots_dir)
    scalarizations = []
    if built_policy.artifact is not None:
        scalarizations = [built_policy.artifact.scalarization]
    rotation_summary = policy_summary_frame([primary_result], scalarizations).assign(
        **identity
    )
    rotation_summary.to_csv(
        run_dir / "crop_frequency_summary.csv",
        index=False,
    )
    rotation_summary.to_csv(
        run_dir / "rotation_summary.csv",
        index=False,
    )
    write_policy_performance_table(
        rotation_summary,
        run_dir / "rotation_summary_table.tex",
        label="tab:rotation_summary",
    )
    state_marginals_frame(primary_result).to_csv(
        run_dir / "state_marginals_by_time.csv",
        index=False,
    )
    terminal_distribution_frame(primary_result).to_csv(
        run_dir / "terminal_state_distribution.csv",
        index=False,
    )
    trajectory_summary_frame(primary_result).to_csv(
        run_dir / "trajectory_summary.csv",
        index=False,
    )
    expected_components = expected_component_by_time_frame([primary_result])
    expected_components.to_csv(run_dir / "expected_components_by_time.csv", index=False)
    plot_expected_components(expected_components, plots_dir)
    _write_risk_summary(simulation_results, run_dir / "risk_summary.csv")
    _write_heatmaps(
        mdp,
        built_policy,
        dict(evaluate_config.get("heatmaps", {})),
        heatmap_dir,
    )
    _write_diagnostics(
        mdp,
        built_policy,
        dict(evaluate_config.get("diagnostics", {})),
        dict(evaluate_config.get("heatmaps", {})),
        diagnostics_dir,
    )


def _write_heatmaps(
    mdp: Any,
    built_policy: BuiltPolicy,
    heatmap_config: dict[str, Any],
    heatmap_dir: Path,
) -> None:
    if not heatmap_config.get("enabled", True):
        return
    time_steps = [int(value) for value in heatmap_config.get("time_steps", [0])]
    selected_fields = [
        int(value) for value in heatmap_config.get("selected_fields", [0])
    ]
    x_dimension = str(heatmap_config.get("x_dimension", "z"))
    y_dimension = str(heatmap_config.get("y_dimension", "q"))
    fixed_values = dict(heatmap_config.get("fixed_values", {}))
    check_reachability = heatmap_config.get("check_reachability", False)

    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    crop_names = [
        crop.value if hasattr(crop, "value") else str(crop)
        for crop in mdp.parameters.production.baseline_yield
    ]
    action_colours = {
        action: colors[index % len(colors)] for index, action in enumerate(crop_names)
    }

    for selected_field in selected_fields:
        field_param = (
            mdp.parameters.structural.field_parameters[selected_field]
            if hasattr(mdp.parameters.structural, "field_parameters")
            else None
        )
        frames_by_time = {}
        for time in time_steps:
            frame = policy_heatmap_frame(
                mdp,
                built_policy.policy,
                policy_name=built_policy.name,
                time=time,
                selected_field=selected_field,
                x_dimension=x_dimension,
                y_dimension=y_dimension,
                fixed_values=fixed_values,
                check_reachability=check_reachability,
            )
            frames_by_time[time] = frame
            file_stem = (
                f"heatmap_{built_policy.name}_field_{selected_field}_time_{time}"
            )
            heatmap_output_frame(frame, x_dimension, y_dimension).to_csv(
                heatmap_dir / f"{file_stem}.csv",
                index=False,
            )
            plot_heatmaps_combined(
                frames_by_time,
                x_dimension,
                y_dimension,
                title=f"{built_policy.name}, field {selected_field}",
                output_path=heatmap_dir / f"{file_stem}.png",
                action_colours=action_colours,
                field_param=field_param,
            )


def _write_diagnostics(
    mdp: Any,
    built_policy: BuiltPolicy,
    diagnostics_config: dict[str, Any],
    heatmap_config: dict[str, Any],
    diagnostics_dir: Path,
) -> None:
    if not diagnostics_config.get("enabled", True):
        return
    artifact = built_policy.artifact
    if artifact is None or artifact.value_function is None:
        (diagnostics_dir / "diagnostics_skipped.txt").write_text(
            "Value function not available for this policy.",
            encoding="utf-8",
        )
        return
    times = [int(value) for value in diagnostics_config.get("time_steps", [0])]
    fixed_values = dict(heatmap_config.get("fixed_values", {}))
    action_gap_frame(
        mdp,
        artifact.value_function,
        artifact.scalarization,
        states=[mdp.initial_state()],
        times=times,
    ).to_csv(diagnostics_dir / "action_gaps.csv", index=False)
    marginal_frames = [
        marginal_value_frame(
            mdp,
            artifact.value_function,
            artifact.scalarization.name,
            selected_field=int(diagnostics_config.get("selected_field", 0)),
            component=str(component),
            times=times,
            fixed_values=fixed_values,
        )
        for component in diagnostics_config.get("components", ["z", "q"])
    ]
    pd.concat(marginal_frames, ignore_index=True).to_csv(
        diagnostics_dir / "marginal_values.csv",
        index=False,
    )


def _write_risk_summary(
    simulation_results: list[PolicyEvaluationResult],
    output_path: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    for result in simulation_results:
        if not result.simulation_trajectories:
            continue
        frame = pd.DataFrame(result.simulation_trajectories)
        objective_columns = [
            column
            for column in frame.columns
            if column
            not in {
                "policy_name",
                "policy_type",
                "replication",
                "time",
                "state",
                "action",
                "next_state",
            }
        ]
        totals = frame.groupby("replication")[objective_columns].sum()
        for objective_name in objective_columns:
            rows.append(
                {
                    "policy_name": result.policy_name,
                    "objective": objective_name,
                    "mean": totals[objective_name].mean(),
                    "p05": totals[objective_name].quantile(0.05),
                    "p50": totals[objective_name].quantile(0.50),
                    "p95": totals[objective_name].quantile(0.95),
                }
            )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    """Run the single-policy evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=CONFIG_ROOT / "evaluate.yaml",
        help="Path to evaluation YAML configuration.",
    )
    parser.add_argument(
        "--policy", type=Path, help="Override the saved policy file or directory."
    )
    args = parser.parse_args()
    metadata = evaluate_configured_policy(
        args.config, output_dir=GENERAL_OUTPUTS / "evaluations", policy_path=args.policy
    )
    print(f"Policy evaluation saved to {metadata['output_directory']}")


if __name__ == "__main__":
    main()
