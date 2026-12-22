"""Compare multiple configured policies on one configured model."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.analysis.latex_tables import write_policy_performance_table
from mdp_project.analysis.paper_policy_artifacts import (
    IDENTITY_COLUMNS,
    PolicyRecorder,
    policy_metadata,
)
from mdp_project.analysis.plotting import (
    plot_expected_components,
    plot_heatmap,
    plot_objectives_by_time,
    plot_objectives_total,
)
from mdp_project.analysis.policy_evaluation import (
    PolicyEvaluationResult,
    evaluate_all_policies,
    objective_by_time_frame,
    objective_totals_frame,
)
from mdp_project.analysis.policy_fingerprint import compare_identities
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
    workflow_section,
)
from mdp_project.policies.policy_factory import BuiltPolicy, build_policy_from_config
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def compare_policies(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    policy_paths: dict[str, Path] | None = None,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Compare saved artifacts, fixed rotations, and other configured policies."""
    config_path = Path(config_path)
    workflow_config = load_config_resolving_base(config_path)
    compare_config = workflow_section(workflow_config, "compare")
    model_config = load_model_config(
        resolve_path(require_model_config_path(workflow_config), config_path.parent)
    )
    mdp = build_mdp(model_config)
    objectives = evaluation_objectives(compare_config, model_config)

    policy_configs = list(compare_config.get("policies", ()))
    if not policy_configs:
        raise ValueError("compare.policies must contain at least one policy.")
    if policy_paths:
        for policy_config in policy_configs:
            if policy_config["name"] in policy_paths:
                policy_config["path"] = policy_paths[policy_config["name"]]
    policies = [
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
        for policy_config in policy_configs
    ]

    output_dir = output_dir or compare_config.get(
        "output_dir", GENERAL_OUTPUTS / "comparisons"
    )
    run_name = str(compare_config.get("comparison_run_name", "policy_comparison"))
    run_dir = run_directory(output_dir, run_name)
    plots_dir = run_dir / "plots"
    heatmap_dir = run_dir / "heatmaps"
    for directory in (run_dir, plots_dir, heatmap_dir):
        directory.mkdir(parents=True, exist_ok=True)

    results = evaluate_all_policies(mdp, policies, compare_config, objectives)
    primary_results = results["exact"] or results["simulation"]
    if policy_recorder is not None:
        for built, config_row, evaluation in zip(
            policies, policy_configs, results["exact"], strict=True
        ):
            policy_recorder.record(
                mdp,
                model_config,
                built.policy,
                evaluation,
                scalarization=built.artifact.scalarization if built.artifact else None,
                saved_metadata=built.artifact.metadata if built.artifact else None,
                role="comparison",
                scenario=config_row.get("scenario", "baseline"),
                evaluation_scenario="baseline",
                **{
                    key: config_row[key]
                    for key in (
                        "break_years",
                        "potato_crop",
                        "wheat_crop",
                        "start_with",
                    )
                    if key in config_row
                },
            )

        identities = [
            {
                key: row[key]
                for key in (*IDENTITY_COLUMNS, "policy_hash", "evaluation_context_hash")
            }
            for row in policy_recorder.rows[-len(policies) :]
        ]
    else:
        identities = [
            policy_metadata(
                mdp,
                model_config,
                built.policy,
                saved=built.artifact.metadata if built.artifact else None,
            )[0]
            for built in policies
        ]
    pairs = [
        {
            "policy_a": policies[i].name,
            "policy_b": policies[j].name,
            **compare_identities(identities[i], identities[j]),
        }
        for i, j in combinations(range(len(policies)), 2)
    ]
    pd.DataFrame(
        pairs,
        columns=[
            "policy_a",
            "policy_b",
            "classification",
            "policies_equal",
            "same_context",
            "same_reachable_records",
        ],
    ).to_csv(run_dir / "policy_equivalence.csv", index=False)
    objectives_totals = objective_totals_frame(primary_results)
    pd.concat([objectives_totals, pd.DataFrame(identities)], axis=1).to_csv(
        run_dir / "objective_totals.csv", index=False
    )
    plot_config = dict(compare_config.get("plots", {}))
    plot_objectives_total(
        objectives_totals,
        plots_dir,
        secondary_axis_objectives=list(plot_config.get("secondary_axis_objectives", ()))
        or None,
    )

    scalarizations = _comparison_scalarizations(compare_config, policies)
    comparison = policy_summary_frame(primary_results, scalarizations)
    comparison = _attach_policy_metadata(comparison, policies)
    comparison = pd.concat([comparison, pd.DataFrame(identities)], axis=1)
    comparison.to_csv(run_dir / "policy_comparison.csv", index=False)
    comparison.to_csv(run_dir / "rotation_metric_comparison.csv", index=False)
    write_policy_performance_table(
        comparison,
        run_dir / "policy_comparison_table.tex",
        label="tab:policy_comparison",
    )
    _risk_metric_summary(results["simulation"]).to_csv(
        run_dir / "risk_metric_comparison.csv",
        index=False,
    )
    objective_by_time = objective_by_time_frame(primary_results)
    objective_by_time.to_csv(run_dir / "objective_by_time.csv", index=False)
    plot_objectives_by_time(objective_by_time, plots_dir)

    expected_components = expected_component_by_time_frame(primary_results)
    expected_components.to_csv(
        run_dir / "expected_components_by_time.csv",
        index=False,
    )
    plot_expected_components(expected_components, plots_dir)
    _write_comparison_heatmaps(
        mdp,
        policies,
        dict(compare_config.get("heatmaps", {})),
        heatmap_dir,
    )

    metadata = {
        "comparison_run_name": run_name,
        "policy_identities": identities,
        "policies_evaluated": [policy.name for policy in policies],
        "output_directory": str(run_dir),
        "model_config_path": str(model_config.get("_model_config_path")),
        "model_config_sha256": str(model_config.get("_model_config_sha256")),
        "model_implementation_sha256": str(
            model_config.get("_model_implementation_sha256")
        ),
        "solver_called": False,
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def _comparison_scalarizations(
    compare_config: dict[str, Any],
    policies: list[BuiltPolicy],
) -> list[WeightedSumScalarization]:
    if compare_config.get("reporting_scalarization"):
        scalarization = dict(compare_config["reporting_scalarization"])
        return [
            WeightedSumScalarization(
                name=str(scalarization["name"]),
                weights=dict(scalarization["weights"]),
                component_discounts=dict(scalarization.get("component_discounts", {})),
            )
        ]
    return [
        policy.artifact.scalarization
        for policy in policies
        if policy.artifact is not None
    ][:1]


def _attach_policy_metadata(
    comparison: pd.DataFrame,
    policies: list[BuiltPolicy],
) -> pd.DataFrame:
    comparison = comparison.copy()
    metadata_by_name = {policy.name: policy.metadata or {} for policy in policies}
    comparison["break_years"] = comparison["policy_name"].map(
        {
            name: metadata.get("break_years")
            for name, metadata in metadata_by_name.items()
        }
    )
    comparison["artifact_path"] = comparison["policy_name"].map(
        {
            name: metadata.get("artifact_path")
            for name, metadata in metadata_by_name.items()
        }
    )
    return comparison


def _risk_metric_summary(
    simulation_results: list[PolicyEvaluationResult],
) -> pd.DataFrame:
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
    return pd.DataFrame(rows)


def _write_comparison_heatmaps(
    mdp: Any,
    policies: list[BuiltPolicy],
    heatmap_config: dict[str, Any],
    heatmap_dir: Path,
) -> None:
    if not heatmap_config or not heatmap_config.get("enabled", False):
        return
    requested_names = set(heatmap_config.get("policy_names", []))
    selected_policies = [
        policy
        for policy in policies
        if not requested_names or policy.name in requested_names
    ]
    time_steps = [int(value) for value in heatmap_config.get("time_steps", [0])]
    selected_fields = [
        int(value) for value in heatmap_config.get("selected_fields", [0])
    ]
    x_dimension = str(heatmap_config.get("x_dimension", "z"))
    y_dimension = str(heatmap_config.get("y_dimension", "q"))
    fixed_values = dict(heatmap_config.get("fixed_values", {}))
    for policy in selected_policies:
        for selected_field in selected_fields:
            for time in time_steps:
                frame = policy_heatmap_frame(
                    mdp,
                    policy.policy,
                    policy_name=policy.name,
                    time=time,
                    selected_field=selected_field,
                    x_dimension=x_dimension,
                    y_dimension=y_dimension,
                    fixed_values=fixed_values,
                )
                file_stem = f"heatmap_{policy.name}_field_{selected_field}_time_{time}"
                heatmap_output_frame(frame, x_dimension, y_dimension).to_csv(
                    heatmap_dir / f"{file_stem}.csv",
                    index=False,
                )
                valid_frame = frame[frame["valid"]] if "valid" in frame else frame
                plot_heatmap(
                    valid_frame,
                    x_dimension,
                    y_dimension,
                    title=f"{policy.name}, field {selected_field}, time {time}",
                    output_path=heatmap_dir / f"{file_stem}.png",
                )


def main() -> None:
    """Run the policy-comparison command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=CONFIG_ROOT / "compare.yaml",
        help="Path to comparison YAML configuration.",
    )
    args = parser.parse_args()
    metadata = compare_policies(args.config, output_dir=GENERAL_OUTPUTS / "comparisons")
    print(f"Policy comparison saved to {metadata['output_directory']}")


if __name__ == "__main__":
    main()
