"""Catalog-driven sensitivity-analysis workflow."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mdp_project.analysis.dichotomic_pareto import (
    DichotomicParetoPoint,
    dichotomic_search,
)
from mdp_project.analysis.latex_tables import write_sensitivity_scalarization_table
from mdp_project.analysis.paper_policy_artifacts import PolicyRecorder
from mdp_project.analysis.pareto_analysis import (
    pareto_points_frame,
)
from mdp_project.analysis.plotting import plot_pareto_pairs
from mdp_project.analysis.policy_evaluation import (
    PolicyEvaluationResult,
    evaluate_policy_exact,
    evaluate_policy_simulation,
    exact_policy_objective_summary,
    objective_by_time_frame,
    objective_totals_frame,
    simulation_objective_summary,
)
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import CONFIG_ROOT, resolve_path
from mdp_project.io.policy_io import save_policy_artifact
from mdp_project.policies.policy_factory import FixedRotationPolicy
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.complete_policy import CompletePolicyView
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)

DEFAULT_SCENARIO_CONFIG = CONFIG_ROOT / "paper" / "scenarios.yaml"
DEFAULT_EVALUATION_OBJECTIVES = [
    "gross_margin",
    "environmental_input",
    "high_pressure_count",
    "nitrogen",
    "fungicide",
]
DEFAULT_OBJECTIVE_DIRECTIONS = {
    "gross_margin": "maximize",
    "environmental_input": "minimize",
    "high_pressure_count": "minimize",
    "nitrogen": "minimize",
    "fungicide": "minimize",
}
OBJECTIVE_ALIASES = {
    "disease": "high_pressure_count",
    "pressure": "high_pressure_count",
    "profit": "gross_margin",
}
PAPER_SUMMARY_SCENARIOS = (
    "baseline",
    "potato_more_profitable",
    "potato_less_profitable",
    "high_response",
    "low_response",
)


@dataclass(frozen=True)
class SensitivityScenario:
    """One standalone sensitivity scenario from the scenario catalog."""

    scenario_id: str
    display_name: str
    description: str
    parameter_overrides: dict[str, Any]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioCatalog:
    """Loaded scenario catalog plus its default baseline model path."""

    path: Path
    baseline_model_config: Path
    scenarios: tuple[SensitivityScenario, ...]

    @property
    def by_id(self) -> dict[str, SensitivityScenario]:
        return {scenario.scenario_id: scenario for scenario in self.scenarios}


def load_scenario_catalog(
    scenario_config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
) -> ScenarioCatalog:
    """Load standalone sensitivity scenarios from YAML."""
    path = Path(scenario_config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    default_model_config = CONFIG_ROOT / "models" / "baseline.yaml"
    baseline_model_config = resolve_path(
        raw.get("baseline_model_config", default_model_config),
        path.parent,
    )
    scenarios = tuple(_scenario_from_row(row) for row in raw.get("scenarios", ()))
    if not scenarios:
        raise ValueError(f"No scenarios found in {path}.")
    if "baseline" not in {scenario.scenario_id for scenario in scenarios}:
        raise ValueError(
            "Sensitivity scenario catalog must include scenario_id 'baseline'."
        )
    return ScenarioCatalog(
        path=path,
        baseline_model_config=baseline_model_config,
        scenarios=scenarios,
    )


def run_sensitivity_analysis(
    *,
    scenario_config_path: str | Path = DEFAULT_SCENARIO_CONFIG,
    model_config_path: str | Path | None = None,
    scenario_ids: list[str] | None = None,
    run_all: bool = False,
    mode: str = "scalarization",
    output_dir: str | Path,
    policy_dir: Path | None = None,
    policy_recorder: PolicyRecorder | None = None,
    scalarization: WeightedSumScalarization | None = None,
    objective_pair: tuple[str, str] = ("gross_margin", "high_pressure_count"),
    objective_directions: dict[str, str] | None = None,
    epsilon: float = 0.0,
    max_iterations: int = 100,
    include_fixed_rotations: bool = False,
    fixed_rotations: tuple[int, ...] = (2, 3, 4),
    save_policy_artifacts: bool = True,
    evaluate_policy: bool = False,
    calculate_risk: bool = False,
    simulate: bool = False,
    n_replications: int = 1000,
    random_seed: int = 123,
    small_test: bool = False,
) -> dict[str, Any]:
    """Run scalarization, Pareto, or both modes for selected standalone scenarios."""
    mode = str(mode).lower()
    if mode not in {"scalarization", "pareto", "both"}:
        raise ValueError("mode must be one of: scalarization, pareto, both.")

    catalog = load_scenario_catalog(scenario_config_path)
    baseline_path = (
        Path(model_config_path) if model_config_path else catalog.baseline_model_config
    )
    baseline_config = load_model_config(baseline_path)
    if small_test:
        baseline_config = _small_test_config(baseline_config)

    selected_scenarios = _select_scenarios(catalog, scenario_ids, run_all)
    directions = {
        **DEFAULT_OBJECTIVE_DIRECTIONS,
        **{
            _objective_name(key): value
            for key, value in (objective_directions or {}).items()
        },
    }
    modes = ("scalarization", "pareto") if mode == "both" else (mode,)
    metadata: dict[str, Any] = {
        "scenario_config_path": str(catalog.path),
        "model_config_path": str(baseline_path),
        "output_directory": str(output_dir),
        "mode": mode,
        "scenarios": [scenario.scenario_id for scenario in selected_scenarios],
        "modes": {},
    }
    for current_mode in modes:
        if current_mode == "scalarization":
            mode_metadata = run_scalarization_scenarios(
                baseline_config=baseline_config,
                scenarios=selected_scenarios,
                output_dir=Path(output_dir),
                policy_dir=policy_dir,
                policy_recorder=policy_recorder,
                scalarization=scalarization or _default_scalarization(),
                include_fixed_rotations=include_fixed_rotations,
                fixed_rotations=fixed_rotations,
                save_policy_artifacts=save_policy_artifacts,
                evaluate_policy=evaluate_policy,
                simulate=simulate,
                n_replications=n_replications,
                random_seed=random_seed,
            )
        else:
            mode_metadata = run_pareto_scenarios(
                baseline_config=baseline_config,
                scenarios=selected_scenarios,
                output_dir=Path(output_dir),
                policy_dir=policy_dir,
                policy_recorder=policy_recorder,
                objective_pair=tuple(_objective_name(name) for name in objective_pair),
                objective_directions=directions,
                epsilon=epsilon,
                max_iterations=max_iterations,
                include_fixed_rotations=include_fixed_rotations,
                fixed_rotations=fixed_rotations,
                calculate_risk=calculate_risk,
                simulate=simulate,
                n_replications=n_replications,
                random_seed=random_seed,
            )
        metadata["modes"][current_mode] = mode_metadata
    return metadata


def run_scalarization_scenarios(
    *,
    baseline_config: dict[str, Any],
    scenarios: list[SensitivityScenario],
    output_dir: Path,
    policy_dir: Path | None,
    scalarization: WeightedSumScalarization,
    include_fixed_rotations: bool,
    fixed_rotations: tuple[int, ...],
    save_policy_artifacts: bool,
    evaluate_policy: bool,
    simulate: bool,
    n_replications: int,
    random_seed: int,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Solve and evaluate one scalarized optimum per scenario."""
    scalarization = _normalized_scalarization(scalarization)
    baseline_result = _run_scalarization_one(
        baseline_config=baseline_config,
        scenario=_baseline_scenario(),
        output_dir=output_dir,
        policy_dir=policy_dir,
        policy_recorder=policy_recorder,
        scalarization=scalarization,
        baseline_totals=None,
        include_fixed_rotations=False,
        fixed_rotations=(),
        save_policy_artifacts=False,
        evaluate_policy=False,
        simulate=False,
        n_replications=n_replications,
        random_seed=random_seed,
        write_outputs=False,
    )
    baseline_totals = baseline_result["optimized_totals"]

    aggregate_rows: list[dict[str, Any]] = []
    aggregate_simulation_rows: list[dict[str, Any]] = []
    scenario_metadata: list[dict[str, Any]] = []
    for scenario in scenarios:
        result = _run_scalarization_one(
            baseline_config=baseline_config,
            scenario=scenario,
            output_dir=output_dir,
            policy_dir=policy_dir,
            policy_recorder=policy_recorder,
            scalarization=scalarization,
            baseline_totals=baseline_totals,
            include_fixed_rotations=include_fixed_rotations,
            fixed_rotations=fixed_rotations,
            save_policy_artifacts=save_policy_artifacts,
            evaluate_policy=evaluate_policy,
            simulate=simulate,
            n_replications=n_replications,
            random_seed=random_seed,
            write_outputs=True,
        )
        aggregate_rows.extend(result["rows"])
        aggregate_simulation_rows.extend(result["simulation_summary_rows"])
        scenario_metadata.append(result["metadata"])

    aggregate = pd.DataFrame(aggregate_rows)
    aggregate_dir = output_dir / "_aggregate" / "scalarization"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(aggregate_dir / "summary.csv", index=False)
    (aggregate_dir / "summary.json").write_text(
        json.dumps(aggregate_rows, indent=2),
        encoding="utf-8",
    )
    write_sensitivity_scalarization_table(
        aggregate,
        aggregate_dir / "summary_table.tex",
        baseline_totals=baseline_totals,
        scalarization_weights=scalarization.weights,
        scenario_ids=PAPER_SUMMARY_SCENARIOS,
    )
    if aggregate_simulation_rows:
        pd.DataFrame(aggregate_simulation_rows).to_csv(
            aggregate_dir / "policy_evaluation_simulation_summary.csv",
            index=False,
        )
    metadata = {
        "mode": "scalarization",
        "output_directory": str(aggregate_dir),
        "scalarization": _scalarization_metadata(scalarization),
        "baseline_reference": baseline_totals,
        "policy_evaluation_requested": evaluate_policy,
        "simulation_requested": simulate,
        "random_seed": random_seed if simulate else None,
        "n_replications": n_replications if simulate else None,
        "scenario_outputs": scenario_metadata,
    }
    (aggregate_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def run_pareto_scenarios(
    *,
    baseline_config: dict[str, Any],
    scenarios: list[SensitivityScenario],
    output_dir: Path,
    policy_dir: Path | None,
    objective_pair: tuple[str, str],
    objective_directions: dict[str, str],
    epsilon: float,
    max_iterations: int,
    include_fixed_rotations: bool,
    fixed_rotations: tuple[int, ...],
    simulate: bool,
    n_replications: int,
    random_seed: int,
    calculate_risk: bool = False,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Run dichotomic Pareto search per scenario."""
    aggregate_pareto_rows: list[dict[str, Any]] = []
    aggregate_fixed_rows: list[dict[str, Any]] = []
    aggregate_plot_rows: list[dict[str, Any]] = []
    aggregate_simulation_rows: list[dict[str, Any]] = []
    scenario_metadata: list[dict[str, Any]] = []
    for scenario in scenarios:
        result = _run_pareto_one(
            baseline_config=baseline_config,
            scenario=scenario,
            output_dir=output_dir,
            policy_dir=policy_dir,
            policy_recorder=policy_recorder,
            objective_pair=objective_pair,
            objective_directions=objective_directions,
            epsilon=epsilon,
            max_iterations=max_iterations,
            include_fixed_rotations=include_fixed_rotations,
            fixed_rotations=fixed_rotations,
            calculate_risk=calculate_risk,
            simulate=simulate,
            n_replications=n_replications,
            random_seed=random_seed,
        )
        aggregate_pareto_rows.extend(result["pareto_rows"])
        aggregate_fixed_rows.extend(result["fixed_rows"])
        aggregate_plot_rows.extend(result["plot_rows"])
        aggregate_simulation_rows.extend(result["simulation_summary_rows"])
        scenario_metadata.append(result["metadata"])

    aggregate_dir = output_dir / "_aggregate" / "pareto"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(aggregate_pareto_rows).to_csv(
        aggregate_dir / "pareto_points.csv",
        index=False,
    )
    (aggregate_dir / "pareto_points.json").write_text(
        json.dumps(aggregate_pareto_rows, indent=2),
        encoding="utf-8",
    )
    if aggregate_fixed_rows:
        pd.DataFrame(aggregate_fixed_rows).to_csv(
            aggregate_dir / "fixed_rotation_evaluations.csv",
            index=False,
        )
    if aggregate_plot_rows:
        pd.DataFrame(aggregate_plot_rows).to_csv(
            aggregate_dir / "pareto_plot_data.csv",
            index=False,
        )
    if aggregate_simulation_rows:
        pd.DataFrame(aggregate_simulation_rows).to_csv(
            aggregate_dir / "policy_evaluation_simulation_summary.csv",
            index=False,
        )
    metadata = {
        "mode": "pareto",
        "output_directory": str(aggregate_dir),
        "objective_pair": list(objective_pair),
        "epsilon": epsilon,
        "max_iterations": max_iterations,
        "simulation_requested": simulate,
        "random_seed": random_seed if simulate else None,
        "n_replications": n_replications if simulate else None,
        "scenario_outputs": scenario_metadata,
    }
    (aggregate_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def build_scenario_model_config(
    baseline_config: dict[str, Any],
    scenario: SensitivityScenario,
) -> dict[str, Any]:
    """Return a fresh model config with scenario overrides applied."""
    config = copy.deepcopy(baseline_config)
    _deep_merge(config, scenario.parameter_overrides)
    return config


def _run_scalarization_one(
    *,
    baseline_config: dict[str, Any],
    scenario: SensitivityScenario,
    output_dir: Path,
    policy_dir: Path | None,
    policy_recorder: PolicyRecorder | None,
    scalarization: WeightedSumScalarization,
    baseline_totals: dict[str, float] | None,
    include_fixed_rotations: bool,
    fixed_rotations: tuple[int, ...],
    save_policy_artifacts: bool,
    evaluate_policy: bool,
    simulate: bool,
    n_replications: int,
    random_seed: int,
    write_outputs: bool,
) -> dict[str, Any]:
    scenario_dir = output_dir / scenario.scenario_id / "scalarization"
    if write_outputs:
        scenario_dir.mkdir(parents=True, exist_ok=True)
    scenario_config = build_scenario_model_config(baseline_config, scenario)
    mdp = build_mdp(scenario_config)
    solver_result = BackwardInductionSolver().solve(
        CompletePolicyView(mdp=mdp, scalarization=scalarization)
    )
    objectives = _evaluation_objectives(scalarization.weights)
    optimized_eval = evaluate_policy_exact(
        mdp,
        solver_result.policy,
        policy_name=scalarization.name,
        policy_type="optimized",
        objective_names=objectives,
    )
    policy_results = [optimized_eval]
    if include_fixed_rotations:
        policy_results.extend(
            _fixed_rotation_evaluations(mdp, fixed_rotations, objectives)
        )
    artifact_path = None
    if policy_recorder is not None:
        artifact_path = policy_recorder.record(
            mdp, scenario_config, solver_result.policy, optimized_eval,
            scalarization=scalarization,
            role="scenario_optimum" if write_outputs else "sensitivity_denominator",
            scenario=scenario.scenario_id,
            objective_value=solver_result.objective_value,
        )
        if include_fixed_rotations:
            _record_fixed_rotations(
                policy_recorder, mdp, scenario_config, fixed_rotations,
                policy_results[1:], scenario.scenario_id,
            )
    simulation_results: list[PolicyEvaluationResult] = []
    simulation_summary_rows: list[dict[str, Any]] = []
    if simulate:
        simulation_policy_specs = [
            (scalarization.name, "optimized", solver_result.policy),
        ]
        if include_fixed_rotations:
            simulation_policy_specs.extend(
                (
                    f"fixed_rotation_{break_years}_break_years",
                    "fixed_rotation",
                    FixedRotationPolicy(break_years=break_years),
                )
                for break_years in fixed_rotations
            )
        simulation_results = _simulate_policy_results(
            mdp=mdp,
            policies=simulation_policy_specs,
            objective_names=objectives,
            n_replications=n_replications,
            random_seed=random_seed,
        )
        simulation_summary_rows = _with_scenario_columns(
            simulation_objective_summary(
                simulation_results,
                objective_names=objectives,
            ),
            scenario,
        )

    rows = _evaluation_rows(
        scenario,
        policy_results,
        baseline_totals=baseline_totals,
    )
    metadata = {
        "scenario_id": scenario.scenario_id,
        "display_name": scenario.display_name,
        "output_directory": str(scenario_dir),
        "scalarization": _scalarization_metadata(scalarization),
        "evaluation_objectives": objectives,
        "fixed_rotation_break_years": list(fixed_rotations)
        if include_fixed_rotations
        else [],
        "policy_evaluation_requested": evaluate_policy,
        "simulation_requested": simulate,
        "random_seed": random_seed if simulate else None,
        "n_replications": n_replications if simulate else None,
    }
    if artifact_path is not None:
        metadata["policy_artifact"] = str(artifact_path)
    if write_outputs:
        _write_yaml(scenario_dir / "scenario_config_used.yaml", scenario_config)
        _write_json(
            scenario_dir / "scenario_metadata.json",
            _scenario_metadata(scenario),
        )
        _write_json(
            scenario_dir / "scalarization.json",
            _scalarization_metadata(scalarization),
        )
        objective_totals_frame(policy_results).to_csv(
            scenario_dir / "policy_evaluations.csv",
            index=False,
        )
        if evaluate_policy or simulate:
            objective_totals_frame(policy_results).to_csv(
                scenario_dir / "policy_evaluation_exact.csv",
                index=False,
            )
            objective_by_time_frame(policy_results).to_csv(
                scenario_dir / "policy_evaluation_exact_by_time.csv",
                index=False,
            )
        if simulation_results:
            objective_totals_frame(simulation_results).to_csv(
                scenario_dir / "policy_evaluation_simulation.csv",
                index=False,
            )
        if simulation_summary_rows:
            pd.DataFrame(simulation_summary_rows).to_csv(
                scenario_dir / "policy_evaluation_simulation_summary.csv",
                index=False,
            )
        pd.DataFrame(rows).to_csv(scenario_dir / "summary.csv", index=False)
        _write_json(scenario_dir / "summary.json", rows)
        _write_json(
            scenario_dir / "baseline_reference.json",
            baseline_totals or optimized_eval.objective_totals,
        )
        if save_policy_artifacts and policy_recorder is None:
            artifact_root = (
                policy_dir / scenario.scenario_id
                if policy_dir is not None
                else scenario_dir / "solved_policies"
            )
            save_policy_artifact(
                artifact_dir=artifact_root / scalarization.name,
                policy=solver_result.policy,
                scalarization=scalarization,
                objective_names=list(scalarization.weights.keys()),
                horizon=mdp.horizon,
                model_name=str(scenario_config.get("model_name", "unknown")),
                config=scenario_config,
                run_name=scalarization.name,
                model_config_path=str(scenario_config.get("_model_config_path")),
                model_config_sha256=str(scenario_config.get("_model_config_sha256")),
                model_implementation_sha256=str(
                    scenario_config.get("_model_implementation_sha256")
                ),
                solve_config_snapshot={
                    "scenario": _scenario_metadata(scenario),
                    "scalarization": _scalarization_metadata(scalarization),
                },
                solver_metadata=dict(solver_result.metadata),
                objective_value=solver_result.objective_value,
                value_function=solver_result.value_function,
                q_values=None,
            )
        _write_json(scenario_dir / "metadata.json", metadata)
    return {
        "optimized_totals": optimized_eval.objective_totals,
        "rows": rows,
        "simulation_summary_rows": simulation_summary_rows,
        "metadata": metadata,
    }


def _run_pareto_one(
    *,
    baseline_config: dict[str, Any],
    scenario: SensitivityScenario,
    output_dir: Path,
    policy_dir: Path | None,
    policy_recorder: PolicyRecorder | None,
    objective_pair: tuple[str, str],
    objective_directions: dict[str, str],
    epsilon: float,
    max_iterations: int,
    include_fixed_rotations: bool,
    fixed_rotations: tuple[int, ...],
    calculate_risk: bool,
    simulate: bool,
    n_replications: int,
    random_seed: int,
) -> dict[str, Any]:
    scenario_dir = output_dir / scenario.scenario_id / "pareto"
    plots_dir = scenario_dir / "plots"
    for directory in (scenario_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)
    scenario_config = build_scenario_model_config(baseline_config, scenario)
    mdp = build_mdp(scenario_config)
    objectives = _evaluation_objectives(dict.fromkeys(objective_pair, 1.0))

    def record_trial(point: DichotomicParetoPoint) -> None:
        assert policy_recorder is not None
        policy_recorder.record_trial(mdp, scenario_config, point, scenario=scenario.scenario_id)

    points = dichotomic_search(
        mdp,
        objective_pair,
        objective_directions=objective_directions,
        epsilon=epsilon,
        max_iterations=max_iterations,
        evaluation_objectives=objectives,
        on_evaluated=record_trial if policy_recorder is not None else None,
    )
    trial_paths = (
        policy_recorder.mark_frontier(points, scenario.scenario_id)
        if policy_recorder is not None else {}
    )
    if policy_dir is not None and policy_recorder is None:
        for point in points:
            save_policy_artifact(
                artifact_dir=policy_dir / scenario.scenario_id / point.policy_name,
                policy=point.solver_result.policy,
                scalarization=point.scalarization,
                objective_names=list(point.scalarization.weights),
                horizon=mdp.horizon,
                model_name=scenario_config["model_name"],
                config=scenario_config,
                run_name=point.policy_name,
                objective_value=point.solver_result.objective_value,
                solver_metadata=point.solver_result.metadata,
            )
    scalarizations = {point.policy_name: point.scalarization for point in points}
    pareto_frame = pareto_points_frame(
        [point.evaluation_result for point in points],
        scalarizations,
        objectives,
        objective_directions=objective_directions,
    )
    pareto_frame = _attach_point_metadata(pareto_frame, points)
    pareto_frame.insert(0, "scenario_id", scenario.scenario_id)
    pareto_frame.insert(1, "display_name", scenario.display_name)
    pareto_frame.to_csv(scenario_dir / "pareto_points.csv", index=False)
    _scalarization_weights_frame([point.scalarization for point in points]).to_csv(
        scenario_dir / "scalarization_weights.csv",
        index=False,
    )

    fixed_results = []
    fixed_paths = {}
    fixed_frame = pd.DataFrame()
    fixed_rows: list[dict[str, Any]] = []
    if include_fixed_rotations:
        fixed_results = _fixed_rotation_evaluations(mdp, fixed_rotations, objectives)
        if policy_recorder is not None:
            fixed_paths = _record_fixed_rotations(
                policy_recorder, mdp, scenario_config, fixed_rotations,
                fixed_results, scenario.scenario_id,
            )
        fixed_frame = objective_totals_frame(fixed_results)
        fixed_frame.insert(0, "scenario_id", scenario.scenario_id)
        fixed_frame.insert(1, "display_name", scenario.display_name)
        fixed_frame.to_csv(scenario_dir / "fixed_rotation_evaluations.csv", index=False)
        fixed_rows = fixed_frame.to_dict(orient="records")

    if calculate_risk:
        evaluated_policies = [
            (point.solver_result.policy, point.evaluation_result, trial_paths.get(point.trial))
            for point in points
        ]
        if include_fixed_rotations:
            evaluated_policies.extend(
                (FixedRotationPolicy(break_years=break_years), result, fixed_paths.get(result.policy_name))
                for break_years, result in zip(fixed_rotations, fixed_results, strict=True)
            )
        statistics = []
        for policy, result, path in evaluated_policies:
            moments = exact_policy_objective_summary(mdp, policy, result, objective_pair)
            statistics.extend(moments)
            if policy_recorder is not None and path is not None:
                policy_recorder.add_risk(path, moments)
        pd.DataFrame(statistics).to_csv(
            scenario_dir / "policy_evaluation_exact_risk.csv", index=False
        )

    simulation_summary_rows: list[dict[str, Any]] = []
    if simulate:
        simulation_policy_specs = [
            (
                point.policy_name,
                "optimized",
                point.solver_result.policy,
            )
            for point in points
        ]
        if include_fixed_rotations:
            simulation_policy_specs.extend(
                (
                    f"fixed_rotation_{break_years}_break_years",
                    "fixed_rotation",
                    FixedRotationPolicy(break_years=break_years),
                )
                for break_years in fixed_rotations
            )
        simulation_results = _simulate_policy_results(
            mdp=mdp,
            policies=simulation_policy_specs,
            objective_names=objectives,
            n_replications=n_replications,
            random_seed=random_seed,
        )
        objective_totals_frame(simulation_results).to_csv(
            scenario_dir / "policy_evaluation_simulation.csv",
            index=False,
        )
        simulation_summary_rows = _with_scenario_columns(
            simulation_objective_summary(simulation_results, objective_names=objectives),
            scenario,
        )
        pd.DataFrame(simulation_summary_rows).to_csv(
            scenario_dir / "policy_evaluation_simulation_summary.csv",
            index=False,
        )

    plot_frame = _pareto_plot_frame(
        scenario=scenario,
        pareto_frame=pareto_frame,
        fixed_frame=fixed_frame,
        objective_pair=objective_pair,
    )
    plot_frame.to_csv(scenario_dir / "pareto_plot_data.csv", index=False)
    plot_pareto_pairs(
        pareto_frame,
        objectives,
        objective_directions,
        plots_dir,
        objective_pairs=[objective_pair],
        configured_rotations=fixed_frame if not fixed_frame.empty else None,
    )
    _write_yaml(scenario_dir / "scenario_config_used.yaml", scenario_config)
    _write_json(scenario_dir / "scenario_metadata.json", _scenario_metadata(scenario))
    metadata = {
        "scenario_id": scenario.scenario_id,
        "display_name": scenario.display_name,
        "output_directory": str(scenario_dir),
        "objective_pair": list(objective_pair),
        "epsilon": epsilon,
        "max_iterations": max_iterations,
        "num_pareto_points": len(pareto_frame),
        "fixed_rotation_break_years": list(fixed_rotations)
        if include_fixed_rotations
        else [],
        "simulation_requested": simulate,
        "random_seed": random_seed if simulate else None,
        "n_replications": n_replications if simulate else None,
    }
    _write_json(scenario_dir / "metadata.json", metadata)
    pareto_rows = pareto_frame.to_dict(orient="records")
    return {
        "pareto_rows": pareto_rows,
        "fixed_rows": fixed_rows,
        "plot_rows": plot_frame.to_dict(orient="records"),
        "simulation_summary_rows": simulation_summary_rows,
        "metadata": metadata,
    }


def _fixed_rotation_evaluations(
    mdp: Any,
    fixed_rotations: tuple[int, ...],
    objective_names: list[str],
) -> list[PolicyEvaluationResult]:
    return [
        evaluate_policy_exact(
            mdp,
            FixedRotationPolicy(break_years=break_years),
            policy_name=f"fixed_rotation_{break_years}_break_years",
            policy_type="fixed_rotation",
            objective_names=objective_names,
        )
        for break_years in fixed_rotations
    ]


def _record_fixed_rotations(
    recorder: PolicyRecorder,
    mdp: Any,
    config: dict[str, Any],
    rotations: tuple[int, ...],
    results: list[PolicyEvaluationResult],
    scenario: str,
) -> dict[str, Path]:
    return {
        result.policy_name: recorder.record(
            mdp, config, FixedRotationPolicy(break_years=break_years), result,
            role="fixed_rotation_benchmark", scenario=scenario, break_years=break_years,
            potato_crop="P", wheat_crop="W", start_with="P",
        )
        for break_years, result in zip(rotations, results, strict=True)
    }


def _simulate_policy_results(
    *,
    mdp: Any,
    policies: list[tuple[str, str, Any]],
    objective_names: list[str],
    n_replications: int,
    random_seed: int,
) -> list[PolicyEvaluationResult]:
    results: list[PolicyEvaluationResult] = []
    for index, (policy_name, policy_type, policy) in enumerate(policies):
        results.append(
            evaluate_policy_simulation(
                mdp,
                policy,
                policy_name=policy_name,
                policy_type=policy_type,
                num_replications=n_replications,
                seed=random_seed + index,
                objective_names=objective_names,
            )
        )
    return results


def _with_scenario_columns(
    frame: pd.DataFrame,
    scenario: SensitivityScenario,
) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    with_scenario = frame.copy()
    with_scenario.insert(0, "scenario_id", scenario.scenario_id)
    with_scenario.insert(1, "display_name", scenario.display_name)
    return with_scenario.to_dict(orient="records")


def _pareto_plot_frame(
    *,
    scenario: SensitivityScenario,
    pareto_frame: pd.DataFrame,
    fixed_frame: pd.DataFrame,
    objective_pair: tuple[str, str],
) -> pd.DataFrame:
    frames = [pareto_frame]
    if not fixed_frame.empty:
        frames.append(fixed_frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    x_objective, y_objective = objective_pair
    rows: list[dict[str, Any]] = []
    for _, row in combined.iterrows():
        policy_id = str(row.get("policy_name", ""))
        output_row = {
            "scenario_id": scenario.scenario_id,
            "display_name": scenario.display_name,
            "policy_id": policy_id,
            "policy_name": policy_id,
            "policy_type": row.get("policy_type"),
            "objective_x": x_objective,
            "objective_y": y_objective,
            "x_value": row.get(x_objective),
            "y_value": row.get(y_objective),
        }
        rows.append(output_row)
    return pd.DataFrame(rows)


def _evaluation_rows(
    scenario: SensitivityScenario,
    results: list[PolicyEvaluationResult],
    *,
    baseline_totals: dict[str, float] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        row: dict[str, Any] = {
            "scenario_id": scenario.scenario_id,
            "display_name": scenario.display_name,
            "policy_name": result.policy_name,
            "policy_type": result.policy_type,
        }
        for objective_name, value in result.objective_totals.items():
            row[objective_name] = value
            if baseline_totals and objective_name in baseline_totals:
                row[f"{objective_name}_percent_change_from_baseline"] = _percent_change(
                    value,
                    baseline_totals[objective_name],
                )
        rows.append(row)
    return rows


def _select_scenarios(
    catalog: ScenarioCatalog,
    scenario_ids: list[str] | None,
    run_all: bool,
) -> list[SensitivityScenario]:
    if run_all:
        return list(catalog.scenarios)
    if not scenario_ids:
        raise ValueError("Specify --scenario or --all.")
    scenarios = []
    known = catalog.by_id
    for scenario_id in scenario_ids:
        if scenario_id not in known:
            available = ", ".join(sorted(known))
            raise ValueError(
                f"Unknown scenario {scenario_id!r}. Available: {available}."
            )
        scenarios.append(known[scenario_id])
    return scenarios


def _scenario_from_row(row: dict[str, Any]) -> SensitivityScenario:
    scenario_id = str(row["scenario_id"])
    return SensitivityScenario(
        scenario_id=scenario_id,
        display_name=str(row.get("display_name", scenario_id)),
        description=str(row.get("description", "")),
        parameter_overrides=copy.deepcopy(dict(row.get("parameter_overrides", {}))),
        tags=tuple(str(tag) for tag in row.get("tags", ())),
    )


def _baseline_scenario() -> SensitivityScenario:
    return SensitivityScenario(
        scenario_id="baseline",
        display_name="Baseline",
        description=(
            "Current baseline model configuration without sensitivity overrides."
        ),
        parameter_overrides={},
        tags=("baseline",),
    )


def _normalized_scalarization(
    scalarization: WeightedSumScalarization,
) -> WeightedSumScalarization:
    return WeightedSumScalarization(
        name=scalarization.name,
        weights={
            _objective_name(name): float(weight)
            for name, weight in scalarization.weights.items()
        },
        component_discounts={
            _objective_name(name): float(discount)
            for name, discount in scalarization.component_discounts.items()
        },
    )


def _default_scalarization() -> WeightedSumScalarization:
    return WeightedSumScalarization(
        name="gross_margin_only",
        weights={"gross_margin": 1.0},
    )


def _evaluation_objectives(weights: dict[str, Any]) -> list[str]:
    requested = [_objective_name(name) for name in weights]
    return list(dict.fromkeys([*requested, *DEFAULT_EVALUATION_OBJECTIVES]))


def _objective_name(name: str) -> str:
    return OBJECTIVE_ALIASES.get(str(name), str(name))


def _scalarization_metadata(scalarization: WeightedSumScalarization) -> dict[str, Any]:
    return {
        "name": scalarization.name,
        "weights": dict(scalarization.weights),
        "component_discounts": dict(scalarization.component_discounts),
    }


def _scenario_metadata(scenario: SensitivityScenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "display_name": scenario.display_name,
        "description": scenario.description,
        "tags": list(scenario.tags),
        "parameter_overrides": copy.deepcopy(scenario.parameter_overrides),
    }


def _attach_point_metadata(
    pareto_points: pd.DataFrame,
    points: list[DichotomicParetoPoint],
) -> pd.DataFrame:
    frame = pareto_points.copy()
    metadata = {
        point.policy_name: {
            "lambda_weight": point.lambda_weight,
            "oriented_value_1": point.oriented_value_pair[0],
            "oriented_value_2": point.oriented_value_pair[1],
        }
        for point in points
    }
    for column in ("lambda_weight", "oriented_value_1", "oriented_value_2"):
        frame[column] = frame["policy_name"].map(
            {name: values[column] for name, values in metadata.items()}
        )
    return frame


def _scalarization_weights_frame(
    scalarizations: list[WeightedSumScalarization],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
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


def _deep_merge(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _small_test_config(config: dict[str, Any]) -> dict[str, Any]:
    small_config = copy.deepcopy(config)
    small_config["horizon"] = min(int(small_config.get("horizon", 2)), 2)
    return small_config


def _percent_change(value: float, baseline: float) -> float:
    if baseline == 0.0:
        return 0.0
    return (float(value) - float(baseline)) / abs(float(baseline)) * 100.0


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    serializable = {
        key: value for key, value in data.items() if not key.startswith("_")
    }
    path.write_text(
        yaml.safe_dump(serializable, sort_keys=True),
        encoding="utf-8",
    )


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
