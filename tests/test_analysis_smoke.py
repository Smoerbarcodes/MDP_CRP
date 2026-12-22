"""Smoke tests for separated model/solve/evaluate/compare/Pareto workflows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from mdp_project.analysis.sensitivity_workflow import (
    load_scenario_catalog,
    run_sensitivity_analysis,
)
from mdp_project.config.model_config import build_mdp_from_model_config
from mdp_project.config.workflows import (
    pareto_scalarizations_from_config,
    validate_policy_config,
)
from mdp_project.scripts.approximate_pareto_frontier import run_pareto_frontier
from mdp_project.scripts.compare_policies import compare_policies
from mdp_project.scripts.evaluate_policy import evaluate_configured_policy
from mdp_project.scripts.solve_policy import solve_and_save_policy
from mdp_project.solvers.backward_induction import BackwardInductionSolver


def test_separated_policy_workflows_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "analysis-smoke"
    base_dir.mkdir(parents=True, exist_ok=True)
    model_config_path = base_dir / "model.yaml"
    model_config_path.write_text(yaml.safe_dump(_model_config()), encoding="utf-8")

    mdp = build_mdp_from_model_config(model_config_path)
    assert mdp.horizon == 2
    assert mdp.parameters.structural.num_fields == 1
    assert mdp.parameters.structural.z_levels == (0, 1, 2, 3)
    assert mdp.parameters.structural.gamma_thresholds == (0.75, 1.50, 2.25)

    solve_config_path = base_dir / "solve.yaml"
    solve_config_path.write_text(
        yaml.safe_dump(_solve_config(base_dir, model_config_path.resolve())),
        encoding="utf-8",
    )
    solve_summary = solve_and_save_policy(solve_config_path)
    artifact_dir = Path(solve_summary["artifact_dir"])
    assert (artifact_dir / "policy.pkl").exists()
    assert (artifact_dir / "metadata.json").exists()

    def fail_solve(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("Evaluation/comparison workflows must not solve.")

    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.setattr(BackwardInductionSolver, "solve", fail_solve)

        evaluate_saved_config_path = base_dir / "evaluate_saved.yaml"
        evaluate_saved_config_path.write_text(
            yaml.safe_dump(
                _evaluate_saved_config(
                    base_dir,
                    model_config_path.resolve(),
                    artifact_dir,
                )
            ),
            encoding="utf-8",
        )
        saved_metadata = evaluate_configured_policy(evaluate_saved_config_path)
        saved_dir = Path(saved_metadata["output_directory"])
        assert (saved_dir / "objective_evaluation.csv").exists()
        assert (saved_dir / "heatmaps").exists()

        evaluate_fixed_config_path = base_dir / "evaluate_fixed.yaml"
        evaluate_fixed_config_path.write_text(
            yaml.safe_dump(
                _evaluate_fixed_config(base_dir, model_config_path.resolve())
            ),
            encoding="utf-8",
        )
        fixed_metadata = evaluate_configured_policy(evaluate_fixed_config_path)
        fixed_dir = Path(fixed_metadata["output_directory"])
        assert (fixed_dir / "objective_evaluation.csv").exists()
        assert not pd.read_csv(fixed_dir / "risk_summary.csv").empty

        compare_config_path = base_dir / "compare.yaml"
        compare_config_path.write_text(
            yaml.safe_dump(
                _compare_config(base_dir, model_config_path.resolve(), artifact_dir)
            ),
            encoding="utf-8",
        )
        compare_metadata = compare_policies(compare_config_path)
        compare_dir = Path(compare_metadata["output_directory"])
        assert (compare_dir / "policy_comparison.csv").exists()
        comparison = pd.read_csv(compare_dir / "policy_comparison.csv")
        assert comparison["policy_hash"].str.len().eq(64).all()
        assert comparison["reachable_policy_hash"].str.len().eq(64).all()
        pairs = pd.read_csv(compare_dir / "policy_equivalence.csv")
        assert len(pairs) == len(comparison) * (len(comparison) - 1) // 2
        assert pairs["same_context"].all()
        assert saved_metadata["policy_hash"] == comparison.iloc[0]["policy_hash"]
        assert (compare_dir / "objective_totals.csv").exists()

    pareto_config_path = base_dir / "pareto.yaml"
    pareto_config_path.write_text(
        yaml.safe_dump(_pareto_config(base_dir, model_config_path.resolve())),
        encoding="utf-8",
    )
    pareto_metadata = run_pareto_frontier(pareto_config_path)
    pareto_dir = Path(pareto_metadata["output_directory"])
    assert (pareto_dir / "pareto_points.csv").exists()
    assert (pareto_dir / "solved_policies" / "profit_only" / "policy.pkl").exists()
    assert (
        pareto_dir / "solved_policies" / "environmental_input_only" / "policy.pkl"
    ).exists()
    pareto_metadata_file = yaml.safe_load((pareto_dir / "metadata.json").read_text())
    assert pareto_metadata_file["search_objective_pair"] == [
        "gross_margin",
        "environmental_input",
    ]
    pareto_points = pd.read_csv(pareto_dir / "pareto_points.csv")
    assert pareto_points["oriented_value_1"].is_monotonic_increasing
    assert not pareto_points.duplicated(
        subset=["oriented_value_1", "oriented_value_2"]
    ).any()


def test_pareto_validation_catches_weight_length_mismatch() -> None:
    with pytest.raises(ValueError, match="weight length"):
        pareto_scalarizations_from_config(
            {
                "scalarizations": {
                    "mode": "explicit",
                    "objective_names": ["gross_margin", "environmental_input"],
                    "weights": [[1.0]],
                }
            }
        )


def test_policy_validation_catches_unknown_policy_type() -> None:
    with pytest.raises(ValueError, match="Unknown policy type"):
        validate_policy_config({"type": "mystery_policy"})


def test_sensitivity_catalog_contains_standalone_scenarios() -> None:
    catalog = load_scenario_catalog()
    scenario_ids = {scenario.scenario_id for scenario in catalog.scenarios}

    assert "baseline" in scenario_ids
    assert "more_critical_disease" in scenario_ids
    assert "more_persistent_disease" in scenario_ids
    assert "potato_more_profitable" in scenario_ids
    assert not any("__" in scenario_id for scenario_id in scenario_ids)


def test_sensitivity_scalarization_smoke(tmp_path: Path) -> None:
    metadata = run_sensitivity_analysis(
        scenario_ids=["baseline"],
        mode="scalarization",
        output_dir=tmp_path / "sensitivity",
        include_fixed_rotations=True,
        fixed_rotations=(2,),
        small_test=True,
    )
    run_dir = tmp_path / "sensitivity" / "baseline" / "scalarization"
    aggregate_dir = tmp_path / "sensitivity" / "_aggregate" / "scalarization"

    assert metadata["modes"]["scalarization"]["baseline_reference"]["gross_margin"]
    assert (run_dir / "scenario_config_used.yaml").exists()
    assert (run_dir / "policy_evaluations.csv").exists()
    assert (run_dir / "solved_policies" / "gross_margin_only" / "policy.pkl").exists()
    assert (aggregate_dir / "summary_table.tex").exists()
    table_text = (aggregate_dir / "summary_table.tex").read_text(encoding="utf-8")
    assert r"\begin{tabularx}" in table_text
    assert "Baseline" in table_text
    assert "Gross-margin (change from baseline)" in table_text
    results = pd.read_csv(run_dir / "summary.csv")
    assert set(results["policy_type"]) == {"optimized", "fixed_rotation"}


def _model_config() -> dict:
    return {
        "project": {"name": "analysis_smoke_model"},
        "model_name": "crop_rotation_mdp",
        "horizon": 2,
        "discount_factor": 1.0,
        "seed": 123,
        "available_objectives": _objectives(),
        "default_evaluation_objectives": _objectives(),
        "crops": {"potato": "P", "wheat": "W"},
        "model": {
            "num_fields": 1,
            "z_levels": [0, 1, 2, 3],
            "gamma_thresholds": [0.75, 1.50, 2.25],
            "z_bar": 0,
            "initial_state": [[0, 0]],
        },
    }


def _objectives() -> list[str]:
    return [
        "gross_margin",
        "environmental_input",
        "high_pressure_count",
        "nitrogen",
        "fungicide",
    ]


def _solve_config(base_dir: Path, model_config_path: Path) -> dict:
    return {
        "model_config_path": str(model_config_path),
        "solve": {
            "solver_name": "backward_induction",
            "output_dir": str(base_dir / "solved_policies"),
            "policy_run_name": "profit_only",
            "save_value_function": True,
            "save_q_values": False,
            "scalarization": {
                "type": "weighted_sum",
                "name": "profit_only",
                "objectives": ["gross_margin"],
                "weights": [1.0],
            },
        },
    }


def _evaluate_saved_config(
    base_dir: Path,
    model_config_path: Path,
    artifact_dir: Path,
) -> dict:
    return {
        "model_config_path": str(model_config_path),
        "evaluate": {
            "evaluation_run_name": "saved_policy_eval",
            "output_dir": str(base_dir / "evaluations"),
            "evaluation_objectives": _objectives(),
            "policy": {
                "name": "profit_only",
                "type": "saved_artifact",
                "path": str(artifact_dir),
            },
            "evaluation": {"method": "exact"},
            "heatmaps": {
                "enabled": True,
                "time_steps": [0],
                "selected_fields": [0],
                "x_dimension": "z",
                "y_dimension": "q",
                "fixed_values": {},
            },
            "diagnostics": {
                "enabled": True,
                "time_steps": [0],
                "selected_field": 0,
                "components": ["z"],
            },
        },
    }


def _evaluate_fixed_config(base_dir: Path, model_config_path: Path) -> dict:
    return {
        "model_config_path": str(model_config_path),
        "evaluate": {
            "evaluation_run_name": "fixed_policy_eval",
            "output_dir": str(base_dir / "evaluations"),
            "evaluation_objectives": _objectives(),
            "policy": {
                "name": "fixed_rotation_break_1",
                "type": "fixed_rotation",
                "potato_crop": "P",
                "wheat_crop": "W",
                "break_years": 1,
            },
            "evaluation": {"method": "simulation", "random_seed": 123},
            "heatmaps": {"enabled": False},
            "diagnostics": {"enabled": False},
        },
    }


def _compare_config(
    base_dir: Path,
    model_config_path: Path,
    artifact_dir: Path,
) -> dict:
    return {
        "model_config_path": str(model_config_path),
        "compare": {
            "comparison_run_name": "policy_compare",
            "output_dir": str(base_dir / "comparisons"),
            "evaluation_objectives": _objectives(),
            "evaluation": {"method": "exact"},
            "policies": [
                {
                    "name": "profit_only",
                    "type": "saved_artifact",
                    "path": str(artifact_dir),
                },
                {
                    "name": "fixed_rotation_break_1",
                    "type": "fixed_rotation",
                    "potato_crop": "P",
                    "wheat_crop": "W",
                    "break_years": 1,
                },
            ],
        },
    }


def _pareto_config(base_dir: Path, model_config_path: Path) -> dict:
    return {
        "model_config_path": str(model_config_path),
        "pareto": {
            "pareto_run_name": "smoke_pareto",
            "output_dir": str(base_dir / "pareto"),
            "solver_name": "backward_induction",
            "save_policy_artifacts": True,
            "save_value_function": True,
            "scalarizations": {
                "mode": "explicit",
                "objective_names": [
                    "gross_margin",
                    "environmental_input",
                    "high_pressure_count",
                ],
                "weights": [
                    {"name": "profit_only", "values": [1.0, 0.0, 0.0]},
                    {"name": "balanced", "values": [1.0, -1.0, -1.0]},
                ],
            },
            "evaluation_objectives": [
                "gross_margin",
                "environmental_input",
                "high_pressure_count",
            ],
            "objective_directions": {
                "gross_margin": "maximize",
                "environmental_input": "minimize",
                "high_pressure_count": "minimize",
            },
            "pareto_plots": {
                "objective_pairs": [
                    ["gross_margin", "environmental_input"],
                    ["gross_margin", "high_pressure_count"],
                ]
            },
        },
    }
