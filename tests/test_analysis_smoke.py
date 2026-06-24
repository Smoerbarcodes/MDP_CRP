"""Smoke tests for separated model/solve/evaluate/compare/Pareto workflows."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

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
    assert (pareto_dir / "solved_policies" / "balanced" / "policy.pkl").exists()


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
            "evaluation": {"method": "exact"},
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
