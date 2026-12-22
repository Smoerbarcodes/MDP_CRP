"""Solve one scalarized MDP and save the optimal policy artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdp_project.analysis.paper_policy_artifacts import (
    OBJECTIVES,
    PolicyRecorder,
    policy_metadata,
)
from mdp_project.analysis.policy_evaluation import evaluate_policy_exact
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import (
    CONFIG_ROOT,
    GENERATED_POLICIES,
    load_config_resolving_base,
    require_model_config_path,
    resolve_path,
    run_directory,
    scalarization_from_section,
    workflow_section,
)
from mdp_project.io.policy_io import save_policy_artifact
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.complete_policy import CompletePolicyView


def solve_and_save_policy(
    config_path: str | Path, *, output_dir: str | Path | None = None,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Build the configured MDP, solve one scalarization, and save the policy."""
    config_path = Path(config_path)
    solve_workflow_config = load_config_resolving_base(config_path)
    solve_config = workflow_section(solve_workflow_config, "solve")
    model_config_path = require_model_config_path(solve_workflow_config)
    model_config = load_model_config(
        resolve_path(model_config_path, config_path.parent)
    )

    if solve_config.get("solver_name", "backward_induction") != "backward_induction":
        raise ValueError("Only backward_induction solver is currently supported.")
    mdp = build_mdp(model_config)
    scalarization = scalarization_from_section(solve_config)
    objective_names = list(solve_config["scalarization"]["objectives"])
    scalarized_mdp = CompletePolicyView(mdp=mdp, scalarization=scalarization)

    result = BackwardInductionSolver().solve(scalarized_mdp)
    save_value_function = bool(solve_config.get("save_value_function", True))
    run_name = str(solve_config.get("policy_run_name", scalarization.name))
    if policy_recorder is not None:
        evaluation = evaluate_policy_exact(
            mdp, result.policy, run_name, "optimized", objective_names=list(OBJECTIVES)
        )
        artifact_dir = policy_recorder.record(
            mdp, model_config, result.policy, evaluation, scalarization=scalarization,
            role="gross_margin_optimum", scenario="baseline",
            objective_value=result.objective_value,
            value_function=result.value_function if save_value_function else None,
        )
        return _solve_summary(artifact_dir, scalarization, objective_names, result)
    save_q_values = bool(solve_config.get("save_q_values", False))
    q_values = (
        _compute_q_values(mdp, result.value_function, scalarization)
        if save_q_values
        else None
    )

    output_dir = output_dir or solve_config.get("output_dir", GENERATED_POLICIES)
    artifact_dir = run_directory(output_dir, run_name)
    identity, _ = policy_metadata(mdp, model_config, result.policy, solved=True)
    save_policy_artifact(
        identity=identity,
        artifact_dir=artifact_dir,
        policy=result.policy,
        scalarization=scalarization,
        objective_names=objective_names,
        horizon=mdp.horizon,
        model_name=str(model_config.get("model_name", "unknown")),
        config=model_config,
        run_name=run_name,
        model_config_path=str(model_config.get("_model_config_path")),
        model_config_sha256=str(model_config.get("_model_config_sha256")),
        model_implementation_sha256=str(
            model_config.get("_model_implementation_sha256")
        ),
        solve_config_snapshot=solve_workflow_config,
        solver_metadata=dict(result.metadata),
        objective_value=result.objective_value,
        value_function=result.value_function if save_value_function else None,
        q_values=q_values,
    )
    return _solve_summary(artifact_dir, scalarization, objective_names, result)


def _solve_summary(artifact_dir, scalarization, objective_names, result) -> dict[str, Any]:
    return {
        "artifact_dir": str(artifact_dir),
        "scalarization": scalarization.name,
        "weights": dict(scalarization.weights),
        "objective_names": objective_names,
        "objective_value": result.objective_value,
        "solver_metadata": dict(result.metadata),
    }


def _compute_q_values(
    mdp: Any,
    value_function: dict[tuple[int, Any], float],
    scalarization: Any,
) -> dict[tuple[int, Any, Any], float]:
    q_values: dict[tuple[int, Any, Any], float] = {}
    states = tuple(state for time, state in value_function if time == 0)
    objective_vector = getattr(mdp, "objective_vector", None)
    for time in mdp.stages():
        for state in states:
            for action in mdp.actions(state, time):
                expected_value = 0.0
                for next_state, probability in mdp.transition_probabilities(
                    state, action, time
                ):
                    if callable(objective_vector):
                        objectives = objective_vector(
                            state, action, next_state, time
                        ).as_dict()
                        reward = scalarization.scalarize(objectives, time)
                    else:
                        reward = mdp.reward(state, action, next_state, time)
                    expected_value += probability * (
                        reward + value_function.get((time + 1, next_state), 0.0)
                    )
                q_values[(time, state, action)] = expected_value
    return q_values


def main() -> None:
    """Run the single-scalarization command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=CONFIG_ROOT / "solve.yaml",
        help="Path to solve-policy YAML configuration.",
    )
    args = parser.parse_args()
    summary = solve_and_save_policy(args.config, output_dir=GENERATED_POLICIES)
    print(f"Policy saved to {summary['artifact_dir']}")
    print(f"Scalarization: {summary['scalarization']} {summary['weights']}")
    print(f"Initial scalarized value: {summary['objective_value']:.8g}")


if __name__ == "__main__":
    main()
