"""Scriptable experiment runner scaffold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.simulation.evaluate_policy import (
    PolicyEvaluationSummary,
    evaluate_policy,
)
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.base_solver import SolverResult
from mdp_project.utils.config import ConfigDict, load_config_with_base
from mdp_project.utils.logging_utils import setup_logger
from mdp_project.utils.random_seeds import set_random_seed


def build_mdp(config: ConfigDict) -> CropRotationMDP:
    """Build the crop-rotation MDP scaffold from configuration."""
    mdp_config = config.get("mdp", {})
    model_config = config.get("model", {})

    initial_state = CropRotationState(
        period=0,
        last_crop=model_config.get("initial_last_crop"),
        disease_pressure=float(model_config.get("initial_disease_pressure", 0.0)),
        soil_health_index=float(model_config.get("initial_soil_health_index", 0.0)),
    )

    return CropRotationMDP(
        horizon=int(mdp_config.get("horizon", 1)),
        discount_factor=float(mdp_config.get("discount_factor", 1.0)),
        crops=tuple(model_config.get("crops", ("placeholder_crop",))),
        initial_state=initial_state,
    )


def build_solver(config: ConfigDict) -> BackwardInductionSolver:
    """Build a solver from configuration."""
    solver_config = config.get("solver", {})
    solver_name = solver_config.get("name", "backward_induction")
    if solver_name != "backward_induction":
        raise NotImplementedError(
            f"Solver {solver_name!r} is not implemented in the first milestone."
        )
    return BackwardInductionSolver()


def run_experiment(
    config_path: str | Path,
    base_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the milestone-one experiment workflow.

    The workflow exercises configuration, model construction, solving, and
    simulation without claiming a real scientific crop-rotation model.
    """
    config = load_config_with_base(config_path, base_config_path)
    runtime_config = config.get("runtime", {})
    simulation_config = config.get("simulation", {})

    logger = setup_logger(level=runtime_config.get("log_level", "INFO"))
    seed = int(runtime_config.get("random_seed", 123))
    set_random_seed(seed)

    logger.info("Building MDP scaffold.")
    mdp = build_mdp(config)
    solver = build_solver(config)

    logger.info("Solving MDP scaffold.")
    solver_result: SolverResult = solver.solve(mdp)

    num_rollouts = int(simulation_config.get("num_rollouts", 1))
    logger.info("Evaluating policy with %s rollout(s).", num_rollouts)
    evaluation: PolicyEvaluationSummary = evaluate_policy(
        mdp=mdp,
        policy=solver_result.policy,
        num_rollouts=num_rollouts,
        seed=seed,
    )

    summary = {
        "objective_value": solver_result.objective_value,
        "mean_total_reward": evaluation.mean_total_reward,
        "std_total_reward": evaluation.std_total_reward,
        "num_states": solver_result.metadata.get("num_states"),
        "runtime_seconds": solver_result.runtime_seconds,
    }
    logger.info("Experiment summary: %s", summary)
    return summary


def main() -> None:
    """Run the default experiment configuration."""
    project_root = Path(__file__).resolve().parents[3]
    run_experiment(
        config_path=project_root / "configs" / "experiment_01.yaml",
        base_config_path=project_root / "configs" / "base.yaml",
    )


if __name__ == "__main__":
    main()
