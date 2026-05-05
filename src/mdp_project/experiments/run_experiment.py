"""Config-driven experiment runner for the MDP research package."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import (
    baseline_crop_rotation_parameters,
    with_initial_state,
)
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.simulation.evaluate_policy import (
    PolicyEvaluationSummary,
    evaluate_policy,
)
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.base_solver import SolverResult
from mdp_project.solvers.multiobjective_backward_induction import (
    MultiObjectiveBackwardInductionSolver,
    MultiObjectiveSolverResult,
    WeightedSumScalarization,
)
from mdp_project.utils.config import ConfigDict, load_config_with_base
from mdp_project.utils.logging_utils import setup_logger
from mdp_project.utils.random_seeds import set_random_seed
from mdp_project.utils.validation import validate_crop_rotation_parameters


def _config_value(config: ConfigDict, key: str, section: str, default: Any) -> Any:
    """Read a value with support for flat and nested config files."""
    if key in config:
        return config[key]
    return config.get(section, {}).get(key, default)


def build_mdp(config: ConfigDict) -> FiniteHorizonMDP[Any, Any]:
    """Build the requested MDP from configuration."""
    model_name = str(config.get("model_name", "toy_mdp"))
    horizon = int(_config_value(config, "horizon", "mdp", 2))
    discount_factor = float(_config_value(config, "discount_factor", "mdp", 1.0))

    if model_name == "toy_mdp":
        return ToyMDP(horizon=horizon, discount_factor=discount_factor)

    if model_name != "crop_rotation_mdp":
        raise NotImplementedError(f"Model {model_name!r} is not implemented.")

    model_config = dict(config.get("model", {}))
    transition_config = dict(config.get("transition", {}))
    reward_config = dict(config.get("reward", {}))

    parameters = baseline_crop_rotation_parameters(
        num_fields=int(model_config.get("num_fields", 4)),
        alpha_z=float(
            transition_config.get("alpha_z", model_config.get("alpha_z", 0.65))
        ),
        eta_z=float(
            transition_config.get("eta_z", model_config.get("eta_z", 2.0))
        ),
        z_bar=int(model_config.get("z_bar", transition_config.get("z_bar", 0))),
        delta_1=float(transition_config.get("delta_1", 0.25)),
        delta_2=float(transition_config.get("delta_2", 1.0)),
        combine_environmental_inputs=bool(
            reward_config.get("combine_environmental_inputs", True)
        ),
    )

    initial_state_config = model_config.get("initial_state")
    if initial_state_config is not None:
        initial_state = CropRotationState.from_tuples(
            tuple(tuple(local_state) for local_state in initial_state_config)
        )
        parameters = with_initial_state(parameters, initial_state)

    validate_crop_rotation_parameters(parameters)
    return CropRotationMDP(
        horizon=horizon,
        discount_factor=discount_factor,
        parameters=parameters,
    )


def build_solver(config: ConfigDict) -> BackwardInductionSolver:
    """Build a scalar solver from configuration."""
    solver_name = str(config.get("solver_name", ""))
    if not solver_name:
        solver_name = str(config.get("solver", {}).get("name", "backward_induction"))
    if solver_name != "backward_induction":
        raise NotImplementedError(f"Solver {solver_name!r} is not implemented.")
    return BackwardInductionSolver()


def build_scalarizations(config: ConfigDict) -> tuple[WeightedSumScalarization, ...]:
    """Build weighted-sum scalarization specs from configuration."""
    scalarization_configs = config.get("scalarizations", ())
    if not scalarization_configs:
        return ()

    scalarizations: list[WeightedSumScalarization] = []
    for scalarization_config in scalarization_configs:
        scalarizations.append(
            WeightedSumScalarization(
                name=str(scalarization_config["name"]),
                weights=dict(scalarization_config["weights"]),
                component_discounts=dict(
                    scalarization_config.get("component_discounts", {})
                ),
            )
        )
    return tuple(scalarizations)


def run_experiment(
    config_path: str | Path,
    base_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the configured experiment workflow."""
    config = load_config_with_base(config_path, base_config_path)
    runtime_config = config.get("runtime", {})

    logger = setup_logger(level=runtime_config.get("log_level", "INFO"))
    seed = int(config.get("seed", runtime_config.get("random_seed", 123)))
    set_random_seed(seed)

    logger.info("Building MDP.")
    mdp = build_mdp(config)
    scalarizations = build_scalarizations(config)

    if scalarizations:
        logger.info("Solving MDP for %s scalarization(s).", len(scalarizations))
        multi_result = MultiObjectiveBackwardInductionSolver(scalarizations).solve(mdp)
        summary = _summarize_multiobjective_run(config, mdp, multi_result, seed)
    else:
        logger.info("Solving finite-horizon MDP by backward induction.")
        solver_result = build_solver(config).solve(mdp)
        summary = _summarize_scalar_run(config, mdp, solver_result, seed)

    logger.info("Experiment summary: %s", summary)
    return summary


def _summarize_scalar_run(
    config: ConfigDict,
    mdp: FiniteHorizonMDP[Any, Any],
    solver_result: SolverResult,
    seed: int,
) -> dict[str, Any]:
    num_rollouts = int(
        config.get("n_simulations", config.get("simulation", {}).get("num_rollouts", 1))
    )
    evaluation: PolicyEvaluationSummary = evaluate_policy(
        mdp=mdp,
        policy=solver_result.policy,
        num_rollouts=num_rollouts,
        seed=seed,
    )
    initial_state = mdp.initial_state()
    initial_action = solver_result.policy.action(
        initial_state,
        0,
        mdp.actions(initial_state, 0),
    )
    return {
        "model_name": config.get("model_name", "toy_mdp"),
        "solver_name": "backward_induction",
        "objective_value": solver_result.objective_value,
        "mean_total_reward": evaluation.mean_total_reward,
        "std_total_reward": evaluation.std_total_reward,
        "num_states": solver_result.metadata.get("num_states"),
        "horizon": getattr(mdp, "horizon", None),
        "initial_action": repr(initial_action),
        "n_simulations": num_rollouts,
        "runtime_seconds": solver_result.runtime_seconds,
    }


def _summarize_multiobjective_run(
    config: ConfigDict,
    mdp: FiniteHorizonMDP[Any, Any],
    multi_result: MultiObjectiveSolverResult,
    seed: int,
) -> dict[str, Any]:
    del seed
    initial_state = mdp.initial_state()
    scalarization_summaries: dict[str, dict[str, Any]] = {}
    for name, result in multi_result.results.items():
        initial_action = result.policy.action(
            initial_state,
            0,
            mdp.actions(initial_state, 0),
        )
        scalarization_summaries[name] = {
            "objective_value": result.objective_value,
            "initial_action": repr(initial_action),
            "runtime_seconds": result.runtime_seconds,
            "num_states": result.metadata.get("num_states"),
            "weights": result.metadata.get("weights"),
        }
    return {
        "model_name": config.get("model_name", "toy_mdp"),
        "solver_name": "multiobjective_backward_induction",
        "horizon": getattr(mdp, "horizon", None),
        "num_scalarizations": len(multi_result.results),
        "scalarizations": scalarization_summaries,
    }


def main() -> None:
    """Run the default experiment configuration."""
    project_root = Path(__file__).resolve().parents[3]
    run_experiment(
        config_path=project_root / "configs" / "experiment_01.yaml",
        base_config_path=project_root / "configs" / "base.yaml",
    )


if __name__ == "__main__":
    main()
