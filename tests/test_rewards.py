"""Tests for rollout and policy evaluation on the toy MDP."""

from __future__ import annotations

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_params import baseline_crop_rotation_parameters
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.rewards.reward_builder import RewardBuilder
from mdp_project.simulation.evaluate_policy import evaluate_policy
from mdp_project.simulation.rollout import rollout
from mdp_project.solvers.backward_induction import BackwardInductionSolver

Z_LEVELS = (0, 1, 2, 3)
GAMMA_THRESHOLDS = (0.75, 1.50, 2.25)


def test_toy_mdp_rollout_produces_structured_trajectory() -> None:
    mdp = ToyMDP(horizon=2)
    policy = BackwardInductionSolver().solve(mdp).policy

    trajectory = rollout(mdp, policy)

    assert len(trajectory.steps) == 2
    assert trajectory.steps[0].state == mdp.low
    assert trajectory.steps[0].action == mdp.invest
    assert trajectory.steps[1].state == mdp.goal
    assert trajectory.steps[1].action == mdp.harvest
    assert trajectory.total_reward == 2.0


def test_toy_mdp_policy_evaluation_matches_deterministic_reward() -> None:
    mdp = ToyMDP(horizon=2)
    policy = BackwardInductionSolver().solve(mdp).policy

    summary = evaluate_policy(mdp, policy, num_rollouts=4, seed=123)

    assert summary.num_rollouts == 4
    assert summary.mean_total_reward == 2.0
    assert summary.std_total_reward == 0.0
    assert summary.total_rewards == (2.0, 2.0, 2.0, 2.0)


def test_crop_rotation_objective_vector_for_one_wheat_field() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=1,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    builder = RewardBuilder(parameters)
    state = CropRotationState.from_tuples(((0, 0),))
    action = CropRotationAction((CropRegime.WHEAT,))
    next_state = CropRotationState.from_tuples(((0, 2),))

    objectives = builder.objective_vector(state, action, next_state, time=0)

    expected_revenue = 2.0 * 8000.0 * 1.05 * 0.24
    expected_cost = 2.0 * (500.0 + 120.0 * 1.34)
    assert objectives.gross_margin == expected_revenue - expected_cost
    assert objectives.nitrogen == 2.0 * 120.0 * 0.08
    assert objectives.fungicide == 0.0
    assert objectives.environmental_input == objectives.nitrogen
    assert objectives.high_pressure_count == 1.0


def test_simulation_rolls_out_crop_rotation_policy() -> None:
    from mdp_project.models.crop_rotation_mdp import CropRotationMDP

    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)
    policy = BackwardInductionSolver().solve(mdp).policy

    trajectory = rollout(mdp, policy)

    assert len(trajectory.steps) == 2
    assert trajectory.total_reward != 0.0
