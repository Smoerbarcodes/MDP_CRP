"""Tests for the milestone-one backward induction solver."""

from __future__ import annotations

from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import baseline_crop_rotation_parameters
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.multiobjective_backward_induction import (
    MultiObjectiveBackwardInductionSolver,
    WeightedSumScalarization,
)

Z_LEVELS = (0, 1, 2, 3)
GAMMA_THRESHOLDS = (0.75, 1.50, 2.25)


def test_backward_induction_returns_expected_structure() -> None:
    mdp = ToyMDP(horizon=2, discount_factor=1.0)

    result = BackwardInductionSolver().solve(mdp)

    assert result.objective_value == 2.0
    assert result.runtime_seconds is not None
    assert result.metadata["solver"] == "backward_induction"
    assert result.metadata["num_states"] == 2
    assert (0, mdp.initial_state()) in result.value_function


def test_backward_induction_matches_hand_computed_toy_policy() -> None:
    mdp = ToyMDP(horizon=2, discount_factor=1.0)

    result = BackwardInductionSolver().solve(mdp)

    initial_action = result.policy.action(
        mdp.initial_state(),
        0,
        mdp.actions(mdp.initial_state(), 0),
    )
    goal_action = result.policy.action(mdp.goal, 1, mdp.actions(mdp.goal, 1))

    assert initial_action == mdp.invest
    assert goal_action == mdp.harvest
    assert result.value_function[(1, mdp.goal)] == 3.0
    assert result.value_function[(0, mdp.low)] == 2.0


def test_backward_induction_runs_on_small_crop_rotation_instance() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)

    result = BackwardInductionSolver().solve(mdp)

    assert result.objective_value is not None
    assert result.metadata["num_states"] > 1
    assert (0, mdp.initial_state()) in result.value_function


def test_multiobjective_solver_runs_multiple_scalarizations() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)
    scalarizations = (
        WeightedSumScalarization("profit", {"gross_margin": 1.0}),
        WeightedSumScalarization(
            "balanced",
            {
                "gross_margin": 1.0,
                "environmental_input": -1.0,
                "high_pressure_count": -100.0,
            },
        ),
    )

    result = MultiObjectiveBackwardInductionSolver(scalarizations).solve(mdp)

    assert set(result.results) == {"profit", "balanced"}
    assert result.results["profit"].objective_value is not None
    assert result.results["balanced"].objective_value is not None
