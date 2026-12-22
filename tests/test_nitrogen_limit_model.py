from __future__ import annotations

import pytest

from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState, FieldState
from mdp_project.models.nitrogen_limit_crop_rotation_mdp import (
    NitrogenLimitCropRotationMDP,
)
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.multiobjective_backward_induction import (
    ScalarizedMDPView,
    WeightedSumScalarization,
)


def test_nitrogen_limit_filters_state_action_nitrogen_input() -> None:
    config = load_model_config("configs/models/nitrogen_limit.yaml")
    config["horizon"] = 2
    config["model"]["nitrogen_limit"] = 3300.0

    mdp = build_mdp(config)

    assert isinstance(mdp, NitrogenLimitCropRotationMDP)
    initial_state = mdp.initial_state()
    initial_z = tuple(field.z for field in initial_state.fields)
    assert not mdp.is_nitrogen_feasible_z(initial_z)

    initial_actions = mdp.actions(initial_state, 0)
    assert initial_actions
    assert all(
        mdp.total_nitrogen_input(initial_state, action) <= mdp.nitrogen_limit
        for action in initial_actions
    )
    assert all(
        mdp.total_nitrogen_input(state, action) <= mdp.nitrogen_limit
        for state_index in mdp.state_indices_by_time()[mdp.horizon - 1]
        for state in [mdp.state_from_index(state_index)]
        for action in mdp.actions(state, mdp.horizon - 1)
    )


def test_nitrogen_limit_uses_crop_specific_nitrogen_at_planting() -> None:
    config = load_model_config("configs/models/nitrogen_limit.yaml")
    config["horizon"] = 2
    config["model"]["nitrogen_limit"] = 3000.0

    mdp = build_mdp(config)

    assert isinstance(mdp, NitrogenLimitCropRotationMDP)
    state = CropRotationState(tuple(FieldState(z=0, q=0) for _field in range(4)))
    mixed_action = CropRotationAction(
        (
            CropRegime.POTATO,
            CropRegime.POTATO,
            CropRegime.POTATO,
            CropRegime.WHEAT,
        )
    )
    all_potato_action = CropRotationAction(
        tuple(CropRegime.POTATO for _field in range(4))
    )

    assert mdp._next_z_values(state, mixed_action) == (2, 2, 2, 0)
    assert mdp.total_nitrogen_input(state, mixed_action) == pytest.approx(2760.0)
    assert mixed_action in mdp.actions(state, 0)

    assert mdp.total_nitrogen_input(state, all_potato_action) == pytest.approx(3060.0)
    assert all_potato_action not in mdp.actions(state, 0)


def test_nitrogen_limit_gross_margin_problem_solves() -> None:
    config = load_model_config("configs/models/nitrogen_limit.yaml")
    config["horizon"] = 2
    config["model"]["nitrogen_limit"] = 3300.0
    mdp = build_mdp(config)
    scalarization = WeightedSumScalarization(
        name="gross_margin_only",
        weights={"gross_margin": 1.0},
    )

    result = BackwardInductionSolver().solve(
        ScalarizedMDPView(mdp=mdp, scalarization=scalarization)
    )

    assert result.objective_value is not None
    assert result.policy.action(
        mdp.initial_state(),
        0,
        mdp.actions(mdp.initial_state(), 0),
    )
