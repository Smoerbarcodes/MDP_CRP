"""Tests for the baseline crop-rotation model."""

from __future__ import annotations

from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import baseline_crop_rotation_parameters
from mdp_project.transitions.soil_dynamics import SoilDynamics
from mdp_project.utils.validation import validate_transition_probabilities

Z_LEVELS = (0, 1, 2, 3)
GAMMA_THRESHOLDS = (0.75, 1.50, 2.25)


def test_admissible_actions_respect_z_bar_rule() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
        z_bar=0,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)
    state = CropRotationState.from_tuples(((0, 0), (1, 0)))

    actions = mdp.actions(state, time=0)

    assert actions == (
        CropRotationAction((CropRegime.POTATO, CropRegime.WHEAT)),
        CropRotationAction((CropRegime.WHEAT, CropRegime.WHEAT)),
    )


def test_potato_intensity_update_matches_baseline_table() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=1,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    dynamics = SoilDynamics(parameters.structural)

    expected = {
        0: {CropRegime.WHEAT: 0, CropRegime.POTATO: 2},
        1: {CropRegime.WHEAT: 0, CropRegime.POTATO: 3},
        2: {CropRegime.WHEAT: 1, CropRegime.POTATO: 3},
        3: {CropRegime.WHEAT: 2, CropRegime.POTATO: 3},
    }
    for z, crop_updates in expected.items():
        for crop, next_z in crop_updates.items():
            assert dynamics.next_intensity(z, crop) == next_z


def test_crop_rotation_mdp_transition_probabilities_sum_to_one() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)
    state = mdp.initial_state()
    action = CropRotationAction((CropRegime.POTATO, CropRegime.WHEAT))

    transitions = mdp.transition_probabilities(state, action, time=0)

    validate_transition_probabilities(transitions)


def test_crop_rotation_states_are_reachable_from_initial_state() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=2,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )
    mdp = CropRotationMDP(horizon=2, parameters=parameters)

    states = mdp.states()

    assert mdp.initial_state() in states
    assert len(states) > 1
