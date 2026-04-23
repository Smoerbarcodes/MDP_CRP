"""Tests for crop-rotation MDP scaffold construction."""

from __future__ import annotations

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.utils.validation import validate_transition_probabilities


def test_crop_rotation_mdp_constructs_with_placeholder_crops() -> None:
    mdp = CropRotationMDP(horizon=2, crops=("crop_a", "crop_b"))

    assert mdp.horizon == 2
    assert isinstance(mdp.initial_state(), CropRotationState)


def test_crop_rotation_mdp_actions_are_crop_actions() -> None:
    mdp = CropRotationMDP(horizon=2, crops=("crop_a", "crop_b"))

    actions = mdp.actions(mdp.initial_state(), time=0)

    assert actions == (CropAction("crop_a"), CropAction("crop_b"))


def test_crop_rotation_mdp_transition_and_reward_scaffold() -> None:
    mdp = CropRotationMDP(horizon=2, crops=("crop_a",))
    state = mdp.initial_state()
    action = mdp.actions(state, time=0)[0]

    transitions = mdp.transition_probabilities(state, action, time=0)
    validate_transition_probabilities(transitions)
    reward = mdp.reward(state, action, transitions[0][0], time=0)

    assert reward == 0.0
