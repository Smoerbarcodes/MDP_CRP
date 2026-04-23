"""Tests for transition builders and transition validation."""

from __future__ import annotations

import pytest

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.transitions.transition_builder import TransitionBuilder
from mdp_project.utils.validation import validate_transition_probabilities


def test_validate_transition_probabilities_accepts_normalized_distribution() -> None:
    transitions = (("state_a", 0.25), ("state_b", 0.75))

    validate_transition_probabilities(transitions)


def test_validate_transition_probabilities_rejects_invalid_sum() -> None:
    transitions = (("state_a", 0.25), ("state_b", 0.25))

    with pytest.raises(ValueError, match="sum to one"):
        validate_transition_probabilities(transitions)


def test_transition_builder_returns_normalized_placeholder_transition() -> None:
    builder = TransitionBuilder()
    state = CropRotationState(period=0)
    action = CropAction("placeholder_crop")

    transitions = builder.build(state=state, action=action, time=0)

    validate_transition_probabilities(transitions)
    assert len(transitions) == 1
    assert transitions[0][0].last_crop == "placeholder_crop"
