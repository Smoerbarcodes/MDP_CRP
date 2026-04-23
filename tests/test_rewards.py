"""Tests for reward builder scaffolding."""

from __future__ import annotations

from mdp_project.core.actions import CropAction
from mdp_project.core.states import CropRotationState
from mdp_project.rewards.reward_builder import RewardBuilder


def test_reward_builder_exposes_named_placeholder_components() -> None:
    builder = RewardBuilder()
    state = CropRotationState(period=0)
    action = CropAction("placeholder_crop")
    next_state = CropRotationState(period=1, last_crop="placeholder_crop")

    components = builder.component_rewards(state, action, next_state, time=0)

    assert set(components) == {"profit", "disease_penalty", "soil_penalty"}
    assert all(value == 0.0 for value in components.values())


def test_reward_builder_total_matches_component_sum() -> None:
    builder = RewardBuilder()
    state = CropRotationState(period=0)
    action = CropAction("placeholder_crop")
    next_state = CropRotationState(period=1, last_crop="placeholder_crop")

    total = builder.total_reward(state, action, next_state, time=0)

    assert total == sum(
        builder.component_rewards(state, action, next_state, time=0).values()
    )
