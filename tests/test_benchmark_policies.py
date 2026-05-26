"""Tests for benchmark policies used in analysis."""

from __future__ import annotations

from itertools import product

import pytest

from mdp_project.analysis.benchmark_policies import FixedRotationPolicy
from mdp_project.core.actions import CropRegime, CropRotationAction

P = CropRegime.POTATO
W = CropRegime.WHEAT


def crop_actions(num_fields: int) -> tuple[CropRotationAction, ...]:
    return tuple(
        CropRotationAction(tuple(crops))
        for crops in product((CropRegime.POTATO, CropRegime.WHEAT), repeat=num_fields)
    )


def selected_crops(
    policy: FixedRotationPolicy,
    time: int,
    available_actions: tuple[CropRotationAction, ...],
) -> tuple[CropRegime, ...]:
    action = policy.action(state=None, time=time, available_actions=available_actions)
    assert isinstance(action, CropRotationAction)
    return action.crops


def test_fixed_rotation_policy_shifts_three_fields_with_two_break_years() -> None:
    policy = FixedRotationPolicy(break_years=2)
    actions = crop_actions(num_fields=3)

    assert selected_crops(policy, time=0, available_actions=actions) == (P, W, W)
    assert selected_crops(policy, time=1, available_actions=actions) == (W, W, P)
    assert selected_crops(policy, time=2, available_actions=actions) == (W, P, W)
    assert selected_crops(policy, time=3, available_actions=actions) == (P, W, W)


def test_fixed_rotation_policy_shifts_four_fields_with_three_break_years() -> None:
    policy = FixedRotationPolicy(break_years=3)
    actions = crop_actions(num_fields=4)

    assert selected_crops(policy, time=0, available_actions=actions) == (P, W, W, W)
    assert selected_crops(policy, time=1, available_actions=actions) == (W, W, W, P)
    assert selected_crops(policy, time=2, available_actions=actions) == (W, W, P, W)
    assert selected_crops(policy, time=3, available_actions=actions) == (W, P, W, W)
    assert selected_crops(policy, time=4, available_actions=actions) == (P, W, W, W)


def test_fixed_rotation_policy_zero_break_years_targets_potato_everywhere() -> None:
    policy = FixedRotationPolicy(break_years=0)
    actions = crop_actions(num_fields=4)

    for time in range(3):
        assert selected_crops(policy, time, actions) == (P, P, P, P)


def test_fixed_rotation_policy_returns_first_non_crop_rotation_action() -> None:
    policy = FixedRotationPolicy(break_years=2)

    assert policy.action(state=None, time=0, available_actions=("first", "second")) == (
        "first"
    )


def test_fixed_rotation_policy_negative_break_years_raises_on_action() -> None:
    policy = FixedRotationPolicy(break_years=-1)

    with pytest.raises(ValueError, match="break_years must be non-negative"):
        policy.action(state=None, time=0, available_actions=crop_actions(num_fields=1))


@pytest.mark.parametrize("available_actions", [None, (), []])
def test_fixed_rotation_policy_missing_or_empty_actions_raise(
    available_actions: tuple[CropRotationAction, ...] | list[CropRotationAction] | None,
) -> None:
    policy = FixedRotationPolicy(break_years=1)

    with pytest.raises(ValueError, match="requires available actions"):
        policy.action(state=None, time=0, available_actions=available_actions)
