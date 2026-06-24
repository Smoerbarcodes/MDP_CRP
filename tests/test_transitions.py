"""Tests for toy-model transition normalization."""

from __future__ import annotations

import pytest

from mdp_project.core.actions import CropRegime
from mdp_project.models.crop_rotation_params import baseline_crop_rotation_parameters
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.utils.validation import validate_transition_probabilities

Z_LEVELS = (0, 1, 2, 3)
GAMMA_THRESHOLDS = (0.75, 1.50, 2.25)


def test_toy_mdp_transition_probabilities_sum_to_one() -> None:
    mdp = ToyMDP()

    for state in mdp.states():
        for time in mdp.stages():
            if mdp.is_terminal(state, time):
                continue
            for action in mdp.actions(state, time):
                transitions = mdp.transition_probabilities(state, action, time)
                validate_transition_probabilities(transitions)
                assert (
                    sum(probability for _next_state, probability in transitions) == 1.0
                )


def test_local_carryover_probabilities_sum_to_one() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=4,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )

    for probabilities in parameters.health.local_carryover.values():
        assert sum(probabilities) == pytest.approx(1.0)


def test_spatial_pressure_probabilities_sum_to_one() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=4,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )

    for probabilities in parameters.health.spatial_probabilities.values():
        assert sum(probabilities) == pytest.approx(1.0)


def test_wheat_local_carryover_can_persist_from_high_pressure() -> None:
    parameters = baseline_crop_rotation_parameters(
        num_fields=4,
        z_levels=Z_LEVELS,
        gamma_thresholds=GAMMA_THRESHOLDS,
    )

    probabilities = parameters.health.local_carryover[(3, 2, CropRegime.WHEAT)]

    assert probabilities == (0.20, 0.50, 0.30)
