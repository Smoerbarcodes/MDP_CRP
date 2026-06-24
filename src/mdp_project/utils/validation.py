"""Validation helpers for MDP objects."""

from __future__ import annotations

from collections.abc import Sequence

from mdp_project.core.types import StateT
from mdp_project.models.crop_rotation_params import CropRotationParameters


def validate_transition_probabilities(
    transitions: Sequence[tuple[StateT, float]],
    tolerance: float = 1e-9,
) -> None:
    """Validate that transition probabilities are nonnegative and sum to one."""
    if not transitions:
        raise ValueError("Transition list must not be empty.")

    total_probability = 0.0
    for _next_state, probability in transitions:
        if probability < -tolerance:
            raise ValueError(
                f"Transition probability must be nonnegative: {probability}"
            )
        total_probability += probability

    if abs(total_probability - 1.0) > tolerance:
        raise ValueError(
            f"Transition probabilities must sum to one; got {total_probability:.12f}."
        )


def validate_discount_factor(discount_factor: float) -> None:
    """Validate a standard discounted finite-horizon objective factor."""
    if not 0.0 <= discount_factor <= 1.0:
        raise ValueError("discount_factor must be in [0, 1].")


def validate_crop_rotation_parameters(
    parameters: CropRotationParameters,
    tolerance: float = 1e-9,
) -> None:
    """Validate probability tables and core dimensions for the baseline model."""
    structural = parameters.structural
    health = parameters.health

    if not structural.z_levels:
        raise ValueError("z_levels must not be empty.")
    if len(structural.z_levels) != len(structural.gamma_thresholds) + 1:
        raise ValueError(
            "z_levels must contain exactly one more value than gamma_thresholds."
        )
    if tuple(sorted(structural.z_levels)) != structural.z_levels:
        raise ValueError("z_levels must be sorted.")
    if tuple(sorted(structural.gamma_thresholds)) != structural.gamma_thresholds:
        raise ValueError("gamma_thresholds must be sorted.")
    if len(structural.field_parameters) != structural.num_fields:
        raise ValueError("Field parameter count must match num_fields.")
    if len(health.infection_matrix) != structural.num_fields:
        raise ValueError("Infection matrix row count must match num_fields.")
    for row in health.infection_matrix:
        if len(row) != structural.num_fields:
            raise ValueError("Infection matrix must be square.")

    for key, probabilities in health.local_carryover.items():
        del key
        _validate_probability_vector(probabilities, tolerance)
    for key, probabilities in health.spatial_probabilities.items():
        del key
        _validate_probability_vector(probabilities, tolerance)

    _validate_probability_vector(
        tuple(
            probability
            for _shock, probability in parameters.production.yield_shock_distribution
        ),
        tolerance,
    )


def _validate_probability_vector(
    probabilities: Sequence[float],
    tolerance: float,
) -> None:
    if any(probability < -tolerance for probability in probabilities):
        raise ValueError("Probability vectors must be nonnegative.")
    if abs(sum(probabilities) - 1.0) > tolerance:
        raise ValueError("Probability vectors must sum to one.")
