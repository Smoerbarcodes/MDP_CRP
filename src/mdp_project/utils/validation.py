"""Validation helpers for MDP objects."""

from __future__ import annotations

from collections.abc import Sequence

from mdp_project.core.types import StateT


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
            "Transition probabilities must sum to one; "
            f"got {total_probability:.12f}."
        )


def validate_discount_factor(discount_factor: float) -> None:
    """Validate a standard discounted finite-horizon objective factor."""
    if not 0.0 <= discount_factor <= 1.0:
        raise ValueError("discount_factor must be in [0, 1].")
