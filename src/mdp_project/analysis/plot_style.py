"""Shared plot labels, policy notation, and figure export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

OBJECTIVE_DISPLAY_NAMES = {
    "gross_margin": "Expected total gross margin",
    "nitrogen": "Expected total nitrogen leaching",
    "high_pressure_count": "Expected number of high disease-level occurences",
    "high-pressure-count": "Expected number of high disease-level occurences",
}

STATE_VARIABLE_DISPLAY_NAMES = {
    "z": "potato-intensity level",
    "q": "potato-disease level",
}

STATE_VARIABLE_OUTPUT_NAMES = {
    "z": "potato_intensity_level",
    "q": "potato_disease_level",
}


def objective_display_name(objective_name: str) -> str:
    """Return the display label for an objective name."""
    return OBJECTIVE_DISPLAY_NAMES.get(objective_name, objective_name.replace("_", " "))


def objective_axis_label(
    objective_name: str,
    objective_directions: dict[str, str] | None = None,
) -> str:
    """Return an axis label with optional optimization direction."""
    label = objective_display_name(objective_name)
    if not objective_directions:
        return label
    direction = objective_directions.get(objective_name)
    return f"{label} ({direction})" if direction else label


def fixed_rotation_math_label(break_years: int) -> str:
    """Return paper notation for a fixed-rotation policy."""
    return rf"$\hat{{\pi}}_{{{break_years}}}$"


def fixed_rotation_plain_label(break_years: int) -> str:
    """Return plain-text notation for a fixed-rotation policy."""
    return f"hat_pi_{break_years}"


def state_variable_display_name(variable_name: str) -> str:
    """Return the display label for a crop-state variable or dimension."""
    field_prefix, state_variable = _split_field_state_variable(variable_name)
    label = STATE_VARIABLE_DISPLAY_NAMES.get(
        state_variable,
        state_variable.replace("_", " "),
    )
    if not field_prefix:
        return label
    field_index = field_prefix.removeprefix("field_").removesuffix("_")
    return f"field {field_index} {label}"


def state_variable_output_name(variable_name: str) -> str:
    """Return a CSV-friendly output name for a crop-state variable or dimension."""
    field_prefix, state_variable = _split_field_state_variable(variable_name)
    label = STATE_VARIABLE_OUTPUT_NAMES.get(state_variable, state_variable)
    return f"{field_prefix}{label}" if field_prefix else label


def _split_field_state_variable(variable_name: str) -> tuple[str, str]:
    parts = variable_name.split("_")
    if len(parts) == 3 and parts[0] == "field":
        return f"field_{parts[1]}_", parts[2]
    return "", variable_name


def save_figure(
    fig: Any,
    output_path: str | Path,
    *,
    dpi: int = 200,
    **savefig_kwargs: Any,
) -> None:
    """Save a publication or analysis figure."""
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=dpi, **savefig_kwargs)
