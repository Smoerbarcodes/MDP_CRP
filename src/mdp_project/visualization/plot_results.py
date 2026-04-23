"""Plotting placeholders for MDP results."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def plot_value_function(
    value_function: dict[tuple[int, Any], float],
    output_path: str | Path | None = None,
) -> Any:
    """Plot a value function table.

    TODO: Replace this minimal diagnostic plot with project-specific figures
    once state variables and reporting needs are defined.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    values = list(value_function.values())
    ax.plot(range(len(values)), values, marker="o")
    ax.set_xlabel("Value table entry")
    ax.set_ylabel("Value")
    ax.set_title("Value Function Placeholder")

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_policy_summary(
    policy_summary: dict[str, Any],
    output_path: str | Path | None = None,
) -> Any:
    """Plot placeholder policy summary diagnostics."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.axis("off")
    ax.text(0.0, 1.0, str(policy_summary), va="top")

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight")
    return fig
