"""Plotting utilities for crop-rotation analysis outputs."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.models.crop_rotation_params import FieldParameters


def plot_pareto_pairs(
    pareto_points: pd.DataFrame,
    objective_names: list[str],
    objective_directions: dict[str, str],
    output_dir: Path,
    objective_pairs: list[tuple[str, str]] | None = None,
    configured_rotations: pd.DataFrame | None = None,
) -> None:
    """Plot pairwise objective trade-offs and configured policy objectives."""
    import matplotlib.pyplot as plt

    if pareto_points.empty or len(objective_names) < 2:
        return

    color_map = _regime_colors(sorted(pareto_points["regime"].unique()))
    pairs = objective_pairs or list(combinations(objective_names, 2))
    for x_objective, y_objective in pairs:
        fig, ax = plt.subplots(figsize=(7, 5))
        for regime, regime_points in pareto_points.groupby("regime"):
            ax.scatter(
                regime_points[x_objective],
                regime_points[y_objective],
                label=regime,
                s=60,
                color=color_map[regime],
                edgecolor="black",
                linewidth=0.4,
            )
            for _, row in regime_points.iterrows():
                ax.annotate(
                    row["policy_name"],
                    (row[x_objective], row[y_objective]),
                    textcoords="offset points",
                    xytext=(6, -4),
                    fontsize=6,
                )
        if configured_rotations is not None:
            for _, row in configured_rotations.iterrows():
                ax.scatter(
                    row[x_objective],
                    row[y_objective],
                    label=f" {row['policy_name']}",
                    s=60,
                    color="none",
                    edgecolor="red",
                    linewidth=1,
                )
                ax.annotate(
                    f"{row['policy_name']}",
                    (row[x_objective], row[y_objective]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=6,
                    color="red",
                )
        ax.set_xlabel(_objective_axis_label(x_objective, objective_directions))
        ax.set_ylabel(_objective_axis_label(y_objective, objective_directions))
        ax.set_title(f"{x_objective} vs {y_objective}")
        ax.legend(title="Regime", fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            output_dir
            / f"pareto_pair_{_safe_name(x_objective)}_{_safe_name(y_objective)}.png",
            dpi=200,
        )
        plt.close(fig)


def plot_expected_components(
    expected_components: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot expected crop-state components over time when available."""
    import matplotlib.pyplot as plt

    if expected_components.empty:
        return
    for component in ["expected_z_per_field", "expected_q_per_field"]:
        if component not in expected_components:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for policy_name, policy_frame in expected_components.groupby("policy_name"):
            ax.plot(
                policy_frame["time"],
                policy_frame[component],
                marker="o",
                label=policy_name,
            )
        ax.set_xlabel("Time")
        ax.set_ylabel(component.replace("_", " "))
        ax.set_title(component.replace("_", " ").title())
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"{component}.png", dpi=200)
        plt.close(fig)


def plot_objectives_by_time(
    objective_by_time: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot objective totals over time when available."""
    import matplotlib.pyplot as plt

    if objective_by_time.empty:
        return
    objective_columns = [
        col
        for col in objective_by_time.columns
        if col not in ["time", "policy_name", "evaluation_method", "policy_type"]
    ]
    for objective in objective_columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        for policy_name, policy_frame in objective_by_time.groupby("policy_name"):
            ax.plot(
                policy_frame["time"],
                policy_frame[objective],
                marker="o",
                label=policy_name,
            )
        ax.set_xlabel("Time")
        ax.set_ylabel(objective.replace("_", " "))
        ax.set_title(objective.replace("_", " ").title())
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"{_safe_name(objective)}_over_time.png", dpi=200)
        plt.close(fig)


def plot_objectives_total(
    objective_totals: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Bar plot of objectives total."""
    import matplotlib.pyplot as plt
    import numpy as np

    if objective_totals.empty:
        return

    metadata_columns = {"policy_name", "evaluation_method", "policy_type"}
    objective_columns = [
        col
        for col in objective_totals.columns
        if col not in metadata_columns
        and pd.api.types.is_numeric_dtype(objective_totals[col])
    ]

    if not objective_columns:
        return

    secondary_axis_objectives = [
        objective
        for objective in objective_columns
        if "disease" in objective.lower() or "pressure" in objective.lower()
    ]

    primary_axis_objectives = [
        objective
        for objective in objective_columns
        if objective not in secondary_axis_objectives
    ]
    plotted_objectives = primary_axis_objectives + secondary_axis_objectives

    fig, ax = plt.subplots(figsize=(10, 6))
    ax_right = ax.twinx() if secondary_axis_objectives else None

    x = np.arange(len(plotted_objectives))
    width = 0.8 / len(objective_totals)

    for idx, row in objective_totals.reset_index(drop=True).iterrows():
        policy_name = str(row.get("policy_name", f"policy_{idx}"))

        primary_positions = [
            plotted_objectives.index(objective) for objective in primary_axis_objectives
        ]
        primary_values = [
            float(row[objective]) for objective in primary_axis_objectives
        ]
        ax.bar(
            np.array(primary_positions) + idx * width,
            primary_values,
            width,
            label=policy_name,
        )

        if ax_right is not None:
            secondary_positions = [
                plotted_objectives.index(objective)
                for objective in secondary_axis_objectives
            ]
            secondary_values = [
                float(row[objective]) for objective in secondary_axis_objectives
            ]
            ax_right.bar(
                np.array(secondary_positions) + idx * width,
                secondary_values,
                width,
                alpha=0.65,
                hatch="//",
            )

    ax.set_xlabel("Objective")
    ax.set_ylabel("Total Objective Value")
    if ax_right is not None:
        ax_right.set_ylabel("High-level disease count objective value")

    ax.set_title("Total Objectives by Policy")
    ax.set_xticks(x + width * (len(objective_totals) - 1) / 2)
    ax.set_xticklabels(
        [_safe_name(obj) for obj in plotted_objectives], rotation=45, ha="right"
    )
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=len(objective_totals),
    )

    fig.tight_layout()
    fig.savefig(output_dir / "total_objectives.png", dpi=200)
    plt.close(fig)


def plot_heatmap(
    heatmap_data: pd.DataFrame,
    x_dimension: str,
    y_dimension: str,
    title: str,
    output_path: Path,
    action_colours: dict[str, str] | None = None,
    field_param: FieldParameters | None = None,
    ax: Any | None = None,
) -> None:
    """Plot a categorical crop-choice heatmap from saved heatmap data."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if heatmap_data.empty:
        return

    x_values = sorted(heatmap_data[x_dimension].dropna().unique())
    y_values = sorted(heatmap_data[y_dimension].dropna().unique())
    visible_actions = sorted(heatmap_data["selected_crop"].dropna().unique())

    if action_colours is None:
        colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
        action_colours = {
            action: colors[index % len(colors)]
            for index, action in enumerate(visible_actions)
        }
    actions = [action for action in action_colours if action in visible_actions]
    colours = list(action_colours[action] for action in actions)
    action_to_code = {action: code for code, action in enumerate(actions)}
    matrix = [
        [
            action_to_code.get(
                _cell_value(heatmap_data, x_dimension, y_dimension, x_value, y_value),
                float("nan"),
            )
            for x_value in x_values
        ]
        for y_value in y_values
    ]

    cmap = ListedColormap(colours, name="crop_actions", N=len(colours))
    cmap.set_bad(color="white")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.get_figure()
    image = ax.imshow(matrix, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(x_values)), labels=x_values)
    ax.set_yticks(range(len(y_values)), labels=y_values)
    ax.set_xlabel(x_dimension)
    ax.set_ylabel(y_dimension)
    if field_param:
        ax.set_title(
            f"{title}\n"
            f"(Field area: {field_param.area}, "
            f"efficiency: {field_param.efficiency})"
        )
    else:
        ax.set_title(title)
    cbar_actions = [action for action in visible_actions if action in action_to_code]
    cbar = fig.colorbar(
        image, ax=ax, ticks=[action_to_code[action] for action in cbar_actions]
    )
    cbar.ax.set_yticklabels(cbar_actions)
    cbar.set_label("Selected crop")
    if output_path is not None:
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)


def plot_heatmaps_combined(
    frames_by_time: dict[int, pd.DataFrame],
    x_dimension: str,
    y_dimension: str,
    title: str,
    output_path: Path,
    action_colours: dict[str, str],
    field_param: Any = None,
) -> None:
    """Plot multiple heatmaps for different timesteps in a single figure."""
    import matplotlib.pyplot as plt

    num_timesteps = len(frames_by_time)
    fig, axes = plt.subplots(1, num_timesteps, figsize=(5 * num_timesteps, 4))
    if num_timesteps == 1:
        axes = [axes]

    for idx, (time, frame) in enumerate(sorted(frames_by_time.items())):
        valid_frame = frame[frame["valid"]] if "valid" in frame else frame
        plot_heatmap(
            valid_frame,
            x_dimension,
            y_dimension,
            title=f"time {time}",
            output_path=None,
            action_colours=action_colours,
            field_param=None,
            ax=axes[idx],
        )
    fig.suptitle(
        f"{title}\n"
        f"(Field area: {field_param.area}, "
        f"efficiency: {field_param.efficiency})",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def _cell_value(
    heatmap_data: pd.DataFrame,
    x_dimension: str,
    y_dimension: str,
    x_value: Any,
    y_value: Any,
) -> str | None:
    cell = heatmap_data[
        (heatmap_data[x_dimension] == x_value) & (heatmap_data[y_dimension] == y_value)
    ]
    if cell.empty:
        return None
    return str(cell.iloc[0]["selected_crop"])


def _objective_axis_label(
    objective_name: str,
    objective_directions: dict[str, str],
) -> str:
    direction = objective_directions.get(objective_name)
    return f"{objective_name} ({direction})" if direction else objective_name


def _regime_colors(regimes: list[str]) -> dict[str, str]:
    palette = [
        "#4C78A8",
        "#F58518",
        "#54A24B",
        "#B279A2",
        "#E45756",
        "#72B7B2",
        "#FF9DA6",
    ]
    return {
        regime: palette[index % len(palette)] for index, regime in enumerate(regimes)
    }


def _safe_name(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").lower()
