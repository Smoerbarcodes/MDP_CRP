"""Plotting utilities for crop-rotation analysis outputs."""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from mdp_project.analysis.plot_style import (
    fixed_rotation_math_label,
    fixed_rotation_plain_label,
    objective_axis_label,
    objective_display_name,
    save_figure,
    state_variable_display_name,
)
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

    if pareto_points.empty or len(objective_names) < 2:
        return

    pairs = objective_pairs or list(combinations(objective_names, 2))
    for x_objective, y_objective in pairs:
        fig = Figure(figsize=(7, 5))
        ax = fig.subplots()
        sorted_points = pareto_points.sort_values(x_objective).reset_index(drop=True)
        label_entries: list[dict[str, Any]] = []
        if not sorted_points.empty:
            ax.plot(
                sorted_points[x_objective],
                sorted_points[y_objective],
                color="#4C78A8",
                linewidth=1.4,
                alpha=0.85,
                label="optimized dynamic frontier",
            )
            ax.scatter(
                sorted_points[x_objective],
                sorted_points[y_objective],
                s=60,
                color="#4C78A8",
                edgecolor="black",
                linewidth=0.4,
            )
            for policy_index, (_, row) in enumerate(
                sorted_points.iterrows(),
                start=1,
            ):
                policy_label = rf"$\pi_{{{policy_index}}}$"
                ax.annotate(
                    policy_label,
                    (row[x_objective], row[y_objective]),
                    textcoords="offset points",
                    xytext=(6, -4),
                    fontsize=6,
                )
                label_entries.append(
                    _pareto_policy_label_entry(
                        row,
                        plot_label=f"pi_{policy_index}",
                        policy_kind="dynamic",
                        x_objective=x_objective,
                        y_objective=y_objective,
                    )
                )

        label_added: set[str] = set()
        if configured_rotations is not None:
            for _, row in configured_rotations.iterrows():
                policy_type = str(row.get("policy_type", "benchmark"))
                is_fixed = policy_type == "fixed_rotation"
                marker = "D" if is_fixed else "s"
                color = "#D62728" if is_fixed else "#6B7280"
                label = "fixed rotation policy" if is_fixed else "benchmark policy"
                plot_label = label if label not in label_added else None
                label_added.add(label)
                ax.scatter(
                    row[x_objective],
                    row[y_objective],
                    label=plot_label,
                    s=72,
                    marker=marker,
                    color="none",
                    edgecolor=color,
                    linewidth=1.2,
                )
                ax.annotate(
                    _configured_pareto_label(row),
                    (row[x_objective], row[y_objective]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=6,
                    color=color,
                )
                label_entries.append(
                    _pareto_policy_label_entry(
                        row,
                        plot_label=_plain_configured_pareto_label(row),
                        policy_kind="fixed"
                        if is_fixed
                        else str(row.get("policy_type", "benchmark")),
                        x_objective=x_objective,
                        y_objective=y_objective,
                    )
                )
        ax.set_xlabel(objective_axis_label(x_objective, objective_directions))
        ax.set_ylabel(objective_axis_label(y_objective, objective_directions))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        output_stem = f"pareto_pair_{_safe_name(x_objective)}_{_safe_name(y_objective)}"
        save_figure(fig, output_dir / f"{output_stem}.png", dpi=200)
        _write_pareto_policy_labels(
            output_dir / f"{output_stem}_policy_labels.json",
            objective_x=x_objective,
            objective_y=y_objective,
            labels=label_entries,
        )


def plot_expected_components(
    expected_components: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot expected crop-state components over time when available."""

    if expected_components.empty:
        return
    component_specs = [
        (
            "expected_potato_intensity_level_per_field",
            ("expected_potato_intensity_level_per_field", "expected_z_per_field"),
            "Expected potato-intensity level per field",
        ),
        (
            "expected_potato_disease_level_per_field",
            ("expected_potato_disease_level_per_field", "expected_q_per_field"),
            "Expected potato-disease level per field",
        ),
    ]
    for output_stem, candidate_columns, ylabel in component_specs:
        component = next(
            (column for column in candidate_columns if column in expected_components),
            None,
        )
        if component not in expected_components:
            continue
        fig = Figure(figsize=(7, 4))
        ax = fig.subplots()
        for policy_name, policy_frame in expected_components.groupby("policy_name"):
            ax.plot(
                policy_frame["time"],
                policy_frame[component],
                marker="o",
                label=policy_name,
            )
        ax.set_xlabel("Time")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(fig, output_dir / f"{output_stem}.png", dpi=200)


def plot_objectives_by_time(
    objective_by_time: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot objective totals over time when available."""

    if objective_by_time.empty:
        return
    objective_columns = [
        col
        for col in objective_by_time.columns
        if col not in ["time", "policy_name", "evaluation_method", "policy_type"]
    ]
    for objective in objective_columns:
        fig = Figure(figsize=(7, 4))
        ax = fig.subplots()
        for policy_name, policy_frame in objective_by_time.groupby("policy_name"):
            ax.plot(
                policy_frame["time"],
                policy_frame[objective],
                marker="o",
                label=policy_name,
            )
        ax.set_xlabel("Time")
        ax.set_ylabel(objective_display_name(objective))
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        save_figure(
            fig,
            output_dir / f"{_safe_name(objective)}_over_time.png",
            dpi=200,
        )


def plot_objectives_total(
    objective_totals: pd.DataFrame,
    output_dir: Path,
    *,
    secondary_axis_objectives: list[str] | None = None,
) -> None:
    """Bar plot of objectives total."""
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

    if secondary_axis_objectives is None:
        secondary_axis_objectives = [
            objective
            for objective in objective_columns
            if "disease" in objective.lower() or "pressure" in objective.lower()
        ]
    else:
        secondary_axis_objectives = [
            objective
            for objective in secondary_axis_objectives
            if objective in objective_columns
        ]

    primary_axis_objectives = [
        objective
        for objective in objective_columns
        if objective not in secondary_axis_objectives
    ]
    plotted_objectives = primary_axis_objectives + secondary_axis_objectives

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()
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
        ax_right.set_ylabel(
            ", ".join(
                objective_display_name(objective)
                for objective in secondary_axis_objectives
            )
            + " objective value"
        )

    ax.set_xticks(x + width * (len(objective_totals) - 1) / 2)
    ax.set_xticklabels(
        [objective_display_name(obj) for obj in plotted_objectives],
        rotation=45,
        ha="right",
    )
    ax.grid(True, alpha=0.25, axis="y")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=len(objective_totals),
    )

    fig.tight_layout()
    suffix = (
        "_with_"
        + "_".join(_safe_name(objective) for objective in secondary_axis_objectives)
        if secondary_axis_objectives
        else ""
    )
    save_figure(
        fig,
        output_dir / f"total_objectives{suffix}.png",
        dpi=200,
    )
    if secondary_axis_objectives:
        save_figure(fig, output_dir / "total_objectives.png", dpi=200)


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
        fig = Figure(figsize=(6, 5))
        ax = fig.subplots()
    else:
        fig = ax.get_figure()
    image = ax.imshow(matrix, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(x_values)), labels=x_values)
    ax.set_yticks(range(len(y_values)), labels=y_values)
    ax.set_xlabel(state_variable_display_name(x_dimension))
    ax.set_ylabel(state_variable_display_name(y_dimension))
    del title, field_param
    cbar_actions = [action for action in visible_actions if action in action_to_code]
    cbar = fig.colorbar(
        image, ax=ax, ticks=[action_to_code[action] for action in cbar_actions]
    )
    cbar.ax.set_yticklabels(cbar_actions)
    cbar.set_label("Selected crop")
    if output_path is not None:
        fig.tight_layout()
        save_figure(fig, output_path, dpi=200)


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

    num_timesteps = len(frames_by_time)
    fig = Figure(figsize=(5 * num_timesteps, 4))
    axes = fig.subplots(1, num_timesteps)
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
    del title, field_param
    fig.tight_layout()
    save_figure(fig, output_path, dpi=150, bbox_inches="tight")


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


def _configured_pareto_label(row: pd.Series) -> str:
    break_years = _fixed_break_years(row)
    if row.get("policy_type") == "fixed_rotation" and break_years is not None:
        return fixed_rotation_math_label(break_years)
    return str(row.get("policy_name", "configured"))


def _plain_configured_pareto_label(row: pd.Series) -> str:
    break_years = _fixed_break_years(row)
    if row.get("policy_type") == "fixed_rotation" and break_years is not None:
        return fixed_rotation_plain_label(break_years)
    return str(row.get("policy_name", "configured"))


def _fixed_break_years(row: pd.Series) -> int | None:
    if pd.notna(row.get("break_years")):
        return int(row["break_years"])
    policy_name = str(row.get("policy_name", ""))
    match = re.search(r"fixed_rotation_(?:break_)?(\d+)", policy_name)
    if match:
        return int(match.group(1))
    match = re.search(r"break_(\d+)", policy_name)
    if match:
        return int(match.group(1))
    return None


def _pareto_policy_label_entry(
    row: pd.Series,
    *,
    plot_label: str,
    policy_kind: str,
    x_objective: str,
    y_objective: str,
) -> dict[str, Any]:
    return {
        "plot_label": plot_label,
        "policy_name": _json_value(row.get("policy_name")),
        "policy_type": policy_kind,
        "source_policy_type": _json_value(row.get("policy_type")),
        "objective_x": x_objective,
        "objective_y": y_objective,
        "x_value": _json_value(row.get(x_objective)),
        "y_value": _json_value(row.get(y_objective)),
        "break_years": _fixed_break_years(row),
        "scalarization": _row_scalarization(row) if policy_kind == "dynamic" else None,
    }


def _row_scalarization(row: pd.Series) -> dict[str, Any] | None:
    weights = {
        str(column).removeprefix("weight_"): _json_value(row.get(column))
        for column in row.index
        if str(column).startswith("weight_") and pd.notna(row.get(column))
    }
    scalarization: dict[str, Any] = {}
    if weights:
        scalarization["weights"] = weights
    if "lambda_weight" in row and pd.notna(row.get("lambda_weight")):
        scalarization["lambda_weight"] = _json_value(row.get("lambda_weight"))
    return scalarization or None


def _write_pareto_policy_labels(
    path: Path,
    *,
    objective_x: str,
    objective_y: str,
    labels: list[dict[str, Any]],
) -> None:
    payload = {
        "objective_x": objective_x,
        "objective_y": objective_y,
        "policies": labels,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _safe_name(value: str) -> str:
    return value.replace(" ", "_").replace("/", "_").lower()
