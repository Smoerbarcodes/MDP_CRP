"""Plot saved Pareto-front policy evaluations without re-optimizing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from mdp_project.analysis.plot_style import (
    fixed_rotation_math_label,
    fixed_rotation_plain_label,
    objective_axis_label,
    save_figure,
)
from mdp_project.config.workflows import (
    load_config_resolving_base,
    resolve_path,
    workflow_section,
)

OBJECTIVE_ALIASES = {
    "disease": "high_pressure_count",
    "pressure": "high_pressure_count",
    "profit": "gross_margin",
}
DEFAULT_OBJECTIVE_DIRECTIONS = {
    "gross_margin": "maximize",
    "environmental_input": "minimize",
    "high_pressure_count": "minimize",
    "nitrogen": "minimize",
    "fungicide": "minimize",
}
PLOT_COLORS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#B279A2",
    "#E45756",
    "#72B7B2",
    "#6B7280",
]
FIXED_ROTATION_COLOR = "#D62728"


def plot_saved_pareto_fronts(
    config_path: str | Path, *, output_dir: Path, data_root: Path
) -> dict[str, Any]:
    """Plot already-solved Pareto policies from saved CSV outputs."""
    config_path = Path(config_path)
    workflow_config = load_config_resolving_base(config_path)
    plot_config = workflow_section(workflow_config, "saved_pareto_plot")

    objective_pair = _objective_pair(plot_config)
    objective_directions = {
        **DEFAULT_OBJECTIVE_DIRECTIONS,
        **{
            _objective_name(name): str(direction)
            for name, direction in dict(
                plot_config.get("objective_directions", {})
            ).items()
        },
    }
    include_fixed_rotations = bool(plot_config.get("include_fixed_rotations", True))
    annotate_policies = bool(plot_config.get("annotate_policies", False))
    output_dir.mkdir(parents=True, exist_ok=True)

    fronts = [
        _load_front(
            dict(front_config),
            base_dir=data_root,
            objective_pair=objective_pair,
            include_fixed_rotations=include_fixed_rotations,
        )
        for front_config in plot_config.get("fronts", ())
    ]
    if not fronts:
        raise ValueError("saved_pareto_plot.fronts must define at least one front.")

    plot_points = pd.concat(
        [front["plot_points"] for front in fronts],
        ignore_index=True,
        sort=False,
    )

    plot_data_path = output_dir / "saved_pareto_plot_data.csv"
    plot_points.to_csv(plot_data_path, index=False)
    output_stem = str(plot_config["output_stem"])
    figure_path = output_dir / f"{output_stem}.png"
    _plot_fronts(
        fronts=fronts,
        objective_pair=objective_pair,
        objective_directions=objective_directions,
        output_path=figure_path,
        annotate_policies=annotate_policies,
    )
    labels_path = figure_path.with_name(f"{figure_path.stem}_policy_labels.json")

    metadata = {
        "output_directory": str(output_dir),
        "figure_path": str(figure_path),
        "policy_labels_path": str(labels_path),
        "plot_data_path": str(plot_data_path),
        "objective_pair": list(objective_pair),
        "include_fixed_rotations": include_fixed_rotations,
        "fronts": [
            {
                "front_id": front["front_id"],
                "display_name": front["display_name"],
                "pareto_points_path": str(front["pareto_points_path"]),
                "fixed_rotations_path": str(front["fixed_rotations_path"])
                if front["fixed_rotations_path"]
                else None,
                "num_optimized_points": int(
                    (front["plot_points"]["policy_type"] == "optimized").sum()
                ),
                "num_benchmark_points": int(
                    (front["plot_points"]["policy_type"] != "optimized").sum()
                ),
            }
            for front in fronts
        ],
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _load_front(
    front_config: dict[str, Any],
    *,
    base_dir: Path,
    objective_pair: tuple[str, str],
    include_fixed_rotations: bool,
) -> dict[str, Any]:
    front_id = str(front_config["front_id"])
    display_name = str(front_config.get("display_name", front_id))
    data_dir = front_config.get("data_dir") or front_config.get("pareto_dir")
    resolved_data_dir = resolve_path(data_dir, base_dir) if data_dir else None
    pareto_points_path = _configured_path(
        front_config,
        "pareto_points_path",
        resolved_data_dir,
        "pareto_points.csv",
        base_dir,
        required=True,
    )
    fixed_rotations_path = _configured_path(
        front_config,
        "fixed_rotations_path",
        resolved_data_dir,
        "fixed_rotation_evaluations.csv",
        base_dir,
        required=False,
    )
    pareto_points = _read_points(
        pareto_points_path,
        front_id=front_id,
        display_name=display_name,
        objective_pair=objective_pair,
        default_policy_type="optimized",
    )
    frames = [pareto_points]
    if include_fixed_rotations and fixed_rotations_path:
        frames.append(
            _read_points(
                fixed_rotations_path,
                front_id=front_id,
                display_name=display_name,
                objective_pair=objective_pair,
                default_policy_type="fixed_rotation",
            )
        )
    plot_points = pd.concat(frames, ignore_index=True, sort=False)

    return {
        "front_id": front_id,
        "display_name": display_name,
        "pareto_points_path": pareto_points_path,
        "fixed_rotations_path": fixed_rotations_path,
        "plot_points": plot_points,
    }


def _read_points(
    path: Path,
    *,
    front_id: str,
    display_name: str,
    objective_pair: tuple[str, str],
    default_policy_type: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [objective for objective in objective_pair if objective not in frame]
    if missing:
        raise ValueError(f"{path} is missing objective columns: {missing}.")
    if "policy_name" not in frame:
        raise ValueError(f"{path} must contain a policy_name column.")
    if "policy_type" not in frame:
        frame["policy_type"] = default_policy_type

    x_objective, y_objective = objective_pair
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        original_policy_id = str(row["policy_name"])
        point_row = {
            "front_id": front_id,
            "front_display_name": display_name,
            "policy_id": f"{front_id}:{original_policy_id}",
            "original_policy_id": original_policy_id,
            "policy_name": original_policy_id,
            "policy_type": row.get("policy_type", default_policy_type),
            "objective_x": x_objective,
            "objective_y": y_objective,
            "x_value": row[x_objective],
            "y_value": row[y_objective],
        }
        point_row.update(_scalarization_columns(row))
        if pd.notna(row.get("break_years")):
            point_row["break_years"] = row.get("break_years")
        rows.append(point_row)
    return pd.DataFrame(rows)


def _plot_fronts(
    *,
    fronts: list[dict[str, Any]],
    objective_pair: tuple[str, str],
    objective_directions: dict[str, str],
    output_path: Path,
    annotate_policies: bool,
) -> None:

    del annotate_policies
    x_objective, y_objective = objective_pair
    fig = Figure(figsize=(7.5, 5.25))
    ax = fig.subplots()
    label_entries: list[dict[str, Any]] = []
    dynamic_index = 1
    for index, front in enumerate(fronts):
        color = PLOT_COLORS[index % len(PLOT_COLORS)]
        points = front["plot_points"]
        optimized = points[points["policy_type"] == "optimized"].sort_values(
            "x_value"
        ).copy()
        benchmarks = points[points["policy_type"] != "optimized"].copy()
        if not optimized.empty:
            labels = [
                f"pi_{i}"
                for i in range(dynamic_index, dynamic_index + len(optimized))
            ]
            optimized["plot_label"] = optimized.get("shared_label", labels)
            dynamic_index += len(optimized)
        if not benchmarks.empty:
            benchmarks["plot_label"] = [
                _fixed_rotation_label(row) for _, row in benchmarks.iterrows()
            ]
            if "shared_label" in benchmarks:
                benchmarks["plot_label"] = benchmarks["shared_label"]
        if not optimized.empty:
            ax.plot(
                optimized["x_value"],
                optimized["y_value"],
                color=color,
                linewidth=1.5,
                alpha=0.9,
                label=front["display_name"],
            )
            ax.scatter(
                optimized["x_value"],
                optimized["y_value"],
                s=54,
                color=color,
                edgecolor="black",
                linewidth=0.35,
            )
            _annotate_points(ax, optimized)
            label_entries.extend(
                _policy_label_entry(row, "dynamic")
                for _, row in optimized.iterrows()
            )
        if not benchmarks.empty:
            ax.scatter(
                benchmarks["x_value"],
                benchmarks["y_value"],
                s=70,
                marker="D",
                color="none",
                edgecolor=FIXED_ROTATION_COLOR,
                linewidth=1.2,
                label=f"{front['display_name']} fixed rotations",
            )
            _annotate_points(ax, benchmarks)
            label_entries.extend(
                _policy_label_entry(row, "fixed") for _, row in benchmarks.iterrows()
            )

    ax.set_xlabel(objective_axis_label(x_objective, objective_directions))
    ax.set_ylabel(objective_axis_label(y_objective, objective_directions))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, output_path, dpi=200)
    _write_policy_labels(
        output_path.with_name(f"{output_path.stem}_policy_labels.json"),
        objective_x=x_objective,
        objective_y=y_objective,
        labels=label_entries,
    )


def _annotate_points(ax: Any, points: pd.DataFrame) -> None:
    for _, row in points.iterrows():
        ax.annotate(
            _math_plot_label(str(row["plot_label"])),
            (row["x_value"], row["y_value"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=6,
        )


def _policy_label_entry(row: pd.Series, policy_kind: str) -> dict[str, Any]:
    return {
        "plot_label": _json_value(row.get("plot_label")),
        "front_id": _json_value(row.get("front_id")),
        "front_display_name": _json_value(row.get("front_display_name")),
        "policy_name": _json_value(row.get("policy_name")),
        "original_policy_id": _json_value(row.get("original_policy_id")),
        "policy_type": policy_kind,
        "source_policy_type": _json_value(row.get("policy_type")),
        "objective_x": _json_value(row.get("objective_x")),
        "objective_y": _json_value(row.get("objective_y")),
        "x_value": _json_value(row.get("x_value")),
        "y_value": _json_value(row.get("y_value")),
        "break_years": _fixed_break_years(row),
        "scalarization": _row_scalarization(row) if policy_kind == "dynamic" else None,
    }


def _write_policy_labels(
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


def _math_plot_label(label: str) -> str:
    if label.startswith("pi_"):
        return rf"$\pi_{{{label.removeprefix('pi_')}}}$"
    if label.startswith("f_"):
        return fixed_rotation_math_label(int(label.removeprefix("f_")))
    if label.startswith("hat_pi_"):
        return fixed_rotation_math_label(int(label.removeprefix("hat_pi_")))
    return label


def _fixed_rotation_label(row: pd.Series) -> str:
    break_years = _fixed_break_years(row)
    if break_years is not None:
        return fixed_rotation_plain_label(break_years)
    return str(row.get("policy_name", "fixed_rotation"))


def _fixed_break_years(row: pd.Series) -> int | None:
    if pd.notna(row.get("break_years")):
        return int(row["break_years"])
    policy_name = str(row.get("policy_name", row.get("original_policy_id", "")))
    match = re.search(r"fixed_rotation_(?:break_)?(\d+)", policy_name)
    if match:
        return int(match.group(1))
    match = re.search(r"break_(\d+)", policy_name)
    if match:
        return int(match.group(1))
    return None


def _scalarization_columns(row: pd.Series) -> dict[str, Any]:
    columns = {
        str(column): row.get(column)
        for column in row.index
        if str(column).startswith("weight_")
    }
    if "lambda_weight" in row:
        columns["lambda_weight"] = row.get("lambda_weight")
    return columns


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


def _configured_path(
    config: dict[str, Any],
    key: str,
    data_dir: Path | None,
    default_name: str,
    base_dir: Path,
    *,
    required: bool,
) -> Path | None:
    if config.get(key):
        path = resolve_path(config[key], base_dir)
        if required and not path.exists():
            raise FileNotFoundError(path)
        return path if path.exists() else None
    if data_dir:
        path = data_dir / default_name
        if path.exists():
            return path
        if required:
            raise FileNotFoundError(path)
    if required:
        raise ValueError(f"Front config must define {key!r} or data_dir/pareto_dir.")
    return None


def _objective_pair(config: dict[str, Any]) -> tuple[str, str]:
    raw = config.get("objective_pair", config.get("objectives"))
    if not raw or len(raw) != 2:
        raise ValueError("saved_pareto_plot must define exactly two objectives.")
    return (_objective_name(str(raw[0])), _objective_name(str(raw[1])))


def _objective_name(name: str) -> str:
    return OBJECTIVE_ALIASES.get(str(name), str(name))
