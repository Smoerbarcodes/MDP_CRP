"""Shared loading, path, validation, and scalarization workflow helpers."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path
from typing import Any

from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)
from mdp_project.utils.config import ConfigDict, load_config, load_config_with_base

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPOSITORY_ROOT / "configs"
GENERAL_OUTPUTS = REPOSITORY_ROOT / "outputs"
GENERATED_POLICIES = REPOSITORY_ROOT / "policies" / "generated"


def run_directory(root: str | Path, name: str) -> Path:
    """Join an output root and a single run name without permitting path escapes."""
    if not name or name in {".", ".."} or any(char in name for char in "/\\:"):
        raise ValueError(f"Run name must be a single directory name: {name!r}")
    root = Path(root).resolve()
    target = root / name
    if target.resolve().parent != root:
        raise ValueError(f"Run directory must stay inside {root}")
    return target


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve relative input paths against their configuration directory."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (Path(base_dir) if base_dir is not None else Path.cwd()) / candidate


def load_config_resolving_base(config_path: str | Path) -> ConfigDict:
    """Load YAML and resolve an optional ``base_config`` key."""
    path = Path(config_path)
    raw_config = load_config(path)
    base_config = raw_config.get("base_config")
    if base_config is None:
        return raw_config
    return load_config_with_base(path, resolve_path(base_config, path.parent))


def file_sha256(path: str | Path) -> str:
    """Return a SHA-256 hash of a file's raw bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workflow_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """Return a required top-level workflow section."""
    section = dict(config.get(section_name, {}))
    if not section:
        raise ValueError(f"Missing required top-level '{section_name}' section.")
    return section


def require_model_config_path(config: dict[str, Any]) -> str:
    """Read the required model configuration path from a workflow config."""
    path = config.get("model_config_path")
    if not path:
        raise ValueError("Workflow config must define model_config_path.")
    return str(path)


def scalarization_from_section(
    section: dict[str, Any],
    *,
    default_name: str = "weighted_sum",
) -> WeightedSumScalarization:
    """Build a weighted-sum scalarization from a workflow section."""
    scalarization = dict(section.get("scalarization", {}))
    if not scalarization:
        raise ValueError("Missing scalarization section.")
    if scalarization.get("type", "weighted_sum") != "weighted_sum":
        raise ValueError("Only weighted_sum scalarization is currently supported.")
    objectives = list(scalarization.get("objectives", ()))
    weights = scalarization.get("weights")
    if not objectives:
        raise ValueError("Scalarization must define objectives.")
    if weights is None:
        raise ValueError("Scalarization must define weights.")
    if isinstance(weights, dict):
        weight_map = {objective: float(weights[objective]) for objective in objectives}
    else:
        if len(weights) != len(objectives):
            raise ValueError(
                "Scalarization weight length must match objective length: "
                f"{len(weights)} != {len(objectives)}."
            )
        weight_map = dict(
            zip(objectives, (float(weight) for weight in weights), strict=True)
        )
    return WeightedSumScalarization(
        name=str(scalarization.get("name", default_name)),
        weights=weight_map,
        component_discounts=dict(scalarization.get("component_discounts", {})),
    )


def evaluation_objectives(
    section: dict[str, Any],
    model_config: dict[str, Any],
) -> list[str]:
    """Read independent evaluation objectives."""
    objectives = list(
        section.get(
            "evaluation_objectives",
            section.get(
                "objectives",
                model_config.get("default_evaluation_objectives", ()),
            ),
        )
    )
    if not objectives:
        raise ValueError("Evaluation objectives must be configured.")
    return objectives


def validate_policy_config(policy_config: dict[str, Any]) -> None:
    """Validate a single policy specification."""
    policy_type = policy_config.get("type")
    if policy_type == "saved_artifact":
        if not policy_config.get("path"):
            raise ValueError("saved_artifact policy requires path.")
        return
    if policy_type == "fixed_rotation":
        required = ["break_years", "potato_crop", "wheat_crop"]
        missing = [key for key in required if key not in policy_config]
        if missing:
            raise ValueError(f"fixed_rotation policy missing required keys: {missing}.")
        return
    if policy_type == "myopic":
        scalarization_from_section(policy_config, default_name="myopic")
        return
    raise ValueError(f"Unknown policy type: {policy_type!r}.")


def validate_heatmap_config(
    heatmap_config: dict[str, Any],
    *,
    horizon: int,
    num_fields: int | None,
) -> None:
    """Validate heatmap time and field selections when configured."""
    for time in heatmap_config.get("time_steps", []):
        if int(time) < 0 or int(time) >= horizon:
            raise ValueError(f"Heatmap time step {time} is outside horizon {horizon}.")
    if num_fields is None:
        return
    for field in heatmap_config.get("selected_fields", []):
        if int(field) < 0 or int(field) >= num_fields:
            raise ValueError(f"Heatmap field {field} is outside 0..{num_fields - 1}.")


def pareto_scalarizations_from_config(
    pareto_config: dict[str, Any],
) -> list[WeightedSumScalarization]:
    """Generate deterministic scalarizations from Pareto configuration."""
    scalarizations = dict(pareto_config.get("scalarizations", {}))
    mode = scalarizations.get("mode", "explicit")
    objective_names = list(scalarizations.get("objective_names", ()))
    if not objective_names:
        raise ValueError("Pareto scalarizations must define objective_names.")

    if mode == "dichotomic":
        if len(objective_names) != 2:
            raise ValueError("Dichotomic Pareto search requires two objective_names.")
        signs = {
            **dict(pareto_config.get("objective_directions", {})),
            **dict(scalarizations.get("signs", {})),
        }
        endpoint_weights = (
            (1.0, 0.0),
            (0.0, 1.0),
        )
        names = (
            f"{objective_names[0]}_only",
            f"{objective_names[1]}_only",
        )
        return [
            WeightedSumScalarization(
                name=name,
                weights={
                    objective: (
                        -float(weight)
                        if signs.get(objective, "maximize") == "minimize"
                        else float(weight)
                    )
                    for objective, weight in zip(
                        objective_names,
                        weights,
                        strict=True,
                    )
                },
            )
            for name, weights in zip(names, endpoint_weights, strict=True)
        ]

    if mode == "explicit":
        rows = scalarizations.get("weights", [])
        result = []
        for index, row in enumerate(rows):
            name = f"scalarization_{index:03d}"
            values = row
            if isinstance(row, dict):
                name = str(row.get("name", name))
                values = row.get("values", row.get("weights"))
            if values is None or len(values) != len(objective_names):
                raise ValueError(
                    "Pareto scalarization weight length must match objective length."
                )
            result.append(
                WeightedSumScalarization(
                    name=name,
                    weights=dict(zip(objective_names, map(float, values), strict=True)),
                )
            )
        if not result:
            raise ValueError("Explicit Pareto scalarizations require weights.")
        return result

    if mode == "simplex_grid":
        grid_step = float(scalarizations.get("grid_step", 0.5))
        if grid_step <= 0.0 or grid_step > 1.0:
            raise ValueError("simplex_grid grid_step must be in (0, 1].")
        signs = dict(scalarizations.get("signs", {}))
        levels = [round(i * grid_step, 10) for i in range(int(1 / grid_step) + 1)]
        result = []
        for weights in product(levels, repeat=len(objective_names)):
            if abs(sum(weights) - 1.0) > 1e-9:
                continue
            signed_weights = {
                objective: (
                    -float(weight)
                    if signs.get(objective, "maximize") == "minimize"
                    else float(weight)
                )
                for objective, weight in zip(objective_names, weights, strict=True)
            }
            name = "grid_" + "_".join(f"{abs(value):.2f}" for value in weights)
            result.append(WeightedSumScalarization(name=name, weights=signed_weights))
        return result

    raise ValueError(f"Unknown Pareto scalarization mode: {mode!r}.")


def validate_objective_pairs(
    pairs: list[list[str]],
    objectives: list[str],
) -> None:
    """Validate configured objective pairs."""
    objective_set = set(objectives)
    for pair in pairs:
        if len(pair) != 2 or not set(pair) <= objective_set:
            raise ValueError(f"Invalid objective pair {pair!r} for {objectives!r}.")
