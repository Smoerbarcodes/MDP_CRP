"""Model configuration loading and MDP construction."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

from mdp_project.config.workflows import file_sha256, load_config_resolving_base
from mdp_project.core.actions import CropRegime
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import (
    FieldParameters,
    baseline_crop_rotation_parameters,
    with_initial_state,
)
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.models.nitrogen_limit_crop_rotation_mdp import (
    NitrogenLimitCropRotationMDP,
)
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.utils.config import ConfigDict
from mdp_project.utils.validation import validate_crop_rotation_parameters


def load_model_config(model_config_path: str | Path) -> ConfigDict:
    """Load and validate a concrete model configuration."""
    config = load_config_resolving_base(model_config_path)
    validate_model_config(config)
    config["_model_config_path"] = str(Path(model_config_path))
    config["_model_config_sha256"] = file_sha256(model_config_path)
    config["_model_implementation_sha256"] = _model_implementation_sha256(
        str(config.get("model_name", ""))
    )
    return config


def build_mdp_from_model_config(model_config_path: str | Path) -> FiniteHorizonMDP:
    """Build a concrete MDP from a model configuration file."""
    return build_mdp(load_model_config(model_config_path))


def build_mdp(config: ConfigDict) -> FiniteHorizonMDP[Any, Any]:
    """Build the requested MDP from a validated model configuration."""
    model_name = str(config.get("model_name", "toy_mdp"))
    horizon = int(_config_value(config, "horizon", "mdp", 2))
    discount_factor = float(_config_value(config, "discount_factor", "mdp", 1.0))

    if model_name == "toy_mdp":
        return ToyMDP(horizon=horizon, discount_factor=discount_factor)
    crop_model_names = {"crop_rotation_mdp", "nitrogen_limit_crop_rotation_mdp"}
    if model_name not in crop_model_names:
        raise NotImplementedError(f"Model {model_name!r} is not implemented.")

    model_config = dict(config.get("model", {}))
    transition_config = dict(config.get("transition", {}))
    reward_config = dict(config.get("reward", {}))
    parameters = baseline_crop_rotation_parameters(
        num_fields=int(model_config["num_fields"]),
        z_levels=tuple(int(level) for level in model_config["z_levels"]),
        gamma_thresholds=tuple(
            float(threshold) for threshold in model_config["gamma_thresholds"]
        ),
        alpha_z=float(
            transition_config.get("alpha_z", model_config.get("alpha_z", 0.65))
        ),
        eta_z=float(transition_config.get("eta_z", model_config.get("eta_z", 2.0))),
        z_bar=int(model_config.get("z_bar", transition_config.get("z_bar", 0))),
        delta_1=float(transition_config.get("delta_1", 0.25)),
        delta_2=float(transition_config.get("delta_2", 1.0)),
        combine_environmental_inputs=bool(
            reward_config.get("combine_environmental_inputs", True)
        ),
    )
    parameters = _apply_sensitivity_parameter_overrides(parameters, config)

    initial_state_config = model_config.get("initial_state")
    if initial_state_config is not None:
        initial_state = CropRotationState.from_tuples(
            tuple(tuple(local_state) for local_state in initial_state_config)
        )
        parameters = with_initial_state(parameters, initial_state)

    validate_crop_rotation_parameters(parameters)
    if model_name == "nitrogen_limit_crop_rotation_mdp":
        nitrogen_limit = model_config.get(
            "nitrogen_limit",
            config.get("nitrogen_limit"),
        )
        if nitrogen_limit is None:
            raise ValueError(
                "Nitrogen-limit crop model requires model.nitrogen_limit."
            )
        return NitrogenLimitCropRotationMDP(
            horizon=horizon,
            discount_factor=discount_factor,
            parameters=parameters,
            nitrogen_limit=float(nitrogen_limit),
        )

    return CropRotationMDP(
        horizon=horizon,
        discount_factor=discount_factor,
        parameters=parameters,
    )


def _model_implementation_sha256(model_name: str) -> str:
    """Hash source files that define crop-rotation model semantics."""
    import hashlib

    project_package = Path(__file__).resolve().parents[1]
    source_paths = [
        project_package / "models" / "crop_rotation_params.py",
        project_package / "models" / "crop_rotation_mdp.py",
        project_package / "rewards" / "reward_builder.py",
        project_package / "transitions" / "transition_builder.py",
        project_package / "solvers" / "backward_induction.py",
        project_package / "solvers" / "multiobjective_backward_induction.py",
    ]
    if model_name == "nitrogen_limit_crop_rotation_mdp":
        source_paths.append(
            project_package / "models" / "nitrogen_limit_crop_rotation_mdp.py"
        )
    digest = hashlib.sha256()
    for path in source_paths:
        digest.update(path.relative_to(project_package).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _apply_sensitivity_parameter_overrides(
    parameters: Any,
    config: ConfigDict,
) -> Any:
    """Apply optional config-level parameter variants used by sensitivity runs."""
    model_config = dict(config.get("model", {}))
    transition_config = dict(config.get("transition", {}))
    reward_config = dict(config.get("reward", {}))

    parameters = _apply_field_parameter_overrides(parameters, model_config)
    parameters = _apply_infection_matrix_override(parameters, transition_config)
    parameters = _apply_infection_matrix_multiplier(parameters, transition_config)
    parameters = _apply_disease_probability_overrides(parameters, transition_config)
    parameters = _apply_production_response_overrides(parameters, reward_config)
    parameters = _apply_production_table_overrides(parameters, reward_config)
    return parameters


def _apply_field_parameter_overrides(
    parameters: Any,
    model_config: dict[str, Any],
) -> Any:
    field_areas = model_config.get("field_areas")
    field_efficiencies = model_config.get("field_efficiencies")
    area_multiplier = float(model_config.get("field_area_multiplier", 1.0))
    efficiency_multiplier = float(
        model_config.get("field_efficiency_multiplier", 1.0)
    )
    area_multipliers = model_config.get("field_area_multipliers")
    efficiency_multipliers = model_config.get("field_efficiency_multipliers")
    if (
        area_multiplier == 1.0
        and efficiency_multiplier == 1.0
        and area_multipliers is None
        and efficiency_multipliers is None
        and field_areas is None
        and field_efficiencies is None
    ):
        return parameters

    fields = parameters.structural.field_parameters
    if area_multipliers is None:
        area_multipliers = [area_multiplier] * len(fields)
    if efficiency_multipliers is None:
        efficiency_multipliers = [efficiency_multiplier] * len(fields)
    if len(area_multipliers) != len(fields) or len(efficiency_multipliers) != len(
        fields
    ):
        raise ValueError("Field parameter multiplier lengths must match num_fields.")
    if field_areas is not None and len(field_areas) != len(fields):
        raise ValueError("model.field_areas length must match num_fields.")
    if field_efficiencies is not None and len(field_efficiencies) != len(fields):
        raise ValueError("model.field_efficiencies length must match num_fields.")

    field_parameters = tuple(
        FieldParameters(
            area=float(field_areas[index])
            if field_areas is not None
            else field.area * float(area_scale),
            efficiency=float(field_efficiencies[index])
            if field_efficiencies is not None
            else field.efficiency * float(efficiency_scale),
        )
        for index, (field, area_scale, efficiency_scale) in enumerate(
            zip(
            fields,
            area_multipliers,
            efficiency_multipliers,
            strict=True,
            )
        )
    )
    return replace(
        parameters,
        structural=replace(
            parameters.structural,
            field_parameters=field_parameters,
        ),
    )


def _apply_infection_matrix_override(
    parameters: Any,
    transition_config: dict[str, Any],
) -> Any:
    configured_matrix = transition_config.get("infection_matrix")
    if configured_matrix is None:
        return parameters
    matrix = tuple(
        tuple(float(value) for value in row) for row in configured_matrix
    )
    return replace(
        parameters,
        health=replace(parameters.health, infection_matrix=matrix),
    )


def _apply_infection_matrix_multiplier(
    parameters: Any,
    transition_config: dict[str, Any],
) -> Any:
    multiplier = float(transition_config.get("infection_matrix_multiplier", 1.0))
    if multiplier == 1.0:
        return parameters
    infection_matrix = tuple(
        tuple(min(1.0, max(0.0, value * multiplier)) for value in row)
        for row in parameters.health.infection_matrix
    )
    return replace(
        parameters,
        health=replace(parameters.health, infection_matrix=infection_matrix),
    )


def _apply_disease_probability_overrides(
    parameters: Any,
    transition_config: dict[str, Any],
) -> Any:
    local_carryover = parameters.health.local_carryover
    spatial_probabilities = parameters.health.spatial_probabilities

    if transition_config.get("local_carryover"):
        local_carryover = _parse_local_carryover_rows(
            transition_config["local_carryover"]
        )
    if transition_config.get("spatial_probabilities"):
        spatial_probabilities = {
            str(name): _probability_vector(
                values,
                context=f"spatial_probabilities.{name}",
            )
            for name, values in dict(
                transition_config["spatial_probabilities"]
            ).items()
        }
    if (
        local_carryover is parameters.health.local_carryover
        and spatial_probabilities is parameters.health.spatial_probabilities
    ):
        return parameters
    return replace(
        parameters,
        health=replace(
            parameters.health,
            local_carryover=local_carryover,
            spatial_probabilities=spatial_probabilities,
        ),
    )


def _apply_production_response_overrides(
    parameters: Any,
    reward_config: dict[str, Any],
) -> Any:
    rotation_multiplier = float(reward_config.get("rotation_penalty_multiplier", 1.0))
    health_multiplier = float(reward_config.get("health_penalty_multiplier", 1.0))
    if rotation_multiplier == 1.0 and health_multiplier == 1.0:
        return parameters

    production = parameters.production
    rotation_response = production.rotation_response
    health_factor = production.health_factor
    if rotation_multiplier != 1.0:
        rotation_response = _scale_penalty_response(
            rotation_response,
            CropRegime.POTATO,
            rotation_multiplier,
        )
    if health_multiplier != 1.0:
        health_factor = _scale_penalty_response(
            health_factor,
            CropRegime.POTATO,
            health_multiplier,
        )
    return replace(
        parameters,
        production=replace(
            production,
            rotation_response=rotation_response,
            health_factor=health_factor,
        ),
    )


def _scale_penalty_response(
    response: Any,
    crop: CropRegime,
    multiplier: float,
) -> Any:
    updated = {regime: dict(values) for regime, values in response.items()}
    updated[crop] = {
        level: min(1.0, max(0.0, 1.0 - multiplier * (1.0 - float(value))))
        for level, value in updated[crop].items()
    }
    return updated


def _apply_production_table_overrides(
    parameters: Any,
    reward_config: dict[str, Any],
) -> Any:
    production_config = dict(reward_config.get("production", {}))
    if not production_config:
        return parameters

    production = parameters.production
    replacements: dict[str, Any] = {}
    simple_tables = [
        "baseline_yield",
        "output_price",
        "variable_cost",
        "nitrogen",
        "fungicide",
    ]
    nested_tables = [
        "rotation_response",
        "health_factor",
        "nitrogen_adjustment",
        "fungicide_adjustment",
        "leaching_rate",
    ]
    for table_name in simple_tables:
        if table_name in production_config:
            current = getattr(production, table_name)
            replacements[table_name] = _update_crop_table(
                current,
                production_config[table_name],
            )
    for table_name in nested_tables:
        if table_name in production_config:
            current = getattr(production, table_name)
            replacements[table_name] = _update_nested_crop_table(
                current,
                production_config[table_name],
            )
    if "environmental_costs" in production_config:
        replacements["environmental_costs"] = {
            **production.environmental_costs,
            **{
                key: float(value)
                for key, value in production_config["environmental_costs"].items()
            },
        }

    if not replacements:
        return parameters
    return replace(parameters, production=replace(production, **replacements))


def _parse_local_carryover_rows(
    rows: Any,
) -> dict[tuple[int, int, CropRegime], tuple[float, ...]]:
    table: dict[tuple[int, int, CropRegime], tuple[float, ...]] = {}
    for row in rows:
        row_dict = dict(row)
        key = (
            int(row_dict["z"]),
            int(row_dict["q"]),
            CropRegime(str(row_dict["crop"])),
        )
        table[key] = _probability_vector(
            row_dict["probabilities"],
            context=f"local_carryover z={key[0]} q={key[1]} crop={key[2].value}",
        )
    return table


def _probability_vector(values: Any, *, context: str) -> tuple[float, ...]:
    probabilities = tuple(float(value) for value in values)
    total = sum(probabilities)
    if any(value < -1e-9 for value in probabilities):
        raise ValueError(f"{context} contains negative probabilities.")
    if abs(total - 1.0) <= 1e-9:
        return probabilities
    if abs(total - 1.0) <= 0.15:
        warnings.warn(
            f"{context} probabilities sum to {total:.12f}; normalizing.",
            stacklevel=2,
        )
        return tuple(value / total for value in probabilities)
    raise ValueError(f"{context} probabilities must sum to one; got {total:.12f}.")


def _update_crop_table(current: Any, updates: Any) -> Any:
    table = dict(current)
    for crop, value in dict(updates).items():
        table[CropRegime(str(crop))] = float(value)
    return table


def _update_nested_crop_table(current: Any, updates: Any) -> Any:
    table = {crop: dict(values) for crop, values in current.items()}
    for crop, values in dict(updates).items():
        crop_key = CropRegime(str(crop))
        table[crop_key].update(
            {int(level): float(value) for level, value in dict(values).items()}
        )
    return table


def validate_model_config(config: dict[str, Any]) -> None:
    """Validate fields required by the current model builder."""
    if not config.get("model_name"):
        raise ValueError("Model config must define 'model_name'.")
    if "horizon" not in config:
        raise ValueError("Model config must define 'horizon'.")
    if "discount_factor" not in config:
        raise ValueError("Model config must define 'discount_factor'.")
    if str(config["model_name"]) in {
        "crop_rotation_mdp",
        "nitrogen_limit_crop_rotation_mdp",
    }:
        model = dict(config.get("model", {}))
        required = ("num_fields", "z_levels", "gamma_thresholds", "initial_state")
        missing = [key for key in required if key not in model]
        if missing:
            raise ValueError(
                f"Crop model config is missing required model keys: {missing}."
            )
        z_levels = tuple(model["z_levels"])
        gamma_thresholds = tuple(model["gamma_thresholds"])
        if len(z_levels) != len(gamma_thresholds) + 1:
            raise ValueError(
                "model.z_levels must contain exactly one more value than "
                "model.gamma_thresholds."
            )
        if sorted(z_levels) != list(z_levels):
            raise ValueError("model.z_levels must be sorted.")
        if sorted(gamma_thresholds) != list(gamma_thresholds):
            raise ValueError("model.gamma_thresholds must be sorted.")
        if len(model["initial_state"]) != int(model["num_fields"]):
            raise ValueError("model.initial_state length must match model.num_fields.")
        if str(config["model_name"]) == "nitrogen_limit_crop_rotation_mdp":
            if model.get("nitrogen_limit", config.get("nitrogen_limit")) is None:
                raise ValueError(
                    "Nitrogen-limit crop model requires model.nitrogen_limit."
                )
    if not config.get("default_evaluation_objectives"):
        raise ValueError("Model config must define default_evaluation_objectives.")


def _config_value(
    config: ConfigDict,
    key: str,
    section: str,
    default: Any,
) -> Any:
    if key in config:
        return config[key]
    return config.get(section, {}).get(key, default)
