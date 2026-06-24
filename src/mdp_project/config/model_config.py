"""Model configuration loading and MDP construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mdp_project.config.workflows import file_sha256, load_config_resolving_base
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.models.crop_rotation_params import (
    baseline_crop_rotation_parameters,
    with_initial_state,
)
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.utils.config import ConfigDict
from mdp_project.utils.validation import validate_crop_rotation_parameters


def load_model_config(model_config_path: str | Path) -> ConfigDict:
    """Load and validate a concrete model configuration."""
    config = load_config_resolving_base(model_config_path)
    validate_model_config(config)
    config["_model_config_path"] = str(Path(model_config_path))
    config["_model_config_sha256"] = file_sha256(model_config_path)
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
    if model_name != "crop_rotation_mdp":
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

    initial_state_config = model_config.get("initial_state")
    if initial_state_config is not None:
        initial_state = CropRotationState.from_tuples(
            tuple(tuple(local_state) for local_state in initial_state_config)
        )
        parameters = with_initial_state(parameters, initial_state)

    validate_crop_rotation_parameters(parameters)
    return CropRotationMDP(
        horizon=horizon,
        discount_factor=discount_factor,
        parameters=parameters,
    )


def validate_model_config(config: dict[str, Any]) -> None:
    """Validate fields required by the current model builder."""
    if not config.get("model_name"):
        raise ValueError("Model config must define 'model_name'.")
    if "horizon" not in config:
        raise ValueError("Model config must define 'horizon'.")
    if "discount_factor" not in config:
        raise ValueError("Model config must define 'discount_factor'.")
    if str(config["model_name"]) == "crop_rotation_mdp":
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
