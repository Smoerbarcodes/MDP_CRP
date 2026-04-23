"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ConfigDict = dict[str, Any]


def load_config(path: str | Path) -> ConfigDict:
    """Load a YAML configuration file into a dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    return data


def deep_update(base: ConfigDict, overrides: ConfigDict) -> ConfigDict:
    """Return ``base`` recursively updated by ``overrides``."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):               #If both are dicts, recursively merge
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value                                                         #Otherwise, just overwrite
    return merged


def load_config_with_base(
    path: str | Path,
    base_path: str | Path | None = None,
) -> ConfigDict:
    """Load a config and optionally merge it over a base config."""
    config = load_config(path)
    if base_path is None:
        return config
    return deep_update(load_config(base_path), config)
