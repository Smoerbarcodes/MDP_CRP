"""Validate model and workflow configuration files."""

from __future__ import annotations

import argparse
from pathlib import Path

from mdp_project.config.model_config import load_model_config, validate_model_config
from mdp_project.config.workflows import (
    load_config_resolving_base,
    pareto_scalarizations_from_config,
    require_model_config_path,
    resolve_path,
    scalarization_from_section,
    validate_policy_config,
)


def validate_config(config_path: str | Path) -> str:
    """Validate a config and return its detected workflow type."""
    path = Path(config_path)
    config = load_config_resolving_base(path)
    if "model_name" in config:
        validate_model_config(config)
        return "model"

    model_config = load_model_config(
        resolve_path(require_model_config_path(config), path.parent)
    )
    del model_config
    if "solve" in config:
        scalarization_from_section(dict(config["solve"]))
        return "solve"
    if "evaluate" in config:
        validate_policy_config(dict(config["evaluate"]["policy"]))
        return "evaluate"
    if "compare" in config:
        for policy_config in config["compare"].get("policies", []):
            validate_policy_config(dict(policy_config))
        return "compare"
    if "pareto" in config:
        pareto_scalarizations_from_config(dict(config["pareto"]))
        return "pareto"
    raise ValueError("Could not detect config type.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Configuration file to validate.")
    args = parser.parse_args()
    workflow_type = validate_config(args.config)
    print(f"Valid {workflow_type} configuration: {args.config}")


if __name__ == "__main__":
    main()
