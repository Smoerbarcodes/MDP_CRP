"""Serialization utilities for solved policy artifacts."""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from mdp_project.core.policies import BasePolicy
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)
from mdp_project.utils.config import ConfigDict


@dataclass(frozen=True)
class PolicyArtifact:
    """Loaded solved-policy artifact and its metadata."""

    artifact_dir: Path
    policy: BasePolicy
    metadata: dict[str, Any]
    config_snapshot: ConfigDict
    value_function: dict[tuple[int, Any], float] | None = None
    q_values: dict[tuple[int, Any, Any], float] | None = None

    @property
    def scalarization(self) -> WeightedSumScalarization:
        """Return the scalarization used when solving the policy."""
        scalarization = self.metadata["scalarization"]
        return WeightedSumScalarization(
            name=str(scalarization["name"]),
            weights=dict(scalarization.get("weights", {})),
            component_discounts=dict(scalarization.get("component_discounts", {})),
        )


def save_pickle(path: Path, artifact: Any) -> None:
    """Serialize a policy or optional solver output in the existing format."""
    with path.open("wb") as file:
        pickle.dump(artifact, file)


def save_policy_artifact(
    *,
    artifact_dir: str | Path,
    policy: BasePolicy,
    scalarization: WeightedSumScalarization,
    objective_names: list[str],
    horizon: int,
    model_name: str,
    config: ConfigDict,
    run_name: str,
    model_config_path: str | None = None,
    model_config_sha256: str | None = None,
    model_implementation_sha256: str | None = None,
    solve_config_snapshot: dict[str, Any] | None = None,
    solver_metadata: dict[str, Any] | None = None,
    identity: dict[str, Any] | None = None,
    objective_value: float | None = None,
    value_function: dict[tuple[int, Any], float] | None = None,
    q_values: dict[tuple[int, Any, Any], float] | None = None,
) -> Path:
    """Save a solved policy and readable metadata."""
    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)

    save_pickle(artifact_path / "policy.pkl", policy)

    value_function_saved = value_function is not None
    value_function_path = artifact_path / "value_function.pkl"
    if value_function is not None:
        with value_function_path.open("wb") as file:
            pickle.dump(value_function, file)
    else:
        value_function_path.unlink(missing_ok=True)

    q_values_saved = q_values is not None
    q_values_path = artifact_path / "q_values.pkl"
    if q_values is not None:
        with q_values_path.open("wb") as file:
            pickle.dump(q_values, file)
    else:
        q_values_path.unlink(missing_ok=True)

    config_snapshot = dict(config)
    config_text = yaml.safe_dump(config_snapshot, sort_keys=True)
    (artifact_path / "config_snapshot.yaml").write_text(
        config_text,
        encoding="utf-8",
    )

    metadata = {
        **(identity or {}),
        "artifact_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "run_name": run_name,
        "model_name": model_name,
        "horizon": horizon,
        "discount_factor": config.get("discount_factor"),
        "model_config_path": model_config_path or config.get("_model_config_path"),
        "model_config_sha256": model_config_sha256
        or config.get("_model_config_sha256"),
        "model_implementation_sha256": model_implementation_sha256
        or config.get("_model_implementation_sha256"),
        "solve_config_snapshot": solve_config_snapshot or {},
        "solver_name": (solver_metadata or {}).get("solver")
        or (solve_config_snapshot or {}).get("solve", {}).get("solver_name"),
        "objective_names": objective_names,
        "objective_order": objective_names,
        "scalarization": {
            "name": scalarization.name,
            "weights": dict(scalarization.weights),
            "component_discounts": dict(scalarization.component_discounts),
        },
        "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
        "policy_class": f"{policy.__class__.__module__}.{policy.__class__.__name__}",
        "value_function_saved": value_function_saved,
        "q_values_saved": q_values_saved,
        "objective_value": objective_value,
        "solver_metadata": solver_metadata or {},
        "state_action_representation": {
            "policy_format": "pickle",
            "state_action_objects": "native_python_objects",
        },
    }
    (artifact_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return artifact_path


def load_policy_artifact(
    artifact_dir: str | Path,
    *,
    mdp: FiniteHorizonMDP | None = None,
    objective_names: list[str] | None = None,
    scalarization: WeightedSumScalarization | None = None,
    model_config: ConfigDict | None = None,
    model_config_sha256: str | None = None,
    model_implementation_sha256: str | None = None,
) -> PolicyArtifact:
    """Load a trusted policy pickle and its sibling metadata and config."""
    artifact_path = Path(artifact_dir)
    if artifact_path.is_dir() and artifact_path.parent.name == "evaluations":
        paper_evaluation_path = artifact_path / "evaluation.json"
    else:
        paper_evaluation_path = None
    metadata_path = artifact_path / "metadata.json"
    policy_path = artifact_path / "policy.pkl"
    if artifact_path.suffix == ".pkl" and not artifact_path.is_dir():
        policy_path = artifact_path
        artifact_path = artifact_path.parent
        metadata_path = artifact_path / "metadata.json"
    config_path = artifact_path / "config_snapshot.yaml"
    if paper_evaluation_path is not None and paper_evaluation_path.is_file():
        evaluation = json.loads(paper_evaluation_path.read_text(encoding="utf-8"))
        metadata = evaluation["artifact_metadata"]
        policy_path = artifact_path.parent.parent / "policy.pkl"
    else:
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing policy metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "hash_schema" in metadata and "artifact_version" not in metadata:
            raise ValueError(
                "Select the evaluation_path in a paper policy CSV "
                f"for {artifact_path}"
            )
    with policy_path.open("rb") as file:
        policy = pickle.load(file)
    if not isinstance(policy, BasePolicy):
        raise TypeError(f"Loaded object is not a BasePolicy: {type(policy)!r}")

    config_snapshot = (
        yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )
    value_function = _load_optional_pickle(artifact_path / "value_function.pkl")
    q_values = _load_optional_pickle(artifact_path / "q_values.pkl")

    artifact = PolicyArtifact(
        artifact_dir=artifact_path,
        policy=policy,
        metadata=metadata,
        config_snapshot=config_snapshot or {},
        value_function=value_function,
        q_values=q_values,
    )
    validate_policy_artifact(
        artifact,
        mdp=mdp,
        objective_names=objective_names,
        scalarization=scalarization,
        model_config=model_config,
        model_config_sha256=model_config_sha256,
        model_implementation_sha256=model_implementation_sha256,
    )
    return artifact


def validate_policy_artifact(
    artifact: PolicyArtifact,
    *,
    mdp: FiniteHorizonMDP | None = None,
    objective_names: list[str] | None = None,
    scalarization: WeightedSumScalarization | None = None,
    model_config: ConfigDict | None = None,
    model_config_sha256: str | None = None,
    model_implementation_sha256: str | None = None,
) -> None:
    """Raise a clear error if a loaded policy does not match expectations."""
    metadata = artifact.metadata
    if mdp is not None and int(metadata["horizon"]) != int(mdp.horizon):
        raise ValueError(
            "Policy artifact horizon does not match evaluation MDP: "
            f"{metadata['horizon']} != {mdp.horizon}."
        )
    if objective_names is not None and list(metadata["objective_names"]) != list(
        objective_names
    ):
        raise ValueError(
            "Policy artifact objective order does not match requested analysis: "
            f"{metadata['objective_names']} != {objective_names}."
        )
    if scalarization is not None:
        saved = artifact.scalarization
        if dict(saved.weights) != dict(scalarization.weights):
            raise ValueError("Policy artifact scalarization weights do not match.")
        if dict(saved.component_discounts) != dict(scalarization.component_discounts):
            raise ValueError(
                "Policy artifact scalarization component discounts do not match."
            )
    saved_model_hash = artifact.metadata.get("model_config_sha256")
    if model_config_sha256 is not None:
        if saved_model_hash != model_config_sha256:
            if model_config is None or not _semantically_same_model_config(
                artifact.config_snapshot,
                model_config,
            ):
                raise ValueError(
                    "Policy artifact model_config_sha256 does not match requested "
                    "model configuration: "
                    f"{saved_model_hash!r} != {model_config_sha256!r}."
                )
    saved_implementation_hash = artifact.metadata.get("model_implementation_sha256")
    if model_implementation_sha256 is not None:
        if saved_implementation_hash != model_implementation_sha256:
            raise ValueError(
                "Policy artifact model_implementation_sha256 does not match current "
                "model implementation: "
                f"{saved_implementation_hash!r} != {model_implementation_sha256!r}."
            )


def _load_optional_pickle(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("rb") as file:
        return pickle.load(file)


def _semantically_same_model_config(
    saved_config: dict[str, Any],
    requested_config: dict[str, Any],
) -> bool:
    """Return whether two configs build the same MDP.

    Reporting-only fields such as default evaluation objectives are intentionally
    ignored so old policy artifacts remain usable when comparison outputs change.
    """
    semantic_keys = (
        "model_name",
        "horizon",
        "discount_factor",
        "model",
        "transition",
        "reward",
    )
    return {
        key: saved_config.get(key)
        for key in semantic_keys
    } == {
        key: requested_config.get(key)
        for key in semantic_keys
    }
