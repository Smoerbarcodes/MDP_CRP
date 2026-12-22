"""Write shared policies and exact evaluations for a paper snapshot."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from itertools import chain
from math import fsum, isclose, isfinite
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import yaml

from mdp_project.analysis.policy_evaluation import (
    PolicyEvaluationResult,
    crop_state_marginals,
)
from mdp_project.analysis.policy_fingerprint import POLICY_HASH_SCHEMA, identify_policy
from mdp_project.core.policies import BasePolicy
from mdp_project.io.policy_io import save_pickle
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)

if TYPE_CHECKING:
    from mdp_project.analysis.dichotomic_pareto import DichotomicParetoPoint

METRICS = (
    "potato_plantings",
    "wheat_plantings",
    "high_disease",
    "high_intensity_2_or_3",
)
IDENTITY_COLUMNS = (
    "policy_hash_full",
    "policy_hash_reachable",
    "reachable_policy_hash",
    "hash_schema",
    "reachable_hash_schema",
    "legacy_policy_hash",
    "n_state_time_pairs_full",
    "n_state_time_pairs_reachable",
    "policy_domain",
)
POLICY_CSV_COLUMNS = (
    "policy_hash_short",
    "policy_hash",
    *IDENTITY_COLUMNS,
    "policy_number",
    "shared_policy_label",
    "source_row",
    "archive_status",
    "component",
    "policy_label",
    "policy_type",
    "role",
    "scenario",
    "evaluation_scenario",
    "trial",
    "included_on_frontier",
    "break_years",
    "nitrogen_limit",
    "scalarization_weights",
    "evaluation_context_hash",
    "expected_gross_margin",
    "expected_nitrogen_leaching",
    *(f"avg_{name}_per_field" for name in METRICS),
    "bundle_path",
    "evaluation_path",
    "front_id",
    "objective_x",
    "x_value",
    "objective_y",
    "y_value",
    "time",
    "metric",
    "value",
    "gross_margin",
    "gross_margin_percent_change_from_baseline",
    "nitrogen",
    "nitrogen_percent_change_from_baseline",
    "high_pressure_count",
    "high_pressure_count_percent_change_from_baseline",
    "table_label",
    "gross_margin_mean",
    "gross_margin_sd",
    "nitrogen_mean",
    "nitrogen_sd",
    "status",
    "gross_margin_value",
    "nitrogen_value_if_available",
    "severe_disease_count_if_available",
)
OBJECTIVES = ("gross_margin", "nitrogen", "high_pressure_count")


def policy_registry_path(root: Path, section: str) -> Path:
    directory = root / section
    return directory / f"{directory.name}_policy_registry.csv"


def policy_metrics(
    mdp: CropRotationMDP, result: PolicyEvaluationResult
) -> dict[str, Any]:
    """Summarize field-level counts from the exact state and action distributions."""
    if result.method != "exact_forward":
        raise ValueError("Paper policy artifacts require exact forward evaluation")
    horizon = mdp.horizon
    fields = mdp.initial_state().num_fields
    high_disease_level = mdp.reward_builder.high_pressure_level
    counts = {name: [0.0] * fields for name in METRICS}
    for time in range(horizon + 1):
        joint = result.state_distributions[time]
        if any(
            not isfinite(probability) or probability < 0
            for probability in joint.values()
        ):
            raise ValueError(f"Invalid state probability at time {time}")
        if not isclose(fsum(joint.values()), 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"State probabilities do not sum to one at time {time}")
        if time == 0 and joint.get(mdp.initial_state()) != 1.0:
            raise ValueError("Initial state occupancy must be a point mass")
        for (field, component, level), probability in crop_state_marginals(
            joint
        ).items():
            if time > 0 and component == "q" and level == high_disease_level:
                counts["high_disease"][field] += probability
            if time < horizon and component == "z" and level in (2, 3):
                counts["high_intensity_2_or_3"][field] += probability
        if time < horizon:
            for action, probability in result.action_distributions[time].items():
                for field, crop in enumerate(action.as_strings()):
                    name = "potato_plantings" if crop == "P" else "wheat_plantings"
                    counts[name][field] += probability

    for field, (potato, wheat) in enumerate(
        zip(counts["potato_plantings"], counts["wheat_plantings"], strict=True),
        start=1,
    ):
        if not isclose(potato + wheat, horizon, abs_tol=1e-8, rel_tol=0):
            raise ValueError(
                f"Planting counts for field {field} do not sum to {horizon}"
            )
    expected_high_disease = result.objective_totals.get("high_pressure_count")
    if expected_high_disease is not None and not isclose(
        fsum(counts["high_disease"]), expected_high_disease, abs_tol=1e-8, rel_tol=0
    ):
        raise ValueError(
            "Post-transition disease count differs from the paper objective"
        )
    return {
        "expected_gross_margin": result.objective_totals["gross_margin"],
        "expected_nitrogen_leaching": result.objective_totals["nitrogen"],
        "field_ids": list(range(1, fields + 1)),
        **{
            name: {"by_field": values, "average_per_field": fsum(values) / fields}
            for name, values in counts.items()
        },
        "timing": {
            "plantings": [0, horizon - 1],
            "high_disease": [1, horizon],
            "high_disease_level": high_disease_level,
            "high_intensity_2_or_3": [0, horizon - 1],
        },
    }


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            json.dumps(key, separators=(",", ":")): _normalized(entry)
            for key, entry in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [_normalized(entry) for entry in value]
    return value


def model_context_hash(mdp: CropRotationMDP, config: dict[str, Any]) -> str:
    """Identify the effective MDP and exact evaluation conventions."""
    model = {
        "schema": "paper-exact-occupancy-v1",
        "model_name": config["model_name"],
        "model_implementation_sha256": config.get("_model_implementation_sha256"),
        "horizon": mdp.horizon,
        "discount_factor": mdp.discount_factor,
        "nitrogen_limit": getattr(mdp, "nitrogen_limit", None),
        "parameters": asdict(mdp.parameters),
        "disease_level": mdp.reward_builder.high_pressure_level,
    }
    encoded = json.dumps(
        _normalized(model), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@contextmanager
def _writing(path: Path):
    """Publish a completed file at its final path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        yield temporary
        # Windows sync clients can briefly hold a destination open.
        for delay in (0.05, 0.1, 0.2, 0.4):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                sleep(delay)
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_policy_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a policy CSV in the shared column order."""
    with (
        _writing(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as file,
    ):
        writer = csv.DictWriter(
            file,
            fieldnames=POLICY_CSV_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            weights = row.get("scalarization_weights")
            if isinstance(weights, dict):
                row = {
                    **row,
                    "scalarization_weights": json.dumps(weights, sort_keys=True),
                }
            writer.writerow(row)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with _writing(path) as temporary:
        temporary.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def _key_path(parent: Path, digest: str, filename: str, key: str) -> Path:
    for length in range(16, 65, 8):
        path = parent / digest[:length]
        metadata = path / filename
        if not metadata.is_file() or _json(metadata)[key] == digest:
            return path
    raise ValueError(f"Content hash collision for {digest}")


def _write_occupancy(
    path: Path, mdp: CropRotationMDP, result: PolicyEvaluationResult
) -> None:
    states = sorted(
        mdp.state_from_index(i).as_tuples() for i in range(mdp.num_indexed_states)
    )
    state_ids = {state: index for index, state in enumerate(states)}
    fields = range(1, mdp.initial_state().num_fields + 1)
    with _writing(path) as temporary, temporary.open("wb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    (
                        "time",
                        "state_id",
                        *(f"z_{f}" for f in fields),
                        *(f"q_{f}" for f in fields),
                        "probability",
                    )
                )
                for time, distribution in sorted(result.state_distributions.items()):
                    rows = sorted(
                        (state_ids[state.as_tuples()], probability)
                        for state, probability in distribution.items()
                        if probability > 0
                    )
                    for state_id, probability in rows:
                        z, q = zip(*states[state_id], strict=True)
                        writer.writerow((time, state_id, *z, *q, probability))


def policy_metadata(mdp, config, policy, *, solved=False, saved=None):
    """Fingerprint a rule without using the initial distribution as a policy ID."""
    original = mdp.state_indices_by_time() if solved and not saved else None
    identity, table = identify_policy(mdp, policy, original_domain=original)
    values = identity.metadata()
    if saved and saved.get("policy_hash"):
        if saved.get("hash_schema") != POLICY_HASH_SCHEMA:
            # Old bundles materialised fallbacks. Never certify these as full solves.
            raise ValueError(
                "Legacy paper policy has no certified full solve. Regenerate it first."
            )
        if saved["policy_hash"] != identity.policy_hash:
            raise ValueError(
                "Stored full policy hash does not match the decision table"
            )
        values["legacy_policy_hash"] = saved.get("legacy_policy_hash", "")
    values["evaluation_context_hash"] = model_context_hash(mdp, config)
    return values, table


class PolicyRecorder:
    """Record evaluated policies in one section of the shared paper snapshot."""

    def __init__(
        self,
        root: Path,
        section: str,
        component: str,
        *,
        index_filter: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self.root = root
        self.section = section
        self.component = component
        self.index_filter = index_filter
        self.rows: list[dict[str, Any]] = []

    def record(
        self,
        mdp: CropRotationMDP,
        config: dict[str, Any],
        policy: BasePolicy,
        result: PolicyEvaluationResult,
        *,
        scalarization: WeightedSumScalarization | None = None,
        role: str,
        value_function: dict | None = None,
        saved_metadata: dict | None = None,
        **provenance: Any,
    ) -> Path:
        """Store an exact evaluation and register this use in the section."""
        if result.method != "exact_forward":
            raise ValueError("Paper identities require an exact evaluation")
        identity, table = policy_metadata(
            mdp, config, policy, solved=scalarization is not None, saved=saved_metadata
        )
        digest = identity["policy_hash"]
        context = identity["evaluation_context_hash"]
        bundle = _key_path(
            self.root / "policies", digest, "metadata.json", "policy_hash"
        )
        path = _key_path(
            bundle / "evaluations",
            context,
            "evaluation.json",
            "evaluation_context_hash",
        )
        weights = dict(scalarization.weights) if scalarization else {}
        artifact_metadata = {
            **identity,
            "run_name": result.policy_name,
            "model_name": config["model_name"],
            "model_config_sha256": config.get("_model_config_sha256"),
            "model_implementation_sha256": config.get("_model_implementation_sha256"),
            "horizon": mdp.horizon,
            "objective_names": list(weights),
            "objective_value": provenance.get("objective_value"),
            "scalarization": {
                "name": scalarization.name if scalarization else result.policy_name,
                "weights": weights,
                "component_discounts": (
                    dict(scalarization.component_discounts) if scalarization else {}
                ),
            },
        }
        evaluation_path = path / "evaluation.json"
        policy_path = bundle / "policy.pkl"
        if not policy_path.is_file():
            with _writing(policy_path) as temporary:
                save_pickle(temporary, table)
        metadata_path = bundle / "metadata.json"
        if not metadata_path.is_file():
            _write_json(
                metadata_path,
                {
                    "policy_hash": digest,
                    "policy_hash_full": digest,
                    "policy_domain": identity["policy_domain"],
                    "n_state_time_pairs_full": identity["n_state_time_pairs_full"],
                    "policy_hash_short": digest[:12],
                    "hash_schema": POLICY_HASH_SCHEMA,
                    "horizon": mdp.horizon,
                    "uses": [],
                },
            )
        if not all(
            (path / filename).is_file()
            for filename in (
                "evaluation.json",
                "state_occupancy.csv.gz",
                "config_snapshot.yaml",
            )
        ):
            metrics = policy_metrics(mdp, result)
            with _writing(path / "config_snapshot.yaml") as temporary:
                snapshot = {
                    key: value
                    for key, value in config.items()
                    if not key.startswith("_")
                }
                temporary.write_text(
                    yaml.safe_dump(snapshot, sort_keys=True), encoding="utf-8"
                )
            _write_occupancy(path / "state_occupancy.csv.gz", mdp, result)
            _write_json(
                evaluation_path,
                {
                    **identity,
                    "evaluation_method": result.method,
                    "initial_state": mdp.initial_state().as_tuples(),
                    "artifact_metadata": artifact_metadata,
                    "metrics": metrics,
                },
            )
        # A baseline value function belongs to its original solve, not the action hash.
        if value_function is not None:
            with _writing(path / "value_function.pkl") as temporary:
                save_pickle(temporary, value_function)
            evaluation = _json(evaluation_path)
            if evaluation["artifact_metadata"] != artifact_metadata:
                evaluation["artifact_metadata"] = artifact_metadata
                _write_json(evaluation_path, evaluation)
        self.link(
            path,
            original_hash=identity["legacy_policy_hash"],
            policy_label=result.policy_name,
            policy_type=result.policy_type,
            role=role,
            scalarization_weights=weights,
            **provenance,
        )
        return path

    def link(
        self, path: Path, *, original_hash: str | None = None, **provenance: Any
    ) -> None:
        """Give an existing bundle another section or analysis use."""
        bundle = path.parent.parent
        evaluation = _json(path / "evaluation.json")
        policy_hash = evaluation["policy_hash"]
        metrics = evaluation["metrics"]
        row = dict(provenance)
        if "scenario" in row:
            row.setdefault("evaluation_scenario", row["scenario"])
        row.update(
            component=self.component,
            **{key: evaluation[key] for key in IDENTITY_COLUMNS},
            policy_hash=policy_hash,
            policy_hash_short=policy_hash[:12],
            evaluation_context_hash=evaluation["evaluation_context_hash"],
            bundle_path=bundle.relative_to(self.root).as_posix(),
            evaluation_path=path.relative_to(self.root).as_posix(),
            expected_gross_margin=metrics["expected_gross_margin"],
            expected_nitrogen_leaching=metrics["expected_nitrogen_leaching"],
            **{
                f"avg_{name}_per_field": metrics[name]["average_per_field"]
                for name in METRICS
            },
        )
        if original_hash is not None:
            row["legacy_policy_hash"] = original_hash
        self.rows.append(row)

    def add_risk(self, path: Path, moments: list[dict[str, Any]]) -> None:
        evaluation_path = path / "evaluation.json"
        evaluation = _json(evaluation_path)
        evaluation["objective_standard_deviations"] = {
            row["objective"]: row["standard_deviation"] for row in moments
        }
        _write_json(evaluation_path, evaluation)

    def record_trial(
        self,
        mdp: CropRotationMDP,
        config: dict[str, Any],
        point: DichotomicParetoPoint,
        *,
        scenario: str,
    ) -> None:
        self.record(
            mdp,
            config,
            point.solver_result.policy,
            point.evaluation_result,
            scalarization=point.scalarization,
            role="search_trial",
            scenario=scenario,
            trial=point.trial,
            included_on_frontier=False,
            objective_value=point.solver_result.objective_value,
        )

    def mark_frontier(
        self,
        points: list[DichotomicParetoPoint],
        scenario: str,
    ) -> dict[int, Path]:
        retained = {point.trial for point in points}
        paths = {}
        for row in self.rows:
            if row.get("scenario") == scenario and row.get("trial") in retained:
                row["included_on_frontier"] = True
                paths[row["trial"]] = self.root / row["evaluation_path"]
        return paths

    def finish(self) -> None:
        """Update the section index and the provenance at each referenced bundle."""
        index = policy_registry_path(self.root, self.section)
        legacy = index.with_name("policies.csv")
        previous_index = index if index.is_file() else legacy
        if previous_index.is_file():
            with previous_index.open(encoding="utf-8", newline="") as file:
                previous = list(csv.DictReader(file))
        else:
            previous = []
        other_rows = (
            {**row, "archive_status": "archived"}
            for row in previous
            if row["component"] != self.component
        )
        by_bundle: dict[str, list[dict[str, Any]]] = {
            row["bundle_path"]: []
            for row in previous
            if row["component"] == self.component
        }
        for row in self.rows:
            uses = by_bundle.setdefault(row["bundle_path"], [])
            uses.append(
                {
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "bundle_path",
                        "expected_gross_margin",
                        "expected_nitrogen_leaching",
                    }
                    and not key.startswith("avg_")
                }
            )
        for bundle, uses in by_bundle.items():
            path = self.root / bundle / "metadata.json"
            if not uses and not path.is_file():
                continue
            metadata = _json(path)
            metadata["uses"] = [
                use
                for use in metadata["uses"]
                if (use["paper_section"], use["component"])
                != (self.section, self.component)
            ] + [{"paper_section": self.section, **use} for use in uses]
            _write_json(path, metadata)

        indexed = (
            {
                **row,
                "archive_status": "archived",
                "scalarization_weights": row.get("scalarization_weights", {}),
            }
            for row in self.rows
            if self.index_filter is None or self.index_filter(row)
        )
        write_policy_csv(index, chain(other_rows, indexed))
        legacy.unlink(missing_ok=True)
