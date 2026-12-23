"""Build analysis policies from unified policy configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mdp_project.config.workflows import (
    resolve_path,
    scalarization_from_section,
    validate_policy_config,
)
from mdp_project.core.actions import CropRegime, CropRotationAction
from mdp_project.core.policies import BasePolicy
from mdp_project.core.types import ActionT, StateT, TimeIndex
from mdp_project.io.policy_io import PolicyArtifact, load_policy_artifact
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


@dataclass(frozen=True)
class FixedRotationPolicy(BasePolicy):
    """Deterministic potato-wheat rotation with configurable wheat break years."""

    break_years: int
    potato_crop: CropRegime = CropRegime.POTATO
    wheat_crop: CropRegime = CropRegime.WHEAT
    start_with: CropRegime = CropRegime.POTATO

    field_order: tuple[int, ...] = ()

    def prescribed_action(self, count: int, time: int) -> CropRotationAction:
        """Return the nominal phase schedule, independent of the current state."""
        ids = tuple(range(1, count + 1))
        order = self.field_order or ids
        if sorted(order) != list(ids):
            raise ValueError(
                "field_order must be a permutation of the physical field IDs"
            )
        if self.break_years < 0:
            raise ValueError("break_years must be non-negative.")
        phase = (
            0 if _crop_regime(self.start_with) == self.potato_crop else self.break_years
        )
        return CropRotationAction(
            tuple(
                self.potato_crop
                if (time + order.index(field)) % (self.break_years + 1) == phase
                else self.wheat_crop
                for field in ids
            )
        )

    def action(
        self,
        state: StateT,
        time: TimeIndex,
        available_actions: tuple[ActionT, ...] | list[ActionT] | None = None,
    ) -> ActionT:
        if self.break_years < 0:
            raise ValueError("break_years must be non-negative.")
        if not available_actions:
            raise ValueError("FixedRotationPolicy requires available actions.")

        first_action = available_actions[0]
        if not isinstance(first_action, CropRotationAction):
            return first_action

        target = self.prescribed_action(len(first_action.crops), time)
        target_crops = target.crops
        if target in available_actions:
            return target  # type: ignore[return-value]

        feasible_crops: list[CropRegime] = []
        for field_index, target_crop in enumerate(target_crops):
            field_crops = {
                action.crops[field_index]
                for action in available_actions
                if isinstance(action, CropRotationAction)
            }
            feasible_crops.append(
                target_crop if target_crop in field_crops else self.wheat_crop
            )
        feasible_target = CropRotationAction(tuple(feasible_crops))
        if feasible_target in available_actions:
            return feasible_target  # type: ignore[return-value]
        return first_action


@dataclass(frozen=True)
class MyopicScalarizedPolicy(BasePolicy):
    """Choose the action with the highest expected immediate scalarized reward."""

    mdp: FiniteHorizonMDP
    scalarization: WeightedSumScalarization

    def action(
        self,
        state: StateT,
        time: TimeIndex,
        available_actions: tuple[ActionT, ...] | list[ActionT] | None = None,
    ) -> ActionT:
        if not available_actions:
            raise ValueError("MyopicScalarizedPolicy requires available actions.")
        objective_vector = getattr(self.mdp, "objective_vector", None)
        if not callable(objective_vector):
            return available_actions[0]

        best_action = available_actions[0]
        best_value = float("-inf")
        for action in available_actions:
            expected_value = 0.0
            for next_state, probability in self.mdp.transition_probabilities(
                state, action, time
            ):
                objectives = objective_vector(state, action, next_state, time).as_dict()
                expected_value += probability * self.scalarization.scalarize(
                    objectives, time
                )
            if expected_value > best_value:
                best_value = expected_value
                best_action = action
        return best_action


@dataclass(frozen=True)
class BuiltPolicy:
    """Policy object plus optional artifact metadata."""

    name: str
    policy_type: str
    policy: BasePolicy
    artifact: PolicyArtifact | None = None
    metadata: dict[str, Any] | None = None


def build_policy_from_config(
    policy_config: dict[str, Any],
    mdp: FiniteHorizonMDP,
    *,
    base_dir: str | Path,
    model_config: dict[str, Any] | None = None,
    model_config_sha256: str | None = None,
    model_implementation_sha256: str | None = None,
) -> BuiltPolicy:
    """Construct or load a policy from a unified policy specification."""
    validate_policy_config(policy_config)
    policy_type = str(policy_config["type"])
    name = str(policy_config.get("name", policy_type))

    if policy_type == "saved_artifact":
        artifact = load_policy_artifact(
            resolve_path(policy_config["path"], base_dir),
            mdp=mdp,
            objective_names=None,
            model_config=model_config,
            model_config_sha256=model_config_sha256,
            model_implementation_sha256=model_implementation_sha256,
        )
        policy_name = (
            name if name != "saved_artifact" else str(artifact.metadata["run_name"])
        )
        return BuiltPolicy(
            name=policy_name,
            policy_type="optimized",
            policy=artifact.policy,
            artifact=artifact,
            metadata={"artifact_path": str(artifact.artifact_dir)},
        )

    if policy_type == "fixed_rotation":
        return BuiltPolicy(
            name=name,
            policy_type="fixed_rotation",
            policy=FixedRotationPolicy(
                field_order=tuple(policy_config.get("field_order", ())),
                break_years=int(policy_config["break_years"]),
                potato_crop=_crop_regime(policy_config["potato_crop"]),
                wheat_crop=_crop_regime(policy_config["wheat_crop"]),
                start_with=_crop_regime(
                    policy_config.get("start_with", policy_config["potato_crop"])
                ),
            ),
            metadata={
                "break_years": int(policy_config["break_years"]),
                "start_with": str(
                    policy_config.get("start_with", policy_config["potato_crop"])
                ),
            },
        )

    if policy_type == "myopic":
        scalarization = scalarization_from_section(policy_config, default_name=name)
        return BuiltPolicy(
            name=name,
            policy_type="myopic",
            policy=MyopicScalarizedPolicy(mdp=mdp, scalarization=scalarization),
            metadata={"scalarization": scalarization.name},
        )

    raise ValueError(f"Unknown policy type: {policy_type!r}.")


def _crop_regime(value: Any) -> CropRegime:
    if isinstance(value, CropRegime):
        return value
    text = str(value).lower()
    if text in {"potato", "p"}:
        return CropRegime.POTATO
    if text in {"wheat", "w"}:
        return CropRegime.WHEAT
    return CropRegime(str(value))
