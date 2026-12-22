"""Canonical action rules for the finite-horizon crop-rotation model."""

import hashlib
import json

from mdp_project.core.policies import BasePolicy, DeterministicPolicy
from mdp_project.models.crop_rotation_mdp import CropRotationMDP

POLICY_HASH_SCHEMA = "crop-rotation-action-table-v1"


def canonical_policy(
    mdp: CropRotationMDP, policy: BasePolicy
) -> tuple[str, DeterministicPolicy]:
    """Hash the stage/state decisions and materialize the same rule for loading."""
    digest = hashlib.sha256((POLICY_HASH_SCHEMA + "\n").encode("utf-8"))
    states = sorted(
        (
            (state.as_tuples(), state)
            for state in map(mdp.state_from_index, range(mdp.num_indexed_states))
        ),
        key=lambda item: item[0],
    )
    table = {}
    for time in mdp.stages():
        for state_values, state in states:
            available = mdp.actions(state, time)
            action = policy.action(state, time, available) if available else None
            if available:
                if action not in available:
                    raise ValueError(
                        f"Infeasible policy action at time {time}, state {state_values}"
                    )
                table[time, state] = action
            values = [time, state_values, action.as_strings() if action else None]
            digest.update(
                (json.dumps(values, separators=(",", ":")) + "\n").encode("utf-8")
            )
    return digest.hexdigest(), DeterministicPolicy(action_table=table)
