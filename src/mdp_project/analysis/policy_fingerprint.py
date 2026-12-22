"""R-compatible rule identities. See case_policy_hash and case_reachable_policy_hash."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from mdp_project.core.policies import BasePolicy, DeterministicPolicy
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.policies.policy_factory import FixedRotationPolicy

POLICY_HASH_SCHEMA = "crop-policy-v1"
REACHABLE_HASH_SCHEMA = "crop-reachable-policy-v1"
DISEASE_LABELS = {0: "L", 1: "M", 2: "H"}


def _state_label(state: CropRotationState) -> str:
    intensity = ",".join(str(f.z) for f in state.fields)
    disease = ",".join(DISEASE_LABELS[f.q] for f in state.fields)
    return f"(({intensity}),({disease}))"


def _digest(schema: str, fields: str):
    return hashlib.sha256(f"{schema}\nfields={fields}\n".encode("utf-8"))


@dataclass(frozen=True)
class PolicyIdentity:
    policy_hash: str
    reachable_policy_hash: str
    legacy_policy_hash: str
    n_state_time_pairs_full: int
    n_state_time_pairs_reachable: int
    policy_domain: str

    def metadata(self) -> dict[str, str | int]:
        return {
            **vars(self),
            "hash_schema": POLICY_HASH_SCHEMA,
            "reachable_hash_schema": REACHABLE_HASH_SCHEMA,
            "policy_hash_full": self.policy_hash,
            "policy_hash_reachable": self.reachable_policy_hash,
        }


def identify_policy(
    mdp: CropRotationMDP,
    policy: BasePolicy,
    *,
    original_domain: Mapping[int, tuple[int, ...]] | None = None,
) -> tuple[PolicyIdentity, DeterministicPolicy]:
    """Stream both records in R radix order. Never fill gaps in a solved table.

    The legacy digest alone uses numeric tuple order and the old feasible-action
    fallback outside the original solve domain. No fallback enters either R hash.
    """
    fields = ",".join(map(str, range(1, mdp.initial_state().num_fields + 1)))
    full = _digest(POLICY_HASH_SCHEMA, fields)
    reachable = _digest(REACHABLE_HASH_SCHEMA, fields)
    legacy = hashlib.sha256(b"crop-rotation-action-table-v1\n")
    states = sorted(
        (mdp.state_from_index(i) for i in range(mdp.num_indexed_states)),
        key=lambda s: s.as_tuples(),
    )
    labels = [_state_label(s) for s in states]
    order = sorted(range(len(states)), key=labels.__getitem__)
    domain = hashlib.sha256(f"{mdp.horizon}|{fields}|".encode())
    domain.update("\n".join(labels[i] for i in order).encode())
    table = {}
    support = {mdp.initial_state()}
    count = 0
    fixed = isinstance(policy, FixedRotationPolicy)
    for t in mdp.stages():
        next_support = set()
        records = []
        target = policy.prescribed_action(states[0].num_fields, t) if fixed else None
        old_indices = set(original_domain[t]) if original_domain is not None else None
        for i, state in enumerate(states):
            available = mdp.actions(state, t)
            if not available:
                raise ValueError(
                    f"No feasible decision at stage {t}, state {labels[i]}"
                )
            if fixed:
                action = target
            elif isinstance(policy, DeterministicPolicy):
                action = policy.action_table.get((t, state))
                if action is None:
                    raise ValueError(
                        f"Incomplete policy at stage {t}, state {labels[i]}. Re-solve it."
                    )
            else:
                action = policy.action(state, t, available)
            if len(action.crops) != state.num_fields:
                raise ValueError(
                    f"Incorrect number of fields at stage {t}, state {labels[i]}"
                )
            if action not in available and state in support:
                raise ValueError(
                    f"Infeasible prescribed action at stage {t}, state {labels[i]}"
                )
            table[t, state] = action
            records.append(
                f"{t}|{labels[i]}|{''.join(action.as_strings())}\n".encode("utf-8")
            )
            old = action
            if fixed and action not in available:
                old = policy.action(state, t, available)
            elif old_indices is not None and mdp.state_index(state) not in old_indices:
                old = available[0]
            legacy.update(
                (
                    json.dumps(
                        [t, state.as_tuples(), old.as_strings()], separators=(",", ":")
                    )
                    + "\n"
                ).encode()
            )
        for i in order:
            full.update(records[i])
            state = states[i]
            if state not in support:
                continue
            reachable.update(records[i])
            count += 1
            if t + 1 < mdp.horizon:
                # The exact evaluator caches this kernel. Union positive edges
                # even if a product of positive path probabilities underflows.
                next_support.update(
                    s
                    for s, p in mdp.transition_probabilities(state, table[t, state], t)
                    if p > 0
                )
        if t + 1 < mdp.horizon and not next_support:
            raise ValueError(f"Empty transition support at stage {t}")
        support = next_support
    identity = PolicyIdentity(
        full.hexdigest(),
        reachable.hexdigest(),
        legacy.hexdigest(),
        len(table),
        count,
        domain.hexdigest(),
    )
    return identity, DeterministicPolicy(action_table=table)


def canonical_policy(mdp: CropRotationMDP, policy: BasePolicy):
    """Compatibility entry point returning the new full digest and its table."""
    identity, table = identify_policy(mdp, policy)
    return identity.policy_hash, table


def compare_identities(a: Mapping, b: Mapping) -> dict:
    """Compare two complete identities. Equality of returns requires a shared context."""

    def match(key):
        return (
            isinstance(a.get(key), str)
            and bool(a[key].strip())
            and a[key] == b.get(key)
        )

    if (
        not match("policy_domain")
        or not match("hash_schema")
        or not match("reachable_hash_schema")
    ):
        raise ValueError("Incompatible or missing state, field, horizon or hash domain")
    for record in (a, b):
        for key in ("policy_hash", "reachable_policy_hash", "evaluation_context_hash"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"Missing {key}")
    same_context = match("evaluation_context_hash")
    identical = match("policy_hash")
    same_records = match("reachable_policy_hash")
    if identical:
        if same_context and not same_records:
            raise ValueError(
                "Inconsistent reachable hashes for an identical rule and context"
            )
        classification = "identical"
    elif not same_context:
        classification = "different_context"
    else:
        classification = "equivalent" if same_records else "different"
    return dict(
        classification=classification,
        policies_equal=(identical or same_records) if same_context else None,
        same_context=same_context,
        same_reachable_records=same_records,
    )
