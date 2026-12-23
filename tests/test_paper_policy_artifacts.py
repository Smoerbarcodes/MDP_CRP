"""Verify exact paper policy metrics, identity and sharing."""

import csv
import gzip
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from mdp_project.analysis.paper_policy_artifacts import (
    OBJECTIVES,
    PolicyRecorder,
    policy_metrics,
    policy_registry_path,
)
from mdp_project.analysis.policy_evaluation import evaluate_policy_exact
from mdp_project.analysis.policy_fingerprint import canonical_policy
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import CONFIG_ROOT
from mdp_project.core.actions import CropRotationAction
from mdp_project.core.policies import DeterministicPolicy
from mdp_project.core.states import CropRotationState
from mdp_project.io.policy_io import load_policy_artifact
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.policies.policy_factory import FixedRotationPolicy
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def small_config():
    config = load_model_config(CONFIG_ROOT / "models/baseline.yaml")
    config["horizon"] = 2
    config["model"].update(num_fields=1, initial_state=[[2, 0]])
    return config


def evaluate(mdp, policy, label="example"):
    return evaluate_policy_exact(mdp, policy, label, "test", list(OBJECTIVES))


def test_metrics_use_actions_and_the_paper_state_timing():
    class TwoSeasonMDP(CropRotationMDP):
        def transition_probabilities(self, state, action, time):
            high = CropRotationState.from_tuples(((3, 2),))
            low = CropRotationState.from_tuples(((1, 0),))
            return ((high, 0.25), (low, 0.75)) if time == 0 else ((high, 1.0),)

    baseline = build_mdp(small_config())
    mdp = TwoSeasonMDP(baseline.parameters, horizon=2)
    wheat = CropRotationAction.from_strings(("W",))
    policy = DeterministicPolicy(action_table={(0, mdp.initial_state()): wheat})
    result = evaluate(mdp, policy)
    metrics = policy_metrics(mdp, result)
    for metric, expected in {
        "potato_plantings": 1.0,
        "wheat_plantings": 1.0,
        "high_disease": 1.25,
        "high_intensity_2_or_3": 1.25,
    }.items():
        assert metrics[metric] == {
            "by_field": [expected],
            "average_per_field": expected,
        }
    bad_states = {**result.state_distributions, 2: {mdp.initial_state(): 0.9}}
    with pytest.raises(ValueError, match="do not sum to one"):
        policy_metrics(mdp, replace(result, state_distributions=bad_states))
    bad_actions = {**result.action_distributions, 0: {}}
    with pytest.raises(ValueError, match="Planting counts"):
        policy_metrics(mdp, replace(result, action_distributions=bad_actions))


def test_policy_identity_and_reuse_across_models(tmp_path):
    config = small_config()
    config["model"]["z_bar"] = 1
    mdp = build_mdp(config)
    fixed = FixedRotationPolicy(break_years=1)
    state = mdp.initial_state()
    wheat = CropRotationAction.from_strings(("W",))
    assert fixed.action(state, 0, mdp.actions(state, 0)) == wheat

    with pytest.raises(ValueError, match="Infeasible prescribed action"):
        canonical_policy(mdp, fixed)
    # Start on wheat so the nominal schedule is feasible from the initial state.
    fixed = FixedRotationPolicy(break_years=1, start_with="W")
    digest, materialized = canonical_policy(mdp, fixed)
    assert canonical_policy(mdp, materialized)[0] == digest
    assert (
        evaluate(mdp, fixed).objective_totals
        == evaluate(mdp, materialized).objective_totals
    )
    decisions = dict(materialized.action_table)
    unseen_state = CropRotationState.from_tuples(((0, 0),))
    old_action = decisions[0, unseen_state]
    decisions[0, unseen_state] = next(
        action for action in mdp.actions(unseen_state, 0) if action != old_action
    )
    assert canonical_policy(mdp, DeterministicPolicy(decisions))[0] != digest

    baseline = PolicyRecorder(tmp_path, "baseline", "fixed-rotations")
    first = baseline.record(mdp, config, fixed, evaluate(mdp, fixed), role="benchmark")
    baseline.finish()
    loaded = load_policy_artifact(first, mdp=mdp)
    assert canonical_policy(mdp, loaded.policy)[0] == digest

    sensitivity = PolicyRecorder(
        tmp_path, "sensitivity/crop_characteristics", "profitability"
    )
    alias = sensitivity.record(
        mdp,
        config,
        loaded.policy,
        evaluate(mdp, loaded.policy, "renamed"),
        role="benchmark",
    )
    alternative = deepcopy(config)
    alternative["reward"]["production"] = {"output_price": {"W": 0.6}}
    alternative_mdp = build_mdp(alternative)
    other = sensitivity.record(
        alternative_mdp,
        alternative,
        fixed,
        evaluate(alternative_mdp, fixed),
        role="scenario",
    )
    sensitivity.finish()
    assert first == alias
    assert other != first
    assert other.parent.parent == first.parent.parent
    assert len(list(tmp_path.rglob("policy.pkl"))) == 1
    assert len(list(tmp_path.rglob("state_occupancy.csv.gz"))) == 2
    other_metrics = json.loads((other / "evaluation.json").read_text())["metrics"]
    first_metrics = json.loads((first / "evaluation.json").read_text())["metrics"]
    assert (
        other_metrics["expected_gross_margin"] != first_metrics["expected_gross_margin"]
    )
    with gzip.open(first / "state_occupancy.csv.gz", "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows[0] == {
        "time": "0",
        "state_id": "6",
        "z_1": "2",
        "q_1": "0",
        "probability": "1.0",
    }
    assert all(float(row["probability"]) > 0 for row in rows)

    # A baseline solve can run after a partial workflow has reused the same rule.
    baseline_solve = PolicyRecorder(tmp_path, "baseline", "baseline")
    value_function = {(0, state): 123.0}
    solve_path = baseline_solve.record(
        mdp,
        config,
        materialized,
        evaluate(mdp, materialized, "baseline"),
        role="gross_margin_optimum",
        scalarization=WeightedSumScalarization("profit", {"gross_margin": 1}),
        objective_value=123.0,
        value_function=value_function,
    )
    baseline_solve.finish()
    assert solve_path == first
    with policy_registry_path(tmp_path, "baseline").open(
        newline="", encoding="utf-8"
    ) as file:
        assert {row["component"] for row in csv.DictReader(file)} == {
            "baseline",
            "fixed-rotations",
        }
    loaded = load_policy_artifact(solve_path)
    assert loaded.value_function == value_function
    assert loaded.metadata["objective_value"] == 123.0
    assert loaded.scalarization.weights == {"gross_margin": 1}
