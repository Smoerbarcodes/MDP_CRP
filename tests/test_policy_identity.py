"""Cross-language contract for policy identity and figure numbering."""

import os
import subprocess
import sys

import pytest

from mdp_project.analysis.paper_policy_artifacts import policy_metadata
from mdp_project.analysis.policy_evaluation import evaluate_policy_exact
from mdp_project.analysis.policy_fingerprint import compare_identities, identify_policy
from mdp_project.analysis.policy_numbers import policy_numbers
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import CONFIG_ROOT
from mdp_project.core.actions import CropRotationAction
from mdp_project.core.policies import DeterministicPolicy
from mdp_project.core.states import CropRotationState
from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.policies.policy_factory import FixedRotationPolicy
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.complete_policy import CompletePolicyView
from mdp_project.solvers.multiobjective_backward_induction import (
    ScalarizedMDPView,
    WeightedSumScalarization,
)


def config(z=0):
    c = load_model_config(CONFIG_ROOT / "models/baseline.yaml")
    c["horizon"] = 3
    c["model"].update(num_fields=1, initial_state=[[z, 0]])
    return c


def test_r_record_fixture():
    # model.Rnw case_policy_hash and case_reachable_policy_hash. All twelve
    # states prescribe P then W. Only intensity 0 is reachable in year two.
    class Fixture(CropRotationMDP):
        def transition_probabilities(self, state, action, time):
            return [(CropRotationState.from_tuples(((0, q),)), 1 / 3) for q in range(3)]

    m = Fixture(build_mdp(config()).parameters, horizon=2)
    result, _ = identify_policy(m, FixedRotationPolicy(1))
    assert result.n_state_time_pairs_full == 24
    assert result.n_state_time_pairs_reachable == 4
    assert (
        result.policy_hash
        == "470e0199d391ee8f8d27327878414c8340a620bfffa639e7641cd70bec7726b1"
    )
    assert (
        result.reachable_policy_hash
        == "6cd36c47ac41afb89beed68e539694e945516264ccf0b5f1e9cf5970b4d613be"
    )


def test_reachable_and_complete_comparisons():
    c = config()
    m = build_mdp(c)
    fixed = FixedRotationPolicy(2)
    first, table = policy_metadata(m, c, fixed)
    shuffled = DeterministicPolicy(dict(reversed(table.action_table.items())))
    second, _ = policy_metadata(m, c, shuffled)
    assert compare_identities(first, second)["classification"] == "identical"
    a = evaluate_policy_exact(m, fixed, "fixed", "fixed_rotation")
    b = evaluate_policy_exact(m, shuffled, "different name", "optimized")
    assert a.objective_totals == b.objective_totals
    assert a.state_distributions == b.state_distributions
    off_path = (0, CropRotationState.from_tuples(((1, 0),)))
    wheat = CropRotationAction.from_strings(("W",))
    shuffled.action_table[off_path] = wheat
    third, _ = policy_metadata(m, c, shuffled)
    assert first["policy_hash"] != third["policy_hash"]
    assert compare_identities(first, third)["classification"] == "equivalent"
    d = evaluate_policy_exact(m, shuffled, "off path", "optimized")
    assert a.state_distributions == d.state_distributions
    assert a.objective_totals == d.objective_totals
    shuffled.action_table[0, m.initial_state()] = wheat
    fourth, _ = policy_metadata(m, c, shuffled)
    assert compare_identities(first, fourth)["classification"] == "different"
    assert not compare_identities(first, fourth)["policies_equal"]
    other, _ = policy_metadata(build_mdp(config(1)), config(1), fixed)
    assert compare_identities(first, other)["classification"] == "identical"
    assert compare_identities(first, other)["policies_equal"] is None
    assert compare_identities(third, other)["classification"] == "different_context"
    with pytest.raises(ValueError, match="Missing"):
        compare_identities(first, dict(first, policy_hash=""))
    with pytest.raises(ValueError, match="Incompatible"):
        compare_identities(first, dict(first, policy_domain="other"))
    del shuffled.action_table[off_path]
    with pytest.raises(ValueError, match="Incomplete"):
        identify_policy(m, shuffled)


def test_tiny_positive_paths_and_zero_edges():
    class Rare(CropRotationMDP):
        def transition_probabilities(self, state, action, time):
            typical = self.initial_state()
            rare = CropRotationState.from_tuples(((1, 2),))
            zero = CropRotationState.from_tuples(((2, 1),))
            p = 1e-250 if time == 0 or state == rare else 0
            return [(typical, 1 - p), (rare, p), (zero, 0.0)]

    m = Rare(build_mdp(config()).parameters, horizon=3)
    result, table = identify_policy(m, FixedRotationPolicy(2))
    assert result.n_state_time_pairs_reachable == 5
    table.action_table[2, CropRotationState.from_tuples(((1, 2),))] = (
        CropRotationAction.from_strings(("P",))
    )
    assert (
        identify_policy(m, table)[0].reachable_policy_hash
        != result.reachable_policy_hash
    )


def test_solver_retains_every_existing_decision_and_tie():
    m = build_mdp(config())
    identities = []
    for weight in (1, 2):
        w = WeightedSumScalarization(str(weight), {"gross_margin": weight})
        before = BackwardInductionSolver().solve(ScalarizedMDPView(m, w))
        after = BackwardInductionSolver().solve(CompletePolicyView(m, w))
        assert len(after.policy.action_table) == m.num_indexed_states * m.horizon
        assert before.policy.action_table.items() <= after.policy.action_table.items()
        assert before.objective_value == after.objective_value
        identities.append(identify_policy(m, after.policy)[0])
    assert identities[0] == identities[1]


def test_transitive_numbering_is_for_labels_only():
    rows = [
        dict(policy_hash=f, reachable_policy_hash=r)
        for f, r in [("a", "u"), ("b", "v"), ("b", "w"), ("a", "v"), ("c", "x")]
    ]
    assert policy_numbers(rows) == {
        "u": (1, "1"),
        "v": (1, "1"),
        "w": (1, "1"),
        "x": (2, "2"),
    }
    rows[0].update(policy_type="fixed_rotation", break_years=2)
    assert policy_numbers(rows)["w"] == (2, r"$\hat{2}$")
    rows[1].update(policy_type="fixed_rotation", break_years=3)
    with pytest.raises(ValueError, match="Conflicting"):
        policy_numbers(rows)


def test_phase_order_and_process_reproducibility():
    rotation = FixedRotationPolicy(2, field_order=(1, 3, 2, 4))
    assert [
        "".join(rotation.prescribed_action(4, t).as_strings()) for t in range(3)
    ] == ["PWWP", "WPWW", "WWPW"]
    script = """from mdp_project.analysis.policy_fingerprint import identify_policy
from mdp_project.config.model_config import build_mdp,load_model_config
from mdp_project.config.workflows import CONFIG_ROOT
from mdp_project.policies.policy_factory import FixedRotationPolicy
c=load_model_config(CONFIG_ROOT/'models/baseline.yaml')
c['model'].update(num_fields=1,initial_state=[[0,0]])
print(identify_policy(build_mdp(c),FixedRotationPolicy(2))[0])
"""

    def run(seed):
        return subprocess.check_output(
            [sys.executable, "-c", script],
            env={
                **os.environ,
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": os.pathsep.join(sys.path),
            },
        )

    assert run("1") == run("234")
