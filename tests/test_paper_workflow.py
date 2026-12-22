"""Check the paper workflow with a small case and bundled reference data."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mdp_project.analysis.paper_policy_artifacts import (
    POLICY_CSV_COLUMNS,
    policy_registry_path,
)
from mdp_project.analysis.paper_verification import baseline_policy_path
from mdp_project.analysis.paper_workflow import (
    PAPER_REFERENCE,
    SECTIONS,
    run_paper_workflow,
    selected_components,
)
from mdp_project.analysis.policy_evaluation import (
    evaluate_policy_exact,
    exact_policy_objective_summary,
)
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.config.workflows import CONFIG_ROOT
from mdp_project.core.actions import CropRotationAction
from mdp_project.core.policies import DeterministicPolicy
from mdp_project.io.policy_io import load_policy_artifact
from mdp_project.models.toy_mdp import ToyMDP
from mdp_project.policies.policy_factory import FixedRotationPolicy
from mdp_project.utils.config import load_config


def test_complete_paper_and_selected_components(tmp_path: Path) -> None:
    config = tmp_path / "configs"
    shutil.copytree(CONFIG_ROOT, config)
    for path in (config / "models").glob("*.yaml"):
        model = load_config(path)
        if "base_config" in model:
            continue
        # Six stages distinguish all five fixed schedules on a single field.
        model["horizon"] = 6
        model["model"]["num_fields"] = 1
        model["model"]["initial_state"] = [[0, 0]]
        path.write_text(yaml.safe_dump(model), encoding="utf-8")
    path = config / "paper" / "settings.yaml"
    settings = load_config(path)
    settings["nitrogen_limits"] = [100, 240, 500]
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")

    options = {
        "config_root": config,
        "output_root": tmp_path / "paper",
    }
    full = run_paper_workflow(**options)
    figures = sorted(
        path.name
        for section in set(SECTIONS.values())
        for path in (tmp_path / "paper" / section / "figures").glob("*.png")
    )
    reference_figures = sorted(
        path.name
        for section in set(SECTIONS.values())
        for path in (PAPER_REFERENCE / section / "figures").glob("*.png")
    )
    for section in set(SECTIONS.values()):
        for figure in (tmp_path / "paper" / section / "figures").glob("*.png"):
            index = figure.with_name(f"{figure.stem}_policies.csv")
            assert tuple(pd.read_csv(index, nrows=0).columns) == POLICY_CSV_COLUMNS
    if reference_figures:
        assert figures == reference_figures
    else:
        assert "pareto_front_baseline_gm_nitrogen.png" in figures
        assert "pareto_front_disease_criticality_comparison.png" in figures
        assert "pareto_front_break_year_restriction_comparison.png" in figures
    risk_path = "risk_profiles/tables/pareto_risk_profile.csv"
    risk = pd.read_csv(tmp_path / "paper" / risk_path)
    assert list(risk.columns[4:]) == [
        "gross_margin_mean",
        "gross_margin_sd",
        "nitrogen_mean",
        "nitrogen_sd",
    ]
    paper = tmp_path / "paper"
    profitability = paper / "sensitivity/crop_characteristics"
    assert (profitability / "tables/sensitivity_summary_table_profit.tex").is_file()
    uses = pd.read_csv(policy_registry_path(paper, SECTIONS["profitability"]))
    assert {"scenario_optimum", "sensitivity_denominator", "comparison"} <= set(
        uses["role"]
    )
    assert uses.loc[uses["role"] == "comparison", "scenario"].tolist() == ["baseline"]
    scenario_optima = uses.loc[uses["role"] == "scenario_optimum"].set_index("scenario")
    for scenario in (
        "potato_more_profitable",
        "potato_less_profitable",
        "high_response",
        "low_response",
    ):
        bundle = paper / scenario_optima.loc[scenario, "bundle_path"]
        provenance = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert any(
            use["scenario"] == scenario
            and use["role"] == "comparison"
            and use["evaluation_scenario"] == "baseline"
            and (paper / use["evaluation_path"] / "evaluation.json").is_file()
            for use in provenance["uses"]
        )
    for weights in uses.loc[
        uses["role"] == "scenario_optimum", "scalarization_weights"
    ]:
        assert json.loads(weights) == {"gross_margin": 1, "nitrogen": 0}
    frontier = pd.read_csv(policy_registry_path(paper, SECTIONS["baseline-pareto"]))
    index = pd.read_csv(paper / "policies/policy-index.csv")
    assert index.reachable_policy_hash.is_unique
    assert frontier["policy_hash"].equals(frontier["policy_hash_full"])
    assert frontier["reachable_policy_hash"].equals(frontier["policy_hash_reachable"])
    assert frontier["n_state_time_pairs_full"].eq(72).all()
    assert frontier["n_state_time_pairs_reachable"].between(1, 72).all()
    assert frontier["policy_number"].notna().all()
    assert set(frontier["reachable_policy_hash"]) <= set(index["reachable_policy_hash"])
    trials = frontier[frontier["role"] == "search_trial"]
    assert set(trials["included_on_frontier"]) == {True, False}
    assert "gross_margin_only" in set(
        trials.loc[trials["included_on_frontier"], "policy_label"]
    )
    capped = pd.read_csv(policy_registry_path(paper, SECTIONS["nitrogen-limit"]))
    assert set(capped["nitrogen_limit"]) == {240, 500}
    for section in set(SECTIONS.values()):
        uses = pd.read_csv(policy_registry_path(paper, section))
        assert tuple(uses.columns) == POLICY_CSV_COLUMNS
        assert not uses.empty
        for relative in uses["evaluation_path"]:
            bundle = paper / relative
            assert (bundle / "evaluation.json").is_file()
            assert (bundle.parent.parent / "policy.pkl").is_file()
            with gzip.open(bundle / "state_occupancy.csv.gz", "rt") as file:
                occupancy = pd.read_csv(file)
            assert occupancy.groupby("time")[
                "probability"
            ].sum().tolist() == pytest.approx([1] * 7)
    assert set(
        pd.read_csv(policy_registry_path(paper, SECTIONS["risk-profile"]))[
            "evaluation_path"
        ]
    ) <= set(frontier["evaluation_path"])
    disease_indexes = list(
        (paper / "sensitivity/disease/figures").glob("*_policies.csv")
    )
    assert len(disease_indexes) == 3
    for path in disease_indexes:
        points = pd.read_csv(path)
        coordinates = pd.read_csv(
            path.with_name(path.name.removesuffix("_policies.csv") + ".csv")
        )
        assert points.columns[:2].tolist() == ["policy_hash_short", "policy_hash"]
        assert points["source_row"].tolist() == list(range(1, len(coordinates) + 1))
        assert points["archive_status"].eq("archived").all()
        pd.testing.assert_frame_equal(
            points[["x_value", "y_value"]], coordinates[["x_value", "y_value"]]
        )
    trajectory = pd.read_csv(
        profitability
        / "figures/profitability_comparison_expected_potato_disease_level_per_field_policies.csv"
    )
    assert len(trajectory) == 35
    assert trajectory["evaluation_scenario"].eq("baseline").all()
    limits = pd.read_csv(
        paper
        / SECTIONS["nitrogen-limit"]
        / "tables/nitrogen_limit_results_policies.csv"
    )
    assert limits["archive_status"].tolist() == ["no_policy", "archived", "archived"]
    for section in set(SECTIONS.values()):
        for index in (paper / section / "tables").glob("*_policies.csv"):
            table = index.with_name(index.name.removesuffix("_policies.csv") + ".csv")
            uses = pd.read_csv(index)
            assert tuple(uses.columns) == POLICY_CSV_COLUMNS
            assert len(uses) == len(pd.read_csv(table))

    partial = run_paper_workflow(
        ["risk-profile", "baseline-pareto"],
        config_root=config,
        output_root=tmp_path / "partial",
    )
    assert partial == ("baseline-pareto", "risk-profile")
    assert partial == tuple(name for name in full if name in partial)
    assert (tmp_path / "paper" / risk_path).read_bytes() == (
        tmp_path / "partial" / risk_path
    ).read_bytes()
    assert selected_components(["fixed-rotations"]) == ("baseline", "fixed-rotations")


@pytest.mark.skipif(not (PAPER_REFERENCE / "baseline").exists(), reason="Reference baseline archive is not installed")
def test_reference_policy_and_fixed_rotation() -> None:
    config = load_model_config(CONFIG_ROOT / "models" / "baseline.yaml")
    mdp = build_mdp(config)
    artifact = load_policy_artifact(
        baseline_policy_path(PAPER_REFERENCE),
        mdp=mdp,
        model_config=config,
        model_config_sha256=config["_model_config_sha256"],
        model_implementation_sha256=config["_model_implementation_sha256"],
    )
    comparison = pd.read_csv(
        PAPER_REFERENCE / "baseline/tables/policy_comparison_table.csv"
    )
    comparison = comparison.set_index("policy_name")
    objectives = ["gross_margin", "nitrogen"]
    for name, policy in (
        ("gross_margin_only", artifact.policy),
        ("fixed_rotation_3", FixedRotationPolicy(break_years=3)),
    ):
        result = evaluate_policy_exact(
            mdp,
            policy,
            policy_name=name,
            policy_type="reference",
            objective_names=objectives,
        )
        for objective in objectives:
            assert result.objective_totals[objective] == pytest.approx(
                comparison.loc[name, objective], rel=1e-9
            )
    assert artifact.metadata["objective_value"] == pytest.approx(
        comparison.loc["gross_margin_only", "gross_margin"], rel=1e-9
    )


@pytest.mark.skipif(not (PAPER_REFERENCE / "risk_profiles").exists(), reason="Reference risk archive is not installed")
def test_reference_fixed_rotation_risk_is_exact() -> None:
    mdp = build_mdp(load_model_config(CONFIG_ROOT / "models" / "baseline.yaml"))
    reference = pd.read_csv(
        PAPER_REFERENCE / "risk_profiles/tables/pareto_risk_profile.csv"
    )
    policy_name = "fixed_rotation_1_break_years"
    policy = FixedRotationPolicy(break_years=1)
    objectives = ["gross_margin", "nitrogen"]
    evaluation = evaluate_policy_exact(
        mdp,
        policy,
        policy_name=policy_name,
        policy_type="fixed_rotation",
        objective_names=objectives,
    )
    summary = pd.DataFrame(
        exact_policy_objective_summary(mdp, policy, evaluation, objectives)
    ).set_index("objective")
    expected = reference.set_index("policy_name").loc[policy_name]
    for objective in objectives:
        assert summary.loc[objective, "mean"] == pytest.approx(
            expected[f"{objective}_mean"]
        )
        assert summary.loc[objective, "standard_deviation"] == pytest.approx(
            expected[f"{objective}_sd"]
        )


@pytest.mark.parametrize(
    ("horizon", "mean", "variance"), [(2, 1.0, 3.0), (3, 2.0, 4.0)]
)
def test_exact_trajectory_variance_includes_dependence_between_years(
    horizon: int, mean: float, variance: float
) -> None:
    class PersistentRewardMDP(ToyMDP):
        def transition_probabilities(self, state, action, time):
            if time == 0:
                return ((self.low, 0.75), (self.goal, 0.25))
            if time == 2:
                return ((self.low, 0.5), (self.goal, 0.5))
            return ((state, 1.0),)

        def reward(self, state, action, next_state, time):
            return 2.0 if next_state == self.goal else 0.0

    mdp = PersistentRewardMDP(horizon=horizon)
    policy = DeterministicPolicy()
    evaluation = evaluate_policy_exact(mdp, policy, "test", "test", ["reward"])
    (summary,) = exact_policy_objective_summary(mdp, policy, evaluation, ["reward"])
    # The first two years always pay the same reward. The third adds an independent draw.
    assert summary["mean"] == pytest.approx(mean)
    assert summary["standard_deviation"] == pytest.approx(variance**0.5)


def test_nitrogen_cap_starts_from_the_unrestricted_state() -> None:
    models = CONFIG_ROOT / "models"
    baseline = build_mdp(load_model_config(models / "baseline.yaml"))
    capped = build_mdp(load_model_config(models / "nitrogen_limit.yaml"))
    assert capped.initial_state() == baseline.initial_state()


def test_crop_action_uses_ordered_field_allocations() -> None:
    assert CropRotationAction.from_strings(("P", "W", "P")).as_strings() == (
        "P",
        "W",
        "P",
    )
    with pytest.raises(ValueError, match="at least one crop"):
        CropRotationAction.from_strings(())
