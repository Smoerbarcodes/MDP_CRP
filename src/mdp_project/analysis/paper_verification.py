"""Compare regenerated paper results with the archived numbers."""

import csv
import json
from collections.abc import Sequence
from math import isclose
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from mdp_project.analysis.paper_policy_artifacts import (
    IDENTITY_COLUMNS,
    policy_registry_path,
)
from mdp_project.analysis.paper_workflow import PAPER_REFERENCE, SECTIONS

RESULTS = {
    "fixed-rotations": ("tables/policy_comparison_table.csv",),
    "baseline-pareto": ("figures/pareto_front_baseline_gm_nitrogen.csv",),
    "profitability": (
        "tables/sensitivity_summary_table.csv",
        "tables/sensitivity_summary_table_profit.tex",
        "figures/profitability_comparison_expected_potato_disease_level_per_field.csv",
    ),
    "disease-sensitivity": (
        "figures/pareto_front_disease_criticality_comparison.csv",
        "figures/pareto_front_less_critical_disease_with_fixed_rotations.csv",
        "figures/pareto_front_more_critical_disease_with_fixed_rotations.csv",
    ),
    "potato-restrictions": (
        "figures/pareto_front_break_year_restriction_comparison.csv",
    ),
    "nitrogen-limit": ("tables/nitrogen_limit_results.csv",),
    "risk-profile": (
        "tables/pareto_risk_profile.csv",
        "tables/pareto_risk_profile.tex",
    ),
}


def verify_paper_outputs(
    components: Sequence[str],
    reference: Path = PAPER_REFERENCE,
    reproduced: Path = PAPER_REFERENCE / "reproduced",
) -> None:
    """Check paper table and figure data using floating-point tolerances."""
    if "baseline" in components:
        expected = _baseline_objective(reference)
        actual = _baseline_objective(reproduced)
        if not isclose(actual, expected, rel_tol=1e-9):
            raise AssertionError(
                "The initial baseline objective differs from the paper policy"
            )
        print("Verified baseline objective")
    for component in components:
        for file in RESULTS.get(component, ()):
            actual_path = reproduced / SECTIONS[component] / file
            expected_path = reference / SECTIONS[component] / file
            try:
                if actual_path.suffix == ".tex":
                    if actual_path.read_text(
                        encoding="utf-8"
                    ) != expected_path.read_text(encoding="utf-8"):
                        raise AssertionError("LaTeX table differs")
                else:
                    assert_frame_equal(
                        _comparable_data(actual_path),
                        _comparable_data(expected_path),
                        check_dtype=False,
                        check_exact=False,
                        rtol=1e-9,
                        atol=1e-7,
                    )
            except AssertionError as error:
                raise AssertionError(
                    f"Paper reference mismatch in {file}\n{error}"
                ) from error
            print(f"Verified {file}")


def baseline_policy_path(snapshot: Path) -> Path:
    """Find the baseline gross-margin evaluation bundle in a paper snapshot."""
    index = policy_registry_path(snapshot, SECTIONS["baseline"])
    if not index.is_file():
        index = index.with_name("policies.csv")
    with index.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["component"] == "baseline" and row["role"] == "gross_margin_optimum":
                return snapshot / row["evaluation_path"]
    raise ValueError(f"No baseline gross-margin policy in {snapshot}")


def _baseline_objective(snapshot: Path) -> float:
    path = baseline_policy_path(snapshot) / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))["artifact_metadata"][
        "objective_value"
    ]


def _comparable_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    columns = [
        column
        for column in data
        if column
        not in {
            "artifact_path",
            "policy_artifact_path_if_available",
            *IDENTITY_COLUMNS,
            "policy_hash",
            "policy_hash_short",
            "evaluation_context_hash",
        }
        and not column.startswith("runtime_")
    ]
    return data[columns]
