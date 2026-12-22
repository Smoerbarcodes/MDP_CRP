"""Link every reported point or table row to its policy evaluation."""

import csv
import json
from collections.abc import Iterable
from math import isclose
from pathlib import Path
from typing import Any

from mdp_project.analysis.paper_policy_artifacts import write_policy_csv

PARETO_COLUMNS = ("front_id", "objective_x", "x_value", "objective_y", "y_value")
TABLE_COLUMNS = {
    "policy_comparison_table": ("gross_margin", "nitrogen"),
    "sensitivity_summary_table": (
        "gross_margin",
        "gross_margin_percent_change_from_baseline",
        "nitrogen",
        "nitrogen_percent_change_from_baseline",
        "high_pressure_count",
        "high_pressure_count_percent_change_from_baseline",
    ),
    "pareto_risk_profile": (
        "table_label",
        "gross_margin_mean",
        "gross_margin_sd",
        "nitrogen_mean",
        "nitrogen_sd",
    ),
}
PARETO_OUTPUTS = {
    "baseline-pareto": ("pareto_front_baseline_gm_nitrogen",),
    "disease-sensitivity": (
        "pareto_front_disease_criticality_comparison",
        "pareto_front_less_critical_disease_with_fixed_rotations",
        "pareto_front_more_critical_disease_with_fixed_rotations",
    ),
    "potato-restrictions": ("pareto_front_break_year_restriction_comparison",),
}
TABLE_OUTPUTS = {
    "fixed-rotations": "policy_comparison_table",
    "profitability": "sensitivity_summary_table",
    "risk-profile": "pareto_risk_profile",
    "nitrogen-limit": "nitrogen_limit_results",
}
DISEASE_METRIC = "expected_potato_disease_level_per_field"
INTENSITY_METRIC = "expected_potato_intensity_level_per_field"
PROFITABILITY_FIGURE = f"profitability_comparison_{DISEASE_METRIC}"
BASELINE_FIGURES = {
    DISEASE_METRIC: ("expected_components_by_time", (DISEASE_METRIC,)),
    INTENSITY_METRIC: ("expected_components_by_time", (INTENSITY_METRIC,)),
    "gross_margin_over_time": ("objective_by_time", ("gross_margin",)),
    "nitrogen_over_time": ("objective_by_time", ("nitrogen",)),
    "total_objectives": ("objective_totals", ("gross_margin", "nitrogen")),
    "total_objectives_with_nitrogen": (
        "objective_totals",
        ("gross_margin", "nitrogen"),
    ),
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _match(policies: list[dict], **criteria: Any) -> dict:
    matches = {
        row["evaluation_path"]: row
        for row in policies
        if all(row.get(key) == value for key, value in criteria.items())
    }
    if len(matches) > 1:
        raise ValueError(f"Ambiguous policy evaluation for {criteria}")
    return next(iter(matches.values()), {})


def _point(
    policy: dict,
    row_number: int,
    *,
    archive_status: str = "policy_not_archived",
    **values,
) -> dict:
    row = {**policy, **values, "source_row": row_number}
    row["archive_status"] = "archived" if policy else archive_status
    row["evaluation_scenario"] = row.get("evaluation_scenario") or row.get("scenario")
    return row


def _pareto_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    front_id = row.get("front_id") or row["scenario_id"]
    scenario = {
        "baseline_profit_nitrogen": "baseline",
        "profit_nitrogen_break_year_restriction": "potato_intensity",
    }.get(front_id, front_id)
    return scenario, row["policy_name"], row["x_value"], row["y_value"]


def _weights(row: dict[str, str]) -> dict[str, float]:
    return {
        key.removeprefix("weight_"): float(value)
        for key, value in row.items()
        if key.startswith("weight_") and value
    }


def _pareto_rows(
    source: list[dict[str, str]], policies: list[dict], combined: list[dict[str, str]]
) -> Iterable[dict]:
    retained = [
        row
        for row in policies
        if row["role"] != "search_trial"
        or row.get("included_on_frontier") in (True, "True")
    ]
    for row_number, row in enumerate(source, start=1):
        scenario, label, gross_margin, nitrogen = _pareto_key(row)
        candidates = [
            policy
            for policy in retained
            if policy.get("scenario") == scenario
            and policy.get("policy_label") == label
            and isclose(
                float(policy["expected_gross_margin"]),
                float(gross_margin),
                rel_tol=1e-9,
                abs_tol=1e-7,
            )
            and isclose(
                float(policy["expected_nitrogen_leaching"]),
                float(nitrogen),
                rel_tol=1e-9,
                abs_tol=1e-7,
            )
        ]
        weights = _weights(row)
        if not weights:
            for other in combined:
                other_scenario, other_label, other_gross_margin, other_nitrogen = (
                    _pareto_key(other)
                )
                if (
                    (scenario, label) == (other_scenario, other_label)
                    and isclose(
                        float(gross_margin),
                        float(other_gross_margin),
                        rel_tol=1e-9,
                        abs_tol=1e-7,
                    )
                    and isclose(
                        float(nitrogen),
                        float(other_nitrogen),
                        rel_tol=1e-9,
                        abs_tol=1e-7,
                    )
                ):
                    weights = _weights(other)
                    break
        if len({policy["evaluation_path"] for policy in candidates}) > 1 and weights:
            candidates = [
                policy
                for policy in candidates
                if all(
                    isclose(
                        weight, _policy_weights(policy).get(objective, 0), abs_tol=1e-12
                    )
                    for objective, weight in weights.items()
                )
            ]
        policy = _match(candidates)
        values = {key: row.get(key) for key in PARETO_COLUMNS}
        values["front_id"] = row.get("front_id") or scenario
        yield _point(
            policy,
            row_number,
            **values,
            scenario=scenario,
            policy_label=label,
            policy_type=row["policy_type"],
            scalarization_weights=weights or _policy_weights(policy),
        )


def _policy_weights(policy: dict) -> dict:
    weights = policy.get("scalarization_weights", {})
    return json.loads(weights) if isinstance(weights, str) else weights


def _cap_rows(source: list[dict[str, str]], policies: list[dict]) -> Iterable[dict]:
    by_cap = {float(row["nitrogen_limit"]): row for row in policies}
    for row_number, row in enumerate(source, start=1):
        status = row["status"]
        policy = by_cap.get(float(row["nitrogen_limit"]), {}) if status == "ok" else {}
        yield _point(
            policy,
            row_number,
            archive_status="policy_not_archived" if status == "ok" else "no_policy",
            scenario="nitrogen_limit",
            **row,
        )


def _table_rows(
    stem: str, source: list[dict[str, str]], policies: list[dict]
) -> Iterable[dict]:
    for row_number, row in enumerate(source, start=1):
        label = row["policy_name"]
        scenario = row.get("scenario_id", "baseline")
        if stem == "sensitivity_summary_table":
            policy = _match(
                policies, scenario=scenario, role="scenario_optimum", policy_label=label
            )
        elif stem == "policy_comparison_table":
            policy = _match(
                policies, scenario=scenario, role="comparison", policy_label=label
            )
        else:
            policy = _match(policies, scenario=scenario, policy_label=label)
        values = {key: row.get(key) for key in TABLE_COLUMNS[stem]}
        if stem == "pareto_risk_profile":
            values["table_label"] = row["policy_label"]
        yield _point(
            policy,
            row_number,
            **values,
            policy_label=label,
            policy_type=row["policy_type"],
            scenario=scenario,
        )


def _baseline_figure_rows(
    source: list[dict[str, str]], policies: list[dict], metrics: tuple[str, ...]
) -> Iterable[dict]:
    for row_number, row in enumerate(source, start=1):
        label = row["policy_name"]
        policy = _match(
            policies, role="comparison", scenario="baseline", policy_label=label
        )
        for metric in metrics:
            yield _point(
                policy,
                row_number,
                policy_label=label,
                policy_type=row["policy_type"],
                scenario="baseline",
                time=row.get("time"),
                metric=metric,
                value=row[metric],
            )


def _profitability_figure_rows(
    source: list[dict[str, str]], policies: list[dict]
) -> Iterable[dict]:
    for row_number, row in enumerate(source, start=1):
        label = row["scenario"]
        lookup_label = "baseline" if label == "Baseline" else label
        policy = _match(policies, role="comparison", policy_label=lookup_label)
        for column, value in row.items():
            if column.startswith("time_") and value:
                yield _point(
                    policy,
                    row_number,
                    policy_label=label,
                    time=column.removeprefix("time_"),
                    metric=DISEASE_METRIC,
                    value=value,
                )


def write_output_policy_indexes(
    component: str,
    section: Path,
    policies: list[dict],
    *,
    baseline_plot_data: Path | None = None,
    historical: bool = False,
) -> None:
    """Write sidecars using the original display data and evaluation provenance."""
    figures = section / "figures"
    tables = section / "tables"

    def publish(directory: Path, stem: str, rows: Iterable[dict]) -> None:
        points = [{**row, "component": component} for row in rows]
        if not historical and any(
            row["archive_status"] == "policy_not_archived" for row in points
        ):
            raise ValueError(f"Missing policy evaluation for {directory / stem}")
        write_policy_csv(directory / f"{stem}_policies.csv", points)

    fronts = PARETO_OUTPUTS.get(component, ())
    combined = []
    for stem in fronts:
        path = figures / f"{stem}.csv"
        if not path.is_file() and historical:
            continue
        source = _read(path)
        if stem == "pareto_front_disease_criticality_comparison":
            combined = source
        publish(figures, stem, _pareto_rows(source, policies, combined))

    if component in TABLE_OUTPUTS:
        stem = TABLE_OUTPUTS[component]
        source = _read(tables / f"{stem}.csv")
        rows = (
            _cap_rows(source, policies)
            if component == "nitrogen-limit"
            else _table_rows(stem, source, policies)
        )
        publish(tables, stem, rows)

    if component == "fixed-rotations":
        if baseline_plot_data is None:
            raise ValueError("The fixed-rotation figure data directory is required")
        for suffix, (source_stem, metrics) in BASELINE_FIGURES.items():
            stem = f"policy_comparison_{suffix}"
            if not (figures / f"{stem}.png").is_file() and historical:
                continue
            rows = _baseline_figure_rows(
                _read(baseline_plot_data / f"{source_stem}.csv"),
                policies,
                metrics,
            )
            publish(figures, stem, rows)
    elif component == "profitability":
        rows = _profitability_figure_rows(
            _read(figures / f"{PROFITABILITY_FIGURE}.csv"), policies
        )
        publish(figures, PROFITABILITY_FIGURE, rows)
    elif component == "nitrogen-limit":
        stem = "nitrogen_limit_gross_margin_plot"
        rows = _cap_rows(_read(figures / f"{stem}.csv"), policies)
        publish(figures, stem, rows)
