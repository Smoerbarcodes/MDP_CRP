"""LaTeX table writers for policy evaluation and comparison summaries."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

TABLE_COLUMNS = (
    ("gross_margin", "Gross margin (EUR)"),
    ("nitrogen", "Nitrogen leaching (kg N)"),
    ("expected_potato_field_years", "Expected potato field-years"),
    ("expected_return_time_to_potato", "Return time to potato (years)"),
)

SENSITIVITY_TABLE_COLUMNS = (
    ("gross_margin", "Gross-margin (change from baseline)"),
    ("nitrogen", "Nitrogen leaching (change from baseline)"),
    ("high_pressure_count", "Expected occurrences of severe disease-level"),
)


def write_policy_performance_table(
    summary: pd.DataFrame,
    output_path: str | Path,
    *,
    caption: str | None = None,
    label: str = "tab:policy_comparison",
) -> None:
    """Write a policy-performance summary table with percent changes."""
    output_path = Path(output_path)
    if summary.empty:
        output_path.write_text("", encoding="utf-8")
        return

    required_columns = [
        "gross_margin",
        "nitrogen",
        "expected_potato_field_years",
        "expected_return_time_to_potato",
    ]
    if not all(column in summary for column in required_columns):
        output_path.write_text("", encoding="utf-8")
        return

    rows = _ordered_policy_rows(summary)
    reference = _reference_row(summary)
    lines = [
        r"\begin{table}[tb]",
        r"    \centering",
        r"    \small",
        "    \\caption{"
        + (
            caption
            or (
                "Performance and crop-rotation characteristics of the evaluated "
                "policies."
            )
        )
        + "}",
        f"    \\label{{{label}}}",
        r"    \begin{tabularx}{\linewidth}{Xrrrrrrrr}",
        r"        \toprule",
        r"        & \multicolumn{2}{c}{GM\textsuperscript{a}}",
        r"        & \multicolumn{2}{c}{N leach.\textsuperscript{b}}",
        r"        & \multicolumn{2}{c}{Potato years\textsuperscript{c}}",
        r"        & \multicolumn{2}{c}{Return time\textsuperscript{d}} \\",
        (
            r"        \cmidrule(lr){2-3}\cmidrule(lr){4-5}"
            r"\cmidrule(lr){6-7}\cmidrule(l){8-9}"
        ),
        (
            r"        Policy & Value & Pct. & Value & Pct. & Value & Pct. "
            r"& Value & Pct. \\"
        ),
        r"        \midrule",
    ]
    for _, row in rows.iterrows():
        values = _policy_performance_values(row, reference)
        lines.append(
            "        "
            + _escape_latex(_policy_display_name(row))
            + " & "
            + " & ".join(values)
            + r" \\"
        )
    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabularx}",
            r"    \begin{minipage}{\linewidth}\scriptsize",
            r"    \textsuperscript{a} Expected total gross margin (EUR).",
            r"    \textsuperscript{b} Expected total nitrogen leaching (kg N).",
            r"    \textsuperscript{c} Expected potato field-years.",
            r"    \textsuperscript{d} Expected return time to potato (years).",
            (
                r"    \textit{Pct.} is the percentage change relative to the "
                r"gross-margin optimal policy."
            ),
            r"    \end{minipage}",
            r"\end{table}",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_sensitivity_scalarization_table(
    summary: pd.DataFrame,
    output_path: str | Path,
    *,
    baseline_totals: Mapping[str, float],
    scalarization_weights: Mapping[str, float],
    scenario_ids: Iterable[str] | None = None,
    caption: str | None = None,
    label: str = "tab:sensitivity-table",
) -> None:
    """Write a scenario-level scalarization sensitivity table."""
    output_path = Path(output_path)
    rows = _sensitivity_table_rows(summary, baseline_totals)
    if scenario_ids is not None:
        rows = _filter_sensitivity_rows(rows, scenario_ids)
    available_columns = [
        (column, heading)
        for column, heading in SENSITIVITY_TABLE_COLUMNS
        if column in rows.columns or column in baseline_totals
    ]
    if rows.empty or not available_columns:
        output_path.write_text("", encoding="utf-8")
        return

    caption_text = caption or (
        "Results for different scenarios/parameter settings for the scalarisation "
        f"{_scalarization_latex(scalarization_weights)}"
    )
    lines = [
        r"\begin{table}[tbp]",
        r"    \centering",
        "    \\begin{tabularx}{\\linewidth}{@{}l"
        + "X" * len(available_columns)
        + "@{}}",
        r"        \toprule",
        "        Scenario & "
        + " & ".join(_escape_latex(heading) for _column, heading in available_columns)
        + r" \\",
        r"        \midrule",
    ]
    for _, row in rows.iterrows():
        values = [
            _format_sensitivity_value(
                row.get(column),
                row.get(f"{column}_percent_change_from_baseline"),
                baseline_totals.get(column),
            )
            for column, _heading in available_columns
        ]
        lines.append(
            "        "
            + _escape_latex(str(row.get("display_name", row.get("scenario_id", ""))))
        )
        lines.append("        & " + " & ".join(values) + r" \\")
    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabularx}",
            f"    \\caption{{{caption_text}}}",
            f"    \\label{{{label}}}",
            r"\end{table}",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _filter_sensitivity_rows(
    rows: pd.DataFrame,
    scenario_ids: Iterable[str],
) -> pd.DataFrame:
    if rows.empty or "scenario_id" not in rows:
        return rows
    requested = [str(scenario_id) for scenario_id in scenario_ids]
    order = {scenario_id: index for index, scenario_id in enumerate(requested)}
    filtered = rows[rows["scenario_id"].astype(str).isin(order)].copy()
    if filtered.empty:
        return rows
    filtered["_paper_order"] = filtered["scenario_id"].astype(str).map(order)
    return filtered.sort_values("_paper_order").drop(columns=["_paper_order"])


def _sensitivity_table_rows(
    summary: pd.DataFrame,
    baseline_totals: Mapping[str, float],
) -> pd.DataFrame:
    if summary.empty:
        rows = pd.DataFrame()
    elif "policy_type" in summary:
        rows = summary[summary["policy_type"] == "optimized"].copy()
    else:
        rows = summary.copy()

    baseline_mask = pd.Series(False, index=rows.index)
    if "scenario_id" in rows:
        baseline_mask |= rows["scenario_id"].astype(str).str.lower() == "baseline"
    if "display_name" in rows:
        baseline_mask |= rows["display_name"].astype(str).str.lower() == "baseline"

    baseline_rows = rows[baseline_mask]
    other_rows = rows[~baseline_mask]
    if baseline_rows.empty:
        baseline_row: dict[str, Any] = {
            "scenario_id": "baseline",
            "display_name": "Baseline",
        }
        for objective_name, value in baseline_totals.items():
            baseline_row[objective_name] = value
            baseline_row[f"{objective_name}_percent_change_from_baseline"] = 0.0
        baseline_rows = pd.DataFrame([baseline_row])
    return pd.concat([baseline_rows.head(1), other_rows], ignore_index=True)


def _format_sensitivity_value(
    value: Any,
    percent_change: Any,
    baseline_value: Any,
) -> str:
    value_float = _float_or_none(value)
    if value_float is None:
        return ""
    percent_float = _float_or_none(percent_change)
    if percent_float is None:
        baseline_float = _float_or_none(baseline_value)
        if baseline_float is None or math.isclose(baseline_float, 0.0, abs_tol=1e-12):
            percent_float = 0.0
        else:
            percent_float = 100.0 * (value_float - baseline_float) / abs(baseline_float)
    return f"{value_float:,.2f} ({percent_float:.2f}\\%)"


def _scalarization_latex(weights: Mapping[str, float]) -> str:
    values = [float(value) for value in weights.values()]
    if not values:
        return r"$\lambda=()$"
    lambdas = ",".join(rf"\lambda_{index}" for index in range(1, len(values) + 1))
    formatted_values = ",".join(f"{value:g}" for value in values)
    if len(values) == 1:
        return rf"$\lambda_1={formatted_values}$"
    return rf"$({lambdas})=({formatted_values})$"


def _reference_row(summary: pd.DataFrame) -> pd.Series:
    optimized = summary[summary.get("policy_type", "") == "optimized"]
    if not optimized.empty:
        return optimized.iloc[0]
    if "gross_margin" in summary:
        return summary.loc[summary["gross_margin"].astype(float).idxmax()]
    return summary.iloc[0]


def _ordered_policy_rows(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary.copy()
    if "policy_type" not in rows:
        return rows
    rows["_policy_order"] = rows.apply(_policy_order_key, axis=1)
    return rows.sort_values("_policy_order").drop(columns=["_policy_order"])


def _policy_order_key(row: pd.Series) -> tuple[int, float, str]:
    policy_type = str(row.get("policy_type", ""))
    if policy_type == "optimized":
        return (0, 0.0, str(row.get("policy_name", "")))
    if policy_type == "fixed_rotation":
        break_years = _policy_break_years(row)
        return (
            1,
            break_years if break_years is not None else math.inf,
            str(row.get("policy_name", "")),
        )
    return (2, math.inf, str(row.get("policy_name", "")))


def _policy_performance_values(row: pd.Series, reference: pd.Series) -> list[str]:
    specs = [
        ("gross_margin", "whole"),
        ("nitrogen", "whole"),
        ("expected_potato_field_years", "two"),
        ("expected_return_time_to_potato", "two"),
    ]
    values: list[str] = []
    for column, format_kind in specs:
        values.append(_format_policy_metric(row.get(column), format_kind))
        values.append(_format_policy_percent(row.get(column), reference.get(column)))
    return values


def _format_policy_metric(value: Any, format_kind: str) -> str:
    value_float = _float_or_none(value)
    if value_float is None:
        return ""
    if format_kind == "whole":
        return f"{value_float:,.0f}"
    return f"{value_float:,.2f}"


def _format_policy_percent(value: Any, reference_value: Any) -> str:
    value_float = _float_or_none(value)
    reference_float = _float_or_none(reference_value)
    if (
        value_float is None
        or reference_float is None
        or math.isclose(reference_float, 0.0, abs_tol=1e-12)
    ):
        return ""
    percent_change = 100.0 * (value_float - reference_float) / abs(reference_float)
    if math.isclose(percent_change, 0.0, abs_tol=1e-10):
        return r"$0\%$"
    sign = "+" if percent_change > 0.0 else ""
    return rf"${sign}{percent_change:.0f}\%$"


def _format_value_with_change(value: Any, reference_value: Any) -> str:
    value_float = _float_or_none(value)
    reference_float = _float_or_none(reference_value)
    if value_float is None:
        return ""
    formatted = f"{value_float:,.2f}"
    if reference_float is None or math.isclose(reference_float, 0.0, abs_tol=1e-12):
        return formatted
    percent_change = 100.0 * (value_float - reference_float) / reference_float
    if math.isclose(percent_change, 0.0, abs_tol=1e-10):
        return formatted
    sign = "+" if percent_change > 0.0 else ""
    return f"{formatted} (${sign}{percent_change:.2f}\\%$)"


def _float_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _policy_display_name(row: pd.Series) -> str:
    policy_type = str(row.get("policy_type", ""))
    if policy_type == "optimized":
        policy_name = str(row.get("policy_name", ""))
        if (
            policy_name in {"gross_margin_only", "profit_only"}
            or policy_name.startswith("scalarized_")
        ):
            return "Dynamic policy (optimal)"
        return _prettify_policy_name(policy_name)
    if policy_type == "fixed_rotation":
        break_years = _policy_break_years(row)
        if break_years is not None:
            return f"Fixed rotation ({int(break_years)} break years)"
        return "Fixed rotation"
    return str(row.get("policy_name", policy_type or "policy"))


def _prettify_policy_name(value: str) -> str:
    cleaned = value.replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else "Policy"


def _policy_break_years(row: pd.Series) -> int | None:
    break_years = row.get("break_years")
    if pd.notna(break_years):
        return int(float(break_years))
    policy_name = str(row.get("policy_name", ""))
    match = re.search(r"(?:break_?|rotation_)(\d+)", policy_name)
    if match:
        return int(match.group(1))
    return None


def _escape_latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in value)
