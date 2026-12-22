"""Write the paper's expected values and standard deviations by policy."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def write_pareto_risk_table(
    csv_path: Path,
    output_path: Path,
    data_output_path: Path,
    shared_labels: dict[str, tuple[int, str]] | None = None,
) -> None:
    """Write the exact gross-margin and leaching statistics of trajectory totals."""
    statistics = pd.read_csv(csv_path)
    objectives = ("gross_margin", "nitrogen")
    policies = ["policy_id", "policy_name", "policy_type"]
    statistics = statistics[statistics["objective"].isin(objectives)]
    order = pd.MultiIndex.from_frame(statistics[policies].drop_duplicates())
    values = statistics.pivot(
        index=policies, columns="objective", values=["mean", "standard_deviation"]
    ).reindex(order)
    if (
        values.empty
        or set(values.columns.get_level_values("objective")) != set(objectives)
        or values.isna().any().any()
    ):
        raise ValueError(f"Incomplete policy risk statistics in {csv_path}")
    values = values[
        [
            (statistic, goal)
            for goal in objectives
            for statistic in ("mean", "standard_deviation")
        ]
    ]
    values.columns = [
        f"{goal}_{'sd' if statistic == 'standard_deviation' else statistic}"
        for statistic, goal in values.columns
    ]
    values = values.reset_index()

    latex_labels = []
    plain_labels = []
    dynamic_index = 0
    for row in values.itertuples(index=False):
        if row.policy_type == "optimized":
            dynamic_index += 1
            number, group = (
                shared_labels[row.policy_name] if shared_labels else (dynamic_index, "")
            )
            latex, plain = _dynamic_label(row.policy_name, number)
            if group.startswith("$"):
                latex = latex.replace(
                    rf"$\pi_{{{number}}}$", rf"$\hat{{\pi}}_{{{number}}}$"
                )
                plain = "hat_" + plain
        else:
            match = re.fullmatch(r"fixed_rotation_(\d+)_break_years", row.policy_name)
            if match is None:
                raise ValueError(f"Unexpected risk-profile policy {row.policy_name!r}")
            breaks = int(match.group(1))
            latex = rf"$\hat{{\pi}}_{{{breaks}}}$ ({breaks} break years)"
            plain = f"hat_pi_{breaks} ({breaks} break years)"
        latex_labels.append(latex)
        plain_labels.append(plain)

    columns = ["gross_margin_mean", "gross_margin_sd", "nitrogen_mean", "nitrogen_sd"]
    values.insert(0, "policy_label", plain_labels)
    data_output_path.parent.mkdir(parents=True, exist_ok=True)
    values[["policy_label", *policies, *columns]].to_csv(data_output_path, index=False)

    lines = [
        r"\begin{table}[tb]",
        r"    \centering",
        r"    \caption{Expected gross margin and nitrogen leaching by policy.",
        (
            r"    Means and standard deviations (SD) are calculated exactly for "
            r"farm-level totals over the planning horizon under the crop-rotation MDP.}"
        ),
        r"    \label{tab:policy_risk_profiles}",
        r"    \begin{tabularx}{\linewidth}{@{}Xrrrr@{}}",
        r"        \toprule",
        r"        & \multicolumn{2}{c}{Gross margin (EUR)} & \multicolumn{2}{c}{Nitrogen leaching (kg N)} \\",
        r"        \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"        Policy & Mean & SD & Mean & SD \\",
        r"        \midrule",
    ]
    previous_type = "optimized"
    for label, (policy_type, *metrics) in zip(
        latex_labels,
        values[["policy_type", *columns]].itertuples(index=False, name=None),
        strict=True,
    ):
        if policy_type != previous_type:
            lines.append(r"        \midrule")
        lines.append(
            "        "
            + " & ".join([label, *(f"{value:,.2f}" for value in metrics)])
            + r" \\"
        )
        previous_type = policy_type
    lines.extend([r"        \bottomrule", r"    \end{tabularx}", r"\end{table}", ""])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _dynamic_label(policy_name: str, index: int) -> tuple[str, str]:
    math_label = rf"$\pi_{{{index}}}$"
    plain = f"pi_{index}"
    endpoint = {
        "nitrogen_only": "Nitrogen only",
        "gross_margin_only": "Gross margin only",
    }.get(policy_name)
    if endpoint is not None:
        return f"{math_label} ({endpoint})", f"{plain} ({endpoint})"
    match = re.search(r"gross_margin_([0-9]+(?:\.[0-9]+)?)", policy_name)
    if match is None:
        return math_label, plain
    weight = float(match.group(1))
    return (
        rf"{math_label} ($w_{{\mathrm{{GM}}}}={weight:.6f}$)",
        f"{plain} (w_GM={weight:.6f})",
    )
