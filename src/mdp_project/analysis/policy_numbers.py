"""Shared paper labels. Connected groups are not pairwise equality tests."""

import csv
from itertools import combinations
from pathlib import Path

import pandas as pd

from mdp_project.analysis.paper_policy_artifacts import (
    policy_registry_path,
    write_policy_csv,
)
from mdp_project.analysis.paper_policy_indexes import PARETO_OUTPUTS
from mdp_project.analysis.paper_risk_table import write_pareto_risk_table
from mdp_project.analysis.policy_fingerprint import compare_identities
from mdp_project.scripts.plot_saved_pareto_fronts import (
    DEFAULT_OBJECTIVE_DIRECTIONS,
    _plot_fronts,
)


def policy_numbers(rows):
    """Match update_case_policy_index in model.Rnw using deterministic union-find."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in ("policy_hash", "reachable_policy_hash"):
        first = {}
        for i, row in enumerate(rows):
            if not row.get(key):
                raise ValueError(f"Missing {key} in policy index")
            a, b = root(i), root(first.setdefault(row[key], i))
            parent[max(a, b)] = min(a, b)

    fixed = {}
    for i, row in enumerate(rows):
        if row.get("policy_type") == "fixed_rotation":
            k = int(row["break_years"])
            if fixed.setdefault(root(i), k) != k:
                raise ValueError("Conflicting fixed rotations in a shared policy group")

    dynamic = {}
    labels = {}
    for i, row in enumerate(rows):
        group = root(i)
        if group in fixed:
            k = fixed[group]
            label = rf"$\hat{{{k}}}$"
        else:
            k = dynamic.setdefault(group, len(dynamic) + 1)
            label = str(k)
        labels[row["reachable_policy_hash"]] = (k, label)
    return labels


def _render_front(path, rows):
    """Draw the already computed points with the final cross-scenario labels."""
    stem = path.name.removesuffix("_policies.csv")
    points = pd.read_csv(path.with_name(stem + ".csv"))
    points["shared_label"] = [
        ("hat_pi_" if row["shared_policy_label"].startswith("$") else "pi_")
        + str(row["policy_number"])
        for row in rows
    ]
    points = points.rename(
        columns={"scenario_id": "front_id", "display_name": "front_display_name"}
    )
    fronts = [
        {"display_name": frame["front_display_name"].iloc[0], "plot_points": frame}
        for _, frame in points.groupby("front_id", sort=False)
    ]
    _plot_fronts(
        fronts=fronts,
        objective_pair=("gross_margin", "nitrogen"),
        objective_directions=DEFAULT_OBJECTIVE_DIRECTIONS,
        output_path=path.with_name(stem + ".png"),
        annotate_policies=True,
    )


def _comparisons(directory, rows):
    """Report within-context comparisons independently of the transitive labels."""
    contexts = {}
    for row in rows:
        context = contexts.setdefault(row["evaluation_context_hash"], {})
        context[row["policy_hash"]] = row
    with (directory / "policy-equivalence.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "evaluation_context_hash",
                "policy_hash_a",
                "policy_hash_b",
                "classification",
                "policies_equal",
            ]
        )
        for context, rules in contexts.items():
            for a, b in combinations(rules.values(), 2):
                result = compare_identities(a, b)
                writer.writerow(
                    [
                        context,
                        a["policy_hash"],
                        b["policy_hash"],
                        result["classification"],
                        result["policies_equal"],
                    ]
                )


def _update_risk_table(root, path, rows, labels):
    source = (
        root / "analysis/sensitivity/baseline/pareto/policy_evaluation_exact_risk.csv"
    )
    lookup = {row["policy_label"]: labels[row["reachable_policy_hash"]] for row in rows}
    target = path.with_name("pareto_risk_profile.csv")
    write_pareto_risk_table(source, target.with_suffix(".tex"), target, lookup)
    for row, label in zip(rows, pd.read_csv(target)["policy_label"], strict=True):
        row["table_label"] = label


def publish_numbers(root: Path, sections):
    """Rebuild the common index after a full or selected run, including retained sections."""
    files = {}
    fronts = []
    for component, stems in PARETO_OUTPUTS.items():
        for stem in stems:
            fronts.append(
                root / sections[component] / "figures" / f"{stem}_policies.csv"
            )
    registries = [
        policy_registry_path(root, section)
        for section in dict.fromkeys(sections.values())
    ]
    caps = (
        root / sections["nitrogen-limit"] / "tables/nitrogen_limit_results_policies.csv"
    )
    paths = [*fronts, caps, *registries]
    for registry in registries:
        paths.extend(sorted(registry.parent.glob("*/*_policies.csv")))
    for path in dict.fromkeys(paths):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
                if rows and "reachable_policy_hash" in rows[0]:
                    files[path] = rows

    # Figure order first. Trials not displayed on any frontier come last.
    evaluations = [
        r
        for p in registries
        for r in files.get(p, [])
        if r.get("reachable_policy_hash")
    ]
    ordered = [
        r
        for p in [*fronts, caps]
        for r in files.get(p, [])
        if r.get("reachable_policy_hash")
    ]
    labels = policy_numbers(ordered + evaluations)
    if not labels:
        return
    for path, rows in files.items():
        for row in rows:
            if key := row.get("reachable_policy_hash"):
                row["policy_number"], row["shared_policy_label"] = labels[key]
        if path.name == "pareto_risk_profile_policies.csv":
            _update_risk_table(root, path, rows, labels)
        write_policy_csv(path, rows)
        if path in fronts:
            _render_front(path, rows)

    directory = root / "policies"
    with (directory / "policy-index.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "reachable_policy_hash",
                "policy_type",
                "break_years",
                "policy_number",
                "policy_label",
            ]
        )
        for digest, (number, label) in labels.items():
            fixed = label.startswith("$")
            writer.writerow(
                [
                    digest,
                    "fixed_rotation" if fixed else "optimized",
                    number if fixed else "",
                    number,
                    label,
                ]
            )
    write_policy_csv(directory / "policy-evaluations.csv", evaluations)
    _comparisons(directory, evaluations)
