"""Run and export the analyses used in the crop-rotation paper."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mdp_project.analysis.paper_policy_artifacts import PolicyRecorder
from mdp_project.analysis.paper_policy_indexes import write_output_policy_indexes
from mdp_project.analysis.paper_risk_table import write_pareto_risk_table
from mdp_project.analysis.policy_numbers import publish_numbers
from mdp_project.analysis.sensitivity_workflow import (
    PAPER_SUMMARY_SCENARIOS,
    run_sensitivity_analysis,
)
from mdp_project.config.workflows import (
    CONFIG_ROOT,
    REPOSITORY_ROOT,
    scalarization_from_section,
)
from mdp_project.scripts.approximate_pareto_frontier import run_pareto_frontier
from mdp_project.scripts.compare_policies import compare_policies
from mdp_project.scripts.plot_saved_pareto_fronts import plot_saved_pareto_fronts
from mdp_project.scripts.run_nitrogen_limit_analysis import run_nitrogen_limit_analysis
from mdp_project.scripts.solve_policy import solve_and_save_policy
from mdp_project.utils.config import load_config

PAPER_REFERENCE = REPOSITORY_ROOT / "Paper_outputs"

SECTIONS = {
    "baseline": "baseline",
    "fixed-rotations": "baseline",
    "baseline-pareto": "pareto_frontier",
    "profitability": "sensitivity/crop_characteristics",
    "disease-sensitivity": "sensitivity/disease",
    "potato-restrictions": "production_restrictions/potato_intensity",
    "nitrogen-limit": "production_restrictions/nitrogen_limits",
    "risk-profile": "risk_profiles",
}

COMPONENTS = {
    "baseline": (),
    "fixed-rotations": ("baseline",),
    "baseline-pareto": (),
    "profitability": (),
    "disease-sensitivity": ("baseline-pareto",),
    "potato-restrictions": ("baseline-pareto",),
    "nitrogen-limit": (),
    "risk-profile": ("baseline-pareto",),
}


def selected_components(requested: Sequence[str] | None = None) -> tuple[str, ...]:
    """Include prerequisite analyses and return the canonical execution order."""
    if requested is None:
        return tuple(COMPONENTS)
    selected = set()
    pending = list(requested)
    while pending:
        name = pending.pop()
        if name not in selected:
            pending.extend(COMPONENTS[name])
            selected.add(name)
    return tuple(name for name in COMPONENTS if name in selected)


def run_paper_workflow(
    components: Sequence[str] | None = None,
    *,
    config_root: Path = CONFIG_ROOT,
    output_root: Path = PAPER_REFERENCE / "reproduced",
) -> tuple[str, ...]:
    """Run the paper analyses for the requested components and their prerequisites."""
    run = PaperRun(config_root, output_root)
    order = selected_components(components)
    for name in order:
        print(f"Running {name}", flush=True)
        getattr(run, name.replace("-", "_"))()
        recorder = run.recorders[name]
        recorder.finish()
        write_output_policy_indexes(
            name,
            run.output / SECTIONS[name],
            recorder.rows,
            baseline_plot_data=run.fixed_comparison_data,
        )
    publish_numbers(run.output, SECTIONS)
    print(f"Paper figures, tables and policies: {run.output}", flush=True)
    return order


class PaperRun:
    """Paths and shared analysis settings for a single reproduction run."""

    def __init__(self, config_root: Path, output_root: Path) -> None:
        self.config = config_root / "paper"
        self.models = config_root / "models"
        self.settings = load_config(self.config / "settings.yaml")
        self.output = output_root.resolve()
        self.analysis = self.output / "analysis"
        self.recorders: dict[str, PolicyRecorder] = {}
        self.fixed_comparison_data: Path | None = None

    def _section(
        self,
        component: str,
        *,
        index_filter: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[Path, Path, PolicyRecorder]:
        path = self.output / SECTIONS[component]
        figures = path / "figures"
        tables = path / "tables"
        figures.mkdir(parents=True, exist_ok=True)
        tables.mkdir(parents=True, exist_ok=True)
        recorder = PolicyRecorder(
            self.output, SECTIONS[component], component, index_filter=index_filter
        )
        self.recorders[component] = recorder
        return figures, tables, recorder

    def baseline(self) -> None:
        _, _, recorder = self._section("baseline")
        summary = solve_and_save_policy(
            self.config / "solve_baseline.yaml", policy_recorder=recorder
        )
        self.baseline_policy = Path(summary["artifact_dir"])
        print(f"Initial gross margin: {summary['objective_value']:.8g}", flush=True)

    def fixed_rotations(self) -> None:
        figures, tables, recorder = self._section("fixed-rotations")
        result = compare_policies(
            self.config / "compare_fixed.yaml",
            output_dir=self.analysis,
            policy_paths={"gross_margin_only": self.baseline_policy},
            policy_recorder=recorder,
        )
        source = Path(result["output_directory"])
        self.fixed_comparison_data = source
        shutil.copyfile(
            source / "policy_comparison_table.tex",
            tables / "policy_comparison_table.tex",
        )
        self._copy_csv(
            source / "policy_comparison.csv",
            tables / "policy_comparison_table.csv",
            "artifact_path",
        )
        for plot in (source / "plots").glob("*.png"):
            shutil.copyfile(plot, figures / f"policy_comparison_{plot.name}")

    def baseline_pareto(self) -> None:
        figures, _, recorder = self._section("baseline-pareto")
        self._sensitivity_pareto("baseline", recorder, calculate_risk=True)
        self._plot_fronts("baseline", figures)

    def disease_sensitivity(self) -> None:
        figures, _, recorder = self._section("disease-sensitivity")
        self._link_baseline_frontier(recorder)
        for label in ("less", "more"):
            scenario = f"{label}_critical_disease"
            self._sensitivity_pareto(scenario, recorder)
            source = self.analysis / "sensitivity" / scenario / "pareto"
            stem = figures / f"pareto_front_{scenario}_with_fixed_rotations"
            shutil.copyfile(source / "pareto_plot_data.csv", stem.with_suffix(".csv"))
            shutil.copyfile(
                source / "plots" / "pareto_pair_gross_margin_nitrogen.png",
                stem.with_suffix(".png"),
            )
        self._plot_fronts("disease", figures)

    def potato_restrictions(self) -> None:
        figures, _, recorder = self._section("potato-restrictions")
        self._link_baseline_frontier(recorder, include_benchmarks=True)
        run_pareto_frontier(
            self.config / "restricted_frontier.yaml",
            output_dir=self.analysis / "pareto" / "restricted",
            policy_recorder=recorder,
        )
        self._plot_fronts("restrictions", figures)

    def nitrogen_limit(self) -> None:
        figures, tables, recorder = self._section("nitrogen-limit")
        result = run_nitrogen_limit_analysis(
            model_config_path=self.models / "nitrogen_limit.yaml",
            output_dir=self.analysis / "nitrogen-limit",
            policy_recorder=recorder,
            limits=self.settings["nitrogen_limits"],
        )
        table = tables / "nitrogen_limit_results.csv"
        self._copy_csv(
            Path(result["results_csv"]), table, "policy_artifact_path_if_available"
        )
        shutil.copyfile(table, figures / "nitrogen_limit_gross_margin_plot.csv")
        shutil.copyfile(
            Path(result["plot_png"]), figures / "nitrogen_limit_gross_margin_plot.png"
        )

    def risk_profile(self) -> None:
        _, tables, recorder = self._section("risk-profile")
        self._link_baseline_frontier(recorder, include_benchmarks=True)
        write_pareto_risk_table(
            self.analysis
            / "sensitivity"
            / "baseline"
            / "pareto"
            / "policy_evaluation_exact_risk.csv",
            tables / "pareto_risk_profile.tex",
            tables / "pareto_risk_profile.csv",
        )

    def profitability(self) -> None:
        figures, tables, recorder = self._section(
            "profitability",
            index_filter=lambda row: (
                row["role"] != "comparison"
                or row.get("evaluation_scenario") != "baseline"
                or row["scenario"] == "baseline"
            ),
        )
        scalarization = scalarization_from_section(self.settings["profitability"])
        metadata = run_sensitivity_analysis(
            scenario_config_path=self.config / "scenarios.yaml",
            output_dir=self.analysis / "profitability",
            policy_recorder=recorder,
            run_all=True,
            scalarization=scalarization,
        )
        scalarization_outputs = metadata["modes"]["scalarization"]
        summary = Path(scalarization_outputs["output_directory"])
        shutil.copyfile(
            summary / "summary_table.tex",
            tables / "sensitivity_summary_table_profit.tex",
        )
        rows = pd.read_csv(summary / "summary.csv").set_index("scenario_id")
        rows.loc[list(PAPER_SUMMARY_SCENARIOS)].to_csv(
            tables / "sensitivity_summary_table.csv"
        )
        scenario_paths = {
            entry["scenario_id"]: Path(entry["policy_artifact"])
            for entry in scalarization_outputs["scenario_outputs"]
        }
        self._compare_profitability(scenario_paths, figures, recorder)

    def _compare_profitability(
        self,
        scenario_paths: dict[str, Path],
        figures: Path,
        recorder: PolicyRecorder,
    ) -> None:
        config = self.config / "compare_profitability.yaml"
        paths = {
            policy["name"]: scenario_paths[policy["scenario"]]
            for policy in load_config(config)["compare"]["policies"]
        }
        result = compare_policies(
            config,
            output_dir=self.analysis,
            policy_paths=paths,
            policy_recorder=recorder,
        )
        directory = Path(result["output_directory"])
        component = "expected_potato_disease_level_per_field"
        data = pd.read_csv(
            directory / "expected_components_by_time.csv", dtype={component: str}
        )
        rows = data.pivot(index="policy_name", columns="time", values=component)
        rows = rows.reindex(data["policy_name"].drop_duplicates()).sort_index(axis=1)
        rows = rows.rename(index={"baseline": "Baseline"})
        rows.columns = [f"time_{time}" for time in rows.columns]
        stem = figures / f"profitability_comparison_{component}"
        rows.to_csv(stem.with_suffix(".csv"), index_label="scenario")
        shutil.copyfile(
            directory / "plots" / f"{component}.png", stem.with_suffix(".png")
        )

    def _link_baseline_frontier(
        self, recorder: PolicyRecorder, *, include_benchmarks: bool = False
    ) -> None:
        for row in self.recorders["baseline-pareto"].rows:
            is_benchmark = row["role"] == "fixed_rotation_benchmark"
            if row.get("included_on_frontier") or (include_benchmarks and is_benchmark):
                recorder.link(
                    self.output / row["evaluation_path"],
                    role="baseline_frontier_benchmark"
                    if is_benchmark
                    else "baseline_frontier",
                    **{
                        key: row[key]
                        for key in (
                            "policy_label",
                            "policy_type",
                            "scenario",
                            "scalarization_weights",
                            "break_years",
                            "potato_crop",
                            "wheat_crop",
                            "start_with",
                            "included_on_frontier",
                        )
                        if key in row
                    },
                )

    def _sensitivity_pareto(
        self, scenario: str, recorder: PolicyRecorder, *, calculate_risk: bool = False
    ) -> None:
        pareto = self.settings["pareto"]
        run_sensitivity_analysis(
            scenario_config_path=self.config / "scenarios.yaml",
            mode="pareto",
            scenario_ids=[scenario],
            output_dir=self.analysis / "sensitivity",
            policy_recorder=recorder,
            objective_pair=tuple(pareto["objective_pair"]),
            epsilon=pareto["epsilon"],
            max_iterations=pareto["max_iterations"],
            include_fixed_rotations=True,
            fixed_rotations=tuple(pareto["fixed_rotations"]),
            calculate_risk=calculate_risk,
        )

    def _plot_fronts(self, config: str, figures: Path) -> None:
        result = plot_saved_pareto_fronts(
            self.config / f"plot_{config}.yaml",
            output_dir=self.analysis / "plots" / config,
            data_root=self.analysis,
        )
        figure = Path(result["figure_path"])
        shutil.copyfile(figure, figures / figure.name)
        shutil.copyfile(Path(result["plot_data_path"]), figures / f"{figure.stem}.csv")

    def _copy_csv(self, source: Path, target: Path, path_column: str) -> None:
        frame = pd.read_csv(source)
        frame[path_column] = frame[path_column].map(
            lambda path: (
                Path(path).relative_to(self.output).as_posix()
                if isinstance(path, str) and Path(path).is_relative_to(self.output)
                else None
            )
        )
        frame.to_csv(target, index=False)
