"""Analyze maximal gross margin under farm-level nitrogen limits."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import yaml
from matplotlib.figure import Figure

from mdp_project.analysis.paper_policy_artifacts import PolicyRecorder
from mdp_project.analysis.plot_style import save_figure
from mdp_project.analysis.policy_evaluation import evaluate_policy_exact
from mdp_project.config.model_config import build_mdp, load_model_config
from mdp_project.io.policy_io import save_policy_artifact
from mdp_project.models.nitrogen_limit_crop_rotation_mdp import (
    NitrogenLimitCropRotationMDP,
)
from mdp_project.solvers.backward_induction import BackwardInductionSolver
from mdp_project.solvers.complete_policy import CompletePolicyView
from mdp_project.solvers.multiobjective_backward_induction import (
    WeightedSumScalarization,
)


def run_nitrogen_limit_analysis(
    *,
    model_config_path: str | Path,
    output_dir: str | Path,
    policy_dir: Path | None = None,
    limits: list[float],
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    """Solve and evaluate the gross-margin optimum for each nitrogen limit."""
    model_config_path = Path(model_config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if policy_dir is None and policy_recorder is None:
        raise ValueError("A policy directory or paper policy recorder is required")
    if policy_dir is not None:
        policy_dir.mkdir(parents=True, exist_ok=True)

    configured_limits = list(limits)
    rows: list[dict[str, Any]] = []
    for nitrogen_limit in configured_limits:
        row = _run_one_limit(
            model_config_path=model_config_path,
            policies_dir=policy_dir,
            nitrogen_limit=float(nitrogen_limit),
            policy_recorder=policy_recorder,
        )
        rows.append(row)

    results = pd.DataFrame(rows)
    csv_path = output_dir / "nitrogen_limit_results.csv"
    json_path = output_dir / "nitrogen_limit_results.json"
    results.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    _plot_gross_margin_curve(results, output_dir)

    metadata = {
        "model_config_path": str(model_config_path),
        "output_dir": str(output_dir),
        "nitrogen_limits": configured_limits,
        "results_csv": str(csv_path),
        "results_json": str(json_path),
        "plot_png": str(output_dir / "nitrogen_limit_gross_margin_plot.png"),
        "plot_pdf": str(output_dir / "nitrogen_limit_gross_margin_plot.pdf"),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def _run_one_limit(
    *,
    model_config_path: Path,
    policies_dir: Path | None,
    nitrogen_limit: float,
    policy_recorder: PolicyRecorder | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "nitrogen_limit": nitrogen_limit,
        "status": "ok",
        "num_states": None,
        "num_actions_or_state_action_pairs_if_available": None,
        "gross_margin_value": None,
        "nitrogen_value_if_available": None,
        "severe_disease_count_if_available": None,
        "policy_artifact_path_if_available": None,
        "runtime_model_construction": None,
        "runtime_solution": None,
        "runtime_evaluation": None,
    }
    model_started_at = perf_counter()
    try:
        config = _config_for_limit(model_config_path, nitrogen_limit)
        mdp = build_mdp(config)
        if not isinstance(mdp, NitrogenLimitCropRotationMDP):
            raise TypeError("Configured model is not a nitrogen-limit crop MDP.")
        row["runtime_model_construction"] = perf_counter() - model_started_at
        _raise_if_initial_actions_infeasible(mdp)
        row["num_states"] = _num_reachable_states(mdp)
        row["num_actions_or_state_action_pairs_if_available"] = _num_state_action_pairs(
            mdp
        )

        scalarization = WeightedSumScalarization(
            name=f"gross_margin_only_N_{_safe_limit_name(nitrogen_limit)}",
            weights={"gross_margin": 1.0},
        )
        solve_started_at = perf_counter()
        result = BackwardInductionSolver().solve(
            CompletePolicyView(mdp=mdp, scalarization=scalarization)
        )
        row["runtime_solution"] = perf_counter() - solve_started_at

        evaluation_started_at = perf_counter()
        evaluation_objectives = list(
            config.get(
                "default_evaluation_objectives",
                ["gross_margin", "nitrogen", "high_pressure_count"],
            )
        )
        if "gross_margin" not in evaluation_objectives:
            evaluation_objectives.insert(0, "gross_margin")
        evaluation = evaluate_policy_exact(
            mdp,
            result.policy,
            policy_name=scalarization.name,
            policy_type="optimized_dynamic",
            objective_names=evaluation_objectives,
        )
        row["runtime_evaluation"] = perf_counter() - evaluation_started_at
        row["gross_margin_value"] = evaluation.objective_totals.get("gross_margin")
        row["nitrogen_value_if_available"] = evaluation.objective_totals.get("nitrogen")
        row["severe_disease_count_if_available"] = evaluation.objective_totals.get(
            "high_pressure_count"
        )

        if policy_recorder is not None:
            artifact_path = policy_recorder.record(
                mdp,
                config,
                result.policy,
                evaluation,
                scalarization=scalarization,
                role="nitrogen_cap_optimum",
                scenario="nitrogen_limit",
                nitrogen_limit=nitrogen_limit,
                objective_value=result.objective_value,
            )
        else:
            assert policies_dir is not None
            artifact_path = policies_dir / scalarization.name
            save_policy_artifact(
                artifact_dir=artifact_path,
                policy=result.policy,
                scalarization=scalarization,
                objective_names=["gross_margin"],
                horizon=mdp.horizon,
                model_name=str(config.get("model_name")),
                config=config,
                run_name=scalarization.name,
                model_config_path=str(model_config_path),
                model_config_sha256=str(config.get("_model_config_sha256")),
                model_implementation_sha256=str(
                    config.get("_model_implementation_sha256")
                ),
                solve_config_snapshot={
                    "analysis": "nitrogen_limit_gross_margin",
                    "nitrogen_limit": nitrogen_limit,
                },
                solver_metadata=dict(result.metadata),
                objective_value=result.objective_value,
                value_function=result.value_function,
            )
        row["policy_artifact_path_if_available"] = str(artifact_path)
    except InfeasibleLimitError as exc:
        row["status"] = "infeasible"
        row["error_message"] = str(exc)
        if row["runtime_model_construction"] is None:
            row["runtime_model_construction"] = perf_counter() - model_started_at
    return row


class InfeasibleLimitError(RuntimeError):
    """Raised when a nitrogen limit leaves no feasible initial transition."""


def _config_for_limit(model_config_path: Path, nitrogen_limit: float) -> dict[str, Any]:
    config = deepcopy(load_model_config(model_config_path))
    model = dict(config.get("model", {}))
    model["nitrogen_limit"] = float(nitrogen_limit)
    config["model"] = model
    config["_model_config_sha256"] = hashlib.sha256(
        yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return config


def _raise_if_initial_actions_infeasible(mdp: NitrogenLimitCropRotationMDP) -> None:
    if not mdp.actions(mdp.initial_state(), 0):
        initial_z = tuple(field.z for field in mdp.initial_state().fields)
        raise InfeasibleLimitError(
            "No admissible action from the initial state at nitrogen_limit="
            f"{mdp.nitrogen_limit}. Initial potato-equivalent N(z0)="
            f"{mdp.total_nitrogen_from_z(initial_z):.6g}; the initial state itself "
            "is allowed, but every first state-action pair must satisfy the "
            "crop-specific planting-time nitrogen limit."
        )


def _num_reachable_states(mdp: NitrogenLimitCropRotationMDP) -> int:
    return len(
        {
            state_index
            for indices_at_time in mdp.state_indices_by_time().values()
            for state_index in indices_at_time
        }
    )


def _num_state_action_pairs(mdp: NitrogenLimitCropRotationMDP) -> int:
    return sum(
        len(mdp.actions(mdp.state_from_index(state_index), time))
        for time, indices_at_time in mdp.state_indices_by_time().items()
        if time < mdp.horizon
        for state_index in indices_at_time
    )


def _plot_gross_margin_curve(results: pd.DataFrame, output_dir: Path) -> None:

    feasible = results[results["status"] == "ok"].copy()
    feasible = feasible.dropna(subset=["gross_margin_value"]).sort_values(
        "nitrogen_limit"
    )
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    if not feasible.empty:
        ax.plot(
            feasible["nitrogen_limit"],
            feasible["gross_margin_value"],
            color="#4C78A8",
            linestyle="--",
            linewidth=1.0,
            alpha=0.55,
            label="guide between sampled limits",
        )
        ax.scatter(
            feasible["nitrogen_limit"],
            feasible["gross_margin_value"],
            marker="o",
            color="#4C78A8",
            edgecolor="black",
            linewidth=0.4,
            s=48,
            label="solved grid point",
        )
    infeasible = results[results["status"] != "ok"]
    if not infeasible.empty:
        label_added = False
        for nitrogen_limit in infeasible["nitrogen_limit"]:
            ax.axvline(
                nitrogen_limit,
                color="#D62728",
                linestyle=":",
                linewidth=1.4,
                alpha=0.55,
                label="infeasible/error limit" if not label_added else None,
            )
            label_added = True
        ax.scatter(
            infeasible["nitrogen_limit"],
            [0.0] * len(infeasible),
            marker="|",
            color="#D62728",
            linewidth=1.4,
            s=70,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
    ax.set_xlabel(r"Nitrogen input limits, $\bar{N}$")
    ax.set_ylabel("Maximum attainable gross margin")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        output_dir / "nitrogen_limit_gross_margin_plot.png",
        dpi=200,
    )
    fig.savefig(output_dir / "nitrogen_limit_gross_margin_plot.pdf")


def _safe_limit_name(nitrogen_limit: float) -> str:
    return str(nitrogen_limit).replace(".", "p").replace("-", "minus_")
