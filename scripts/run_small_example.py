"""Run the tiny toy MDP end to end."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from mdp_project.experiments.run_experiment import run_experiment  # noqa: E402


def main() -> None:
    """Run the smallest complete toy MDP workflow."""
    summary = run_experiment(
        config_path=PROJECT_ROOT / "configs" / "small_test.yaml",
        base_config_path=PROJECT_ROOT / "configs" / "base.yaml",
    )

    print("Toy MDP example completed.")
    print(f"Model: {summary['model_name']}")
    print(f"Optimal objective value: {summary['objective_value']}")
    print(f"Initial action: {summary['initial_action']}")
    print(f"Mean simulated total reward: {summary['mean_total_reward']}")


if __name__ == "__main__":
    main()
