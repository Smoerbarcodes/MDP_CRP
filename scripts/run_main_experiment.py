"""Command-line entry point for the main configured experiment."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from mdp_project.experiments.run_experiment import run_experiment  # noqa: E402


def main() -> None:
    """Run the configured experiment."""
    summary = run_experiment(
        config_path=PROJECT_ROOT / "configs" / "experiment_01.yaml",
        base_config_path=PROJECT_ROOT / "configs" / "base.yaml",
    )
    print("Main experiment completed.")
    print(summary)


if __name__ == "__main__":
    main()
