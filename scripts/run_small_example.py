"""Small runnable example for the milestone-one scaffold."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from mdp_project.models.crop_rotation_mdp import CropRotationMDP  # noqa: E402
from mdp_project.simulation.evaluate_policy import evaluate_policy  # noqa: E402
from mdp_project.solvers.backward_induction import (  # noqa: E402
    BackwardInductionSolver,
)


def main() -> None:
    """Run a tiny placeholder MDP workflow."""
    mdp = CropRotationMDP(
        horizon=2,
        discount_factor=1.0,
        crops=("placeholder_crop_a", "placeholder_crop_b"),
    )
    result = BackwardInductionSolver().solve(mdp)
    evaluation = evaluate_policy(mdp, result.policy, num_rollouts=2, seed=123)

    print("Small scaffold example completed.")
    print(f"Objective value: {result.objective_value}")
    print(f"Mean rollout reward: {evaluation.mean_total_reward}")


if __name__ == "__main__":
    main()
