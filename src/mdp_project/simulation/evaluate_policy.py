"""Policy evaluation by repeated simulation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean, pstdev

from mdp_project.core.policies import BasePolicy
from mdp_project.core.types import ActionT, Reward, StateT
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.simulation.rollout import rollout


@dataclass(frozen=True)
class PolicyEvaluationSummary:
    """Summary statistics from repeated policy rollouts."""

    num_rollouts: int
    mean_total_reward: Reward
    std_total_reward: float
    total_rewards: tuple[Reward, ...]


def evaluate_policy(
    mdp: FiniteHorizonMDP[StateT, ActionT],
    policy: BasePolicy,
    num_rollouts: int,
    seed: int | None = None,
) -> PolicyEvaluationSummary:
    """Estimate policy performance using repeated simulated trajectories."""
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1.")

    rng = random.Random(seed)
    total_rewards = tuple(
        rollout(mdp, policy, rng).total_reward for _ in range(num_rollouts)
    )
    return PolicyEvaluationSummary(
        num_rollouts=num_rollouts,
        mean_total_reward=mean(total_rewards),
        std_total_reward=pstdev(total_rewards) if len(total_rewards) > 1 else 0.0,
        total_rewards=total_rewards,
    )
