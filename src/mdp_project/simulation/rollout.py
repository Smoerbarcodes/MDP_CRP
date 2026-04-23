"""Policy rollout utilities for MDP simulations."""

from __future__ import annotations

import random
from dataclasses import dataclass

from mdp_project.core.policies import BasePolicy
from mdp_project.core.types import ActionT, Reward, StateT, TimeIndex
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.utils.validation import validate_transition_probabilities


@dataclass(frozen=True)
class RolloutStep:
    """One realized transition in a simulated MDP trajectory."""

    time: TimeIndex
    state: StateT
    action: ActionT
    next_state: StateT
    reward: Reward


@dataclass(frozen=True)
class RolloutResult:
    """A simulated trajectory and its accumulated reward."""

    steps: tuple[RolloutStep, ...]
    total_reward: Reward


def rollout(
    mdp: FiniteHorizonMDP[StateT, ActionT],
    policy: BasePolicy,
    rng: random.Random | None = None,
) -> RolloutResult:
    """Simulate one trajectory under ``policy``.

    The stochastic transition is sampled from the model's transition law. The
    scientific transition law itself belongs in the MDP model, not here.
    """
    rng = rng or random.Random()
    state = mdp.initial_state()
    steps: list[RolloutStep] = []
    total_reward = 0.0

    for time in mdp.stages():
        if mdp.is_terminal(state, time):
            break

        available_actions = mdp.actions(state, time)
        action = policy.action(state, time, available_actions)
        transitions = mdp.transition_probabilities(state, action, time)
        validate_transition_probabilities(transitions)

        next_state = _sample_next_state(transitions, rng)
        reward = mdp.reward(state, action, next_state, time)

        steps.append(
            RolloutStep(
                time=time,
                state=state,
                action=action,
                next_state=next_state,
                reward=reward,
            )
        )
        total_reward += reward
        state = next_state

    return RolloutResult(steps=tuple(steps), total_reward=total_reward)


def _sample_next_state(
    transitions: list[tuple[StateT, float]] | tuple[tuple[StateT, float], ...],
    rng: random.Random,
) -> StateT:
    """Sample a next state from normalized transition probabilities."""
    draw = rng.random()
    cumulative_probability = 0.0
    for next_state, probability in transitions:
        cumulative_probability += probability
        if draw <= cumulative_probability:
            return next_state
    return transitions[-1][0]
