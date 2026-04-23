"""Base interfaces for MDP solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic

from mdp_project.core.policies import BasePolicy
from mdp_project.core.types import ActionT, StateT, Value
from mdp_project.models.base_mdp import BaseMDP


@dataclass
class SolverResult(Generic[StateT, ActionT]):
    """Container returned by MDP solvers."""

    policy: BasePolicy
    value_function: dict[tuple[int, StateT], Value] = field(default_factory=dict)
    objective_value: Value | None = None
    runtime_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSolver(ABC, Generic[StateT, ActionT]):
    """Abstract solver for an MDP model."""

    @abstractmethod
    def solve(self, mdp: BaseMDP[StateT, ActionT]) -> SolverResult[StateT, ActionT]:
        """Solve ``mdp`` and return a policy plus solver diagnostics."""
