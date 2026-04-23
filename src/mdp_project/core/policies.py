"""Policy interfaces for selecting MDP actions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mdp_project.core.types import ActionT, StateT, TimeIndex


class BasePolicy(ABC):
    """Abstract policy mapping states and stages to actions."""

    @abstractmethod
    def action(
        self,
        state: StateT,
        time: TimeIndex,
        available_actions: Sequence[ActionT] | None = None,
    ) -> ActionT:
        """Return the action selected in ``state`` at stage ``time``."""


@dataclass
class DeterministicPolicy(BasePolicy):
    """A table-based deterministic policy.

    The table is keyed by ``(time, state)``. A default action may be supplied
    for simple simulations before a full solver has populated the table.
    """

    action_table: Mapping[tuple[TimeIndex, StateT], ActionT] = field(
        default_factory=dict
    )
    default_action: ActionT | None = None

    def action(
        self,
        state: StateT,
        time: TimeIndex,
        available_actions: Sequence[ActionT] | None = None,
    ) -> ActionT:
        key = (time, state)
        if key in self.action_table:
            return self.action_table[key]
        if self.default_action is not None:
            return self.default_action
        if available_actions:
            return available_actions[0]
        raise KeyError(f"No action available for state={state!r}, time={time}.")
