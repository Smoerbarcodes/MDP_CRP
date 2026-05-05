"""Shared type aliases for Markov Decision Process components.

The aliases in this module keep model, solver, and simulation code aligned
without committing the project to one concrete state or action representation.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TypeAlias, TypeVar

StateT = TypeVar("StateT", bound=Hashable)
ActionT = TypeVar("ActionT", bound=Hashable)

State: TypeAlias = Hashable
Action: TypeAlias = Hashable
Reward: TypeAlias = float
Value: TypeAlias = float
Probability: TypeAlias = float
TimeIndex: TypeAlias = int
ObjectiveVector: TypeAlias = Mapping[str, float]

Transition: TypeAlias = tuple[StateT, Probability]
TransitionList: TypeAlias = Sequence[Transition[StateT]]

ValueFunction: TypeAlias = Mapping[tuple[TimeIndex, StateT], Value]
QValueTable: TypeAlias = Mapping[tuple[TimeIndex, StateT, ActionT], Value]
PolicyTable: TypeAlias = Mapping[tuple[TimeIndex, StateT], ActionT]
