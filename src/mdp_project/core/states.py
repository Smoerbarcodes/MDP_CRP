"""State representations for finite-horizon MDPs.

States should contain all information needed for the Markov property: given the
current state and action, future dynamics should not depend on earlier history.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class GenericState:
    """A lightweight, hashable state for toy models and tests.

    Parameters
    ----------
    label:
        Human-readable state identifier.
    attributes:
        Optional metadata. This is not intended for performance-critical DP
        tables, but is useful while prototyping state definitions.
    """

    label: str
    attributes: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))

    def __hash__(self) -> int:
        attribute_items = tuple(
            sorted((key, repr(value)) for key, value in self.attributes.items())
        )
        return hash((self.label, attribute_items))


@dataclass(frozen=True, slots=True)
class FieldState:
    """Local state for one field in the crop-rotation model.

    ``z`` is the local potato-intensity level and ``q`` is the most recently
    observed realised potato-health pressure.
    """

    z: int
    q: int


@dataclass(frozen=True, slots=True)
class CropRotationState:
    """Farm-level state as the tuple of local field states.

    The time index is deliberately not stored here; finite-horizon time is
    tracked by the MDP solver. This matches the paper's state
    ``((z^1, q^1), ..., (z^M, q^M))``.
    """

    fields: tuple[FieldState, ...]

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("CropRotationState must contain at least one field.")
        object.__setattr__(self, "fields", tuple(self.fields))

    @classmethod
    def from_tuples(
        cls,
        local_states: tuple[tuple[int, int], ...],
    ) -> CropRotationState:
        """Build a state from ``((z, q), ...)`` tuples."""
        return cls(tuple(FieldState(z=z, q=q) for z, q in local_states))

    def as_tuples(self) -> tuple[tuple[int, int], ...]:
        """Return the compact mathematical tuple representation."""
        return tuple((field.z, field.q) for field in self.fields)

    @property
    def num_fields(self) -> int:
        """Number of fields represented in the farm state."""
        return len(self.fields)
