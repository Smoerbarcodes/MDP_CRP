"""State representations for finite-horizon MDPs.

States should contain all information needed for the Markov property: given the
current state and action, future dynamics should not depend on earlier history.
The crop-specific fields below are placeholders for later scientific detail.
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


@dataclass(frozen=True)
class CropRotationState:
    """Scaffold for a crop-rotation MDP state.

    The fields are intentionally generic. Replace or extend them once the
    scientific state variables are defined.
    """

    period: int
    last_crop: str | None = None
    disease_pressure: float = 0.0
    soil_health_index: float = 0.0

    # TODO: Replace placeholder scalar fields with validated, domain-specific
    # state variables once crop biology and agronomic mechanisms are specified.
