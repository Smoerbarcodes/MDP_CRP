"""Action representations for crop-choice MDP decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ActionCategory(StrEnum):
    """Broad action categories for future extensions."""

    CROP_CHOICE = "crop_choice"


class CropRegime(StrEnum):
    """Crop regimes in the baseline potato crop-rotation model."""

    POTATO = "P"
    WHEAT = "W"


@dataclass(frozen=True)
class CropAction:
    """A crop-choice action.

    The action currently stores only a crop name. Agronomic constraints,
    management intensity, or multi-objective decision attributes can be added
    later without changing solver interfaces.
    """

    crop_name: str
    category: ActionCategory = ActionCategory.CROP_CHOICE

    # TODO: Add optional management attributes only after the action space is
    # scientifically specified.


@dataclass(frozen=True, slots=True)
class CropRotationAction:
    """Farm-level crop-regime allocation across all fields."""

    crops: tuple[CropRegime, ...]

    def __post_init__(self) -> None:
        if not self.crops:
            raise ValueError("CropRotationAction must contain at least one crop.")
        object.__setattr__(
            self,
            "crops",
            tuple(CropRegime(crop) for crop in self.crops),
        )

    @classmethod
    def from_strings(cls, crops: tuple[str, ...]) -> CropRotationAction:
        """Build an action from crop-regime labels such as ``('P', 'W')``."""
        return cls(tuple(CropRegime(crop) for crop in crops))

    def as_strings(self) -> tuple[str, ...]:
        """Return the compact crop-regime labels."""
        return tuple(str(crop.value) for crop in self.crops)
