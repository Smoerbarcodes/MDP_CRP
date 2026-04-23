"""Action representations for crop-choice MDP decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ActionCategory(StrEnum):
    """Broad action categories for future extensions."""

    CROP_CHOICE = "crop_choice"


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
