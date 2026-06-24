"""Deterministic potato-intensity dynamics."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropRegime
from mdp_project.models.crop_rotation_params import StructuralParameters


@dataclass(frozen=True, slots=True)
class SoilDynamics:
    """Potato-intensity update ``Gamma(alpha_z z + eta_z 1{k=P})``."""

    parameters: StructuralParameters

    def next_intensity(self, z: int, crop: CropRegime) -> int:
        """Return the next potato-intensity level."""
        if z not in self.parameters.z_levels:
            raise ValueError(f"Unknown potato-intensity level: {z!r}")

        continuous_index = self.parameters.alpha_z * z
        if crop == CropRegime.POTATO:
            continuous_index += self.parameters.eta_z
        return self.gamma(continuous_index)

    def gamma(self, value: float) -> int:
        """Discretise the continuous intensity index onto configured levels."""
        for level, threshold in zip(
            self.parameters.z_levels[:-1],
            self.parameters.gamma_thresholds,
            strict=True,
        ):
            if value < threshold:
                return level
        return self.parameters.z_levels[-1]
