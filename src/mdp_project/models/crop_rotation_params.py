"""Typed parameters for the baseline crop-rotation MDP."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from mdp_project.core.actions import CropRegime
from mdp_project.core.states import CropRotationState


@dataclass(frozen=True, slots=True)
class FieldParameters:
    """Field-specific area and persistent efficiency."""

    area: float
    efficiency: float


@dataclass(frozen=True, slots=True)
class StructuralParameters:
    """State, action, and potato-intensity parameters."""

    num_fields: int
    z_levels: tuple[int, ...]
    q_levels: tuple[int, ...]
    alpha_z: float
    eta_z: float
    gamma_thresholds: tuple[float, ...]
    z_bar: int
    field_parameters: tuple[FieldParameters, ...]
    initial_state: CropRotationState


@dataclass(frozen=True, slots=True)
class HealthTransitionParameters:
    """Health-pressure transition probabilities and spatial kernel."""

    local_carryover: Mapping[tuple[int, int, CropRegime], tuple[float, ...]]
    spatial_probabilities: Mapping[str, tuple[float, ...]]
    delta_1: float
    delta_2: float
    infection_matrix: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class ProductionParameters:
    """Yield, price, cost, and prescribed input parameters."""

    baseline_yield: Mapping[CropRegime, float]
    output_price: Mapping[CropRegime, float]
    variable_cost: Mapping[CropRegime, float]
    nitrogen: Mapping[CropRegime, float]
    fungicide: Mapping[CropRegime, float]
    rotation_response: Mapping[CropRegime, Mapping[int, float]]
    health_factor: Mapping[CropRegime, Mapping[int, float]]
    nitrogen_adjustment: Mapping[CropRegime, Mapping[int, float]]
    fungicide_adjustment: Mapping[CropRegime, Mapping[int, float]]
    environmental_costs: Mapping[str, float]
    leaching_rate: Mapping[CropRegime, Mapping[int, float]]
    yield_shock_distribution: tuple[tuple[float, float], ...]
    omega_n: float
    omega_f: float
    combine_environmental_inputs: bool = True

    @property
    def expected_yield_shock(self) -> float:
        """Mean multiplicative yield shock."""
        return sum(
            value * probability for value, probability in self.yield_shock_distribution
        )


@dataclass(frozen=True, slots=True)
class CropRotationParameters:
    """Complete baseline parameter object."""

    structural: StructuralParameters
    health: HealthTransitionParameters
    production: ProductionParameters


def baseline_crop_rotation_parameters(
    *,
    num_fields: int,
    z_levels: tuple[int, ...],
    gamma_thresholds: tuple[float, ...],
    alpha_z: float = 0.65,
    eta_z: float = 2.0,
    z_bar: int = 3,
    delta_1: float = 0.25,
    delta_2: float = 1.0,
    combine_environmental_inputs: bool = True,
) -> CropRotationParameters:
    """Return the stylised baseline parameters from Sections 3 and 4."""
    if not 1 <= num_fields <= 4:
        raise ValueError("The baseline parameter tables support 1 to 4 fields.")

    q_levels = (0, 1, 2)
    field_parameters = (
        FieldParameters(area=2.0, efficiency=1.05),
        FieldParameters(area=4.0, efficiency=1.08),
        FieldParameters(area=6.0, efficiency=1.01),
        FieldParameters(area=5.0, efficiency=1.10),
    )[:num_fields]
    baseline_initial_fields = ((0, 0), (3, 0), (2, 0), (1, 0))
    initial_state = CropRotationState.from_tuples(
        baseline_initial_fields[:num_fields]
    )

    infection_matrix = (
        (1.0, 0.6, 0.2, 0.05),
        (0.6, 1.0, 0.35, 0.01),
        (0.2, 0.35, 1.0, 0.15),
        (0.05, 0.01, 0.15, 1.0),
    )
    infection_matrix = tuple(row[:num_fields] for row in infection_matrix[:num_fields])

    production = ProductionParameters(
        baseline_yield={
            CropRegime.POTATO: 40000.0,
            CropRegime.WHEAT: 8000.0,
        },
        output_price={
            CropRegime.POTATO: 0.15,
            CropRegime.WHEAT: 0.24,
        },
        variable_cost={
            CropRegime.POTATO: 2200,
            CropRegime.WHEAT: 500,
        },
        nitrogen={
            CropRegime.POTATO: 180.0,
            CropRegime.WHEAT: 120.0,
        },
        fungicide={
            CropRegime.POTATO: 0.5,
            CropRegime.WHEAT: 0.0,
        },
        rotation_response={
            CropRegime.POTATO: {0: 1.00, 1: 0.95, 2: 0.85, 3: 0.65},
            CropRegime.WHEAT: {0: 1.00, 1: 1.00, 2: 1.00, 3: 1.00},
        },
        health_factor={
            CropRegime.POTATO: {0: 1.00, 1: 0.85, 2: 0.6},
            CropRegime.WHEAT: {0: 1.00, 1: 1.00, 2: 1.00},
        },
        nitrogen_adjustment={
            CropRegime.POTATO: {0: 1.00, 1: 1.05, 2: 1.12, 3: 1.20},
            CropRegime.WHEAT: {0: 1.00, 1: 1.00, 2: 1.00, 3: 1.00},
        },
        fungicide_adjustment={
            CropRegime.POTATO: {0: 0.2, 1: 1.00, 2: 1.60},
            CropRegime.WHEAT: {0: 1.00, 1: 1.00, 2: 1.00},
        },
        environmental_costs={
            "nitrogen_cost": 1.34,
            "fungicide_cost": 125
        },
        leaching_rate={
            CropRegime.POTATO: {0: 0.13, 1: 0.15, 2: 0.18, 3: 0.25},
            CropRegime.WHEAT: {0: 0.08, 1: 0.08, 2: 0.08, 3: 0.08},
        },
        yield_shock_distribution=((0.85, 0.20), (1.00, 0.60), (1.15, 0.20)),
        omega_n=1.0,
        omega_f=100.0,
        combine_environmental_inputs=combine_environmental_inputs,
    )

    return CropRotationParameters(
        structural=StructuralParameters(
            num_fields=num_fields,
            z_levels=z_levels,
            q_levels=q_levels,
            alpha_z=alpha_z,
            eta_z=eta_z,
            gamma_thresholds=gamma_thresholds,
            z_bar=z_bar,
            field_parameters=field_parameters,
            initial_state=initial_state,
        ),
        health=HealthTransitionParameters(
            local_carryover=_baseline_local_carryover(),
            spatial_probabilities={
                "low": (0.97, 0.02, 0.01),
                "medium": (0.65, 0.25, 0.10),
                "high": (0.40, 0.35, 0.25),
            },
            delta_1=delta_1,
            delta_2=delta_2,
            infection_matrix=infection_matrix,
        ),
        production=production,
    )


def with_initial_state(
    parameters: CropRotationParameters,
    initial_state: CropRotationState,
) -> CropRotationParameters:
    """Return a copy of ``parameters`` with a different initial state."""
    return replace(
        parameters,
        structural=replace(parameters.structural, initial_state=initial_state),
    )


def _baseline_local_carryover() -> dict[tuple[int, int, CropRegime], tuple[float, ...]]:
    rows = {
        (0, 0): ((0.82, 0.15, 0.03), (0.98, 0.02, 0.00)),
        (0, 1): ((0.62, 0.28, 0.10), (0.85, 0.13, 0.02)),
        (0, 2): ((0.45, 0.35, 0.20), (0.65, 0.25, 0.10)),
        (1, 0): ((0.68, 0.24, 0.08), (0.94, 0.05, 0.01)),
        (1, 1): ((0.48, 0.34, 0.18), (0.76, 0.20, 0.04)),
        (1, 2): ((0.32, 0.38, 0.30), (0.52, 0.34, 0.14)),
        (2, 0): ((0.52, 0.32, 0.16), (0.88, 0.10, 0.02)),
        (2, 1): ((0.34, 0.40, 0.26), (0.66, 0.28, 0.06)),
        (2, 2): ((0.20, 0.40, 0.40), (0.36, 0.44, 0.20)),
        (3, 0): ((0.38, 0.38, 0.24), (0.80, 0.16, 0.04)),
        (3, 1): ((0.22, 0.42, 0.36), (0.54, 0.36, 0.10)),
        (3, 2): ((0.10, 0.35, 0.55), (0.20, 0.50, 0.30)),
    }
    table: dict[tuple[int, int, CropRegime], tuple[float, ...]] = {}
    for (z, q), (potato_probs, wheat_probs) in rows.items():
        table[(z, q, CropRegime.POTATO)] = potato_probs
        table[(z, q, CropRegime.WHEAT)] = wheat_probs
    return table
