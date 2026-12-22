"""Stage objective construction for the crop-rotation MDP."""

from __future__ import annotations

from dataclasses import dataclass

from mdp_project.core.actions import CropRotationAction
from mdp_project.core.states import CropRotationState
from mdp_project.core.types import Reward, TimeIndex
from mdp_project.models.crop_rotation_params import CropRotationParameters


@dataclass(frozen=True, slots=True)
class StageObjectives:
    """Named farm-level objective components for one transition."""

    gross_margin: float
    environmental_input: float
    high_pressure_count: float
    nitrogen: float
    fungicide: float

    def as_dict(self) -> dict[str, float]:
        """Return objective components keyed by stable names."""
        return {
            "gross_margin": self.gross_margin,
            "environmental_input": self.environmental_input,
            "high_pressure_count": self.high_pressure_count,
            "nitrogen": self.nitrogen,
            "fungicide": self.fungicide,
        }


@dataclass(frozen=True, slots=True)
class RewardBuilder:
    """Build objective vectors from state, action, and realised next state."""

    parameters: CropRotationParameters
    high_pressure_level: int = 2

    # TODO: Add a committed-market objective builder here if the contract
    # variant is activated; it should reuse the same transition kernel and
    # replace/add stage objectives for target-supply deviation penalties.

    def total_reward(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> Reward:
        """Return a default scalar reward for single-objective use.

        The crop model itself keeps all objective components explicit. This
        default exposes expected gross margin so existing scalar solvers can be
        run directly; multi-objective analysis should use scalarization specs.
        """
        return self.objective_vector(state, action, next_state, time).gross_margin

    def component_rewards(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> dict[str, Reward]:
        """Return named stage objective components."""
        return self.objective_vector(state, action, next_state, time).as_dict()

    def objective_vector(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
        time: TimeIndex,
    ) -> StageObjectives:
        """Compute farm-level gross margin, inputs, and high-pressure count."""
        del time
        self._validate_state_action_next_state(state, action, next_state)

        gross_margin = 0.0
        nitrogen = 0.0
        fungicide = 0.0
        high_pressure_count = 0.0

        for field_index, (field, crop, realised_field) in enumerate(
            zip(state.fields, action.crops, next_state.fields, strict=True)
        ):
            field_parameters = self.parameters.structural.field_parameters[field_index]
            production = self.parameters.production

            fertilization = (
                production.nitrogen[crop]
                * production.nitrogen_adjustment[crop][field.z]
            )

            realised_fungicide = (
                production.fungicide[crop]
                * production.fungicide_adjustment[crop][realised_field.q]
            )

            expected_yield = (
                field_parameters.area
                * production.baseline_yield[crop]
                * field_parameters.efficiency
                * production.rotation_response[crop][field.z]
                * production.health_factor[crop][realised_field.q]
                * production.expected_yield_shock
            )
            gross_margin += (
                production.output_price[crop] * expected_yield
                - field_parameters.area * (production.variable_cost[crop] + fertilization * production.environmental_costs["nitrogen_cost"] + realised_fungicide * production.environmental_costs["fungicide_cost"])
            )

            nitrogen += fertilization * field_parameters.area*production.leaching_rate[crop][field.z]
            fungicide += realised_fungicide*field_parameters.area
            if realised_field.q == self.high_pressure_level:
                high_pressure_count += 1.0

        environmental_input = 0.0
        if self.parameters.production.combine_environmental_inputs:
            environmental_input = (
                self.parameters.production.omega_n * nitrogen
                + self.parameters.production.omega_f * fungicide
            )
        return StageObjectives(
            gross_margin=gross_margin,
            environmental_input=environmental_input,
            high_pressure_count=high_pressure_count,
            nitrogen=nitrogen,
            fungicide=fungicide,
        )

    def expected_objective_vector(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_q_marginals: tuple[tuple[float, ...], ...],
        time: TimeIndex,
    ) -> StageObjectives:
        """Compute expected objectives from field-level next-q marginals."""
        del time
        self._validate_state_action(state, action)
        if len(next_q_marginals) != self.parameters.structural.num_fields:
            raise ValueError("Next-q marginals must match model field count.")

        gross_margin = 0.0
        nitrogen = 0.0
        fungicide = 0.0
        high_pressure_count = 0.0

        q_levels = self.parameters.structural.q_levels
        for field_index, (field, crop, q_marginal) in enumerate(
            zip(state.fields, action.crops, next_q_marginals, strict=True)
        ):
            field_parameters = self.parameters.structural.field_parameters[field_index]
            production = self.parameters.production

            expected_health_factor = sum(
                q_marginal[q] * production.health_factor[crop][q]
                for q in q_levels
            )

            expected_fungicide = sum(
                q_marginal[q]
                * production.fungicide[crop]
                * production.fungicide_adjustment[crop][q]
                for q in q_levels
            )

            fertilization = (
                    production.nitrogen[crop]
                    * production.nitrogen_adjustment[crop][field.z]
            )

            expected_yield = (
                field_parameters.area
                * production.baseline_yield[crop]
                * field_parameters.efficiency
                * production.rotation_response[crop][field.z]
                * expected_health_factor
                * production.expected_yield_shock
            )
            gross_margin += (
                production.output_price[crop] * expected_yield
                - field_parameters.area * (production.variable_cost[crop] + fertilization * production.environmental_costs["nitrogen_cost"] + expected_fungicide * production.environmental_costs["fungicide_cost"])
            )

            nitrogen += fertilization * field_parameters.area*production.leaching_rate[crop][field.z]
            fungicide += expected_fungicide * field_parameters.area
            high_pressure_count += q_marginal[self.high_pressure_level]

        environmental_input = 0.0
        if self.parameters.production.combine_environmental_inputs:
            environmental_input = (
                self.parameters.production.omega_n * nitrogen
                + self.parameters.production.omega_f * fungicide
            )
        return StageObjectives(
            gross_margin=gross_margin,
            environmental_input=environmental_input,
            high_pressure_count=high_pressure_count,
            nitrogen=nitrogen,
            fungicide=fungicide,
        )

    def _validate_state_action_next_state(
        self,
        state: CropRotationState,
        action: CropRotationAction,
        next_state: CropRotationState,
    ) -> None:
        num_fields = self.parameters.structural.num_fields
        if state.num_fields != num_fields or next_state.num_fields != num_fields:
            raise ValueError("State field count does not match model parameters.")
        if len(action.crops) != num_fields:
            raise ValueError("Action field count does not match model parameters.")

    def _validate_state_action(
        self,
        state: CropRotationState,
        action: CropRotationAction,
    ) -> None:
        num_fields = self.parameters.structural.num_fields
        if state.num_fields != num_fields:
            raise ValueError("State field count does not match model parameters.")
        if len(action.crops) != num_fields:
            raise ValueError("Action field count does not match model parameters.")
