"""Tests for solver scaffolding."""

from __future__ import annotations

from collections.abc import Sequence

from mdp_project.core.actions import CropAction
from mdp_project.core.states import GenericState
from mdp_project.core.types import Reward, TimeIndex, TransitionList
from mdp_project.models.finite_horizon_mdp import FiniteHorizonMDP
from mdp_project.solvers.backward_induction import BackwardInductionSolver


class TinyMDP(FiniteHorizonMDP[GenericState, CropAction]):
    """Tiny deterministic MDP with one rewarding action."""

    def __init__(self) -> None:
        super().__init__(horizon=1, discount_factor=1.0)
        self.start = GenericState("start")
        self.end = GenericState("end")
        self.good = CropAction("good")
        self.bad = CropAction("bad")

    def initial_state(self) -> GenericState:
        return self.start

    def actions(self, state: GenericState, time: TimeIndex) -> Sequence[CropAction]:
        if self.is_terminal(state, time):
            return ()
        return (self.good, self.bad)

    def transition_probabilities(
        self,
        state: GenericState,
        action: CropAction,
        time: TimeIndex,
    ) -> TransitionList[GenericState]:
        del state, action, time
        return ((self.end, 1.0),)

    def reward(
        self,
        state: GenericState,
        action: CropAction,
        next_state: GenericState,
        time: TimeIndex,
    ) -> Reward:
        del state, next_state, time
        return 1.0 if action == self.good else 0.0


def test_backward_induction_selects_best_action_on_tiny_mdp() -> None:
    mdp = TinyMDP()
    result = BackwardInductionSolver().solve(mdp)

    assert result.objective_value == 1.0
    selected_action = result.policy.action(
        mdp.initial_state(),
        0,
        mdp.actions(mdp.initial_state(), 0),
    )

    assert selected_action == mdp.good
    assert result.metadata["solver"] == "backward_induction"
