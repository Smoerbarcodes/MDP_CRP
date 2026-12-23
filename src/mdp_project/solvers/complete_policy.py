"""Use the existing Bellman recursion on the complete physical state domain."""

from mdp_project.models.crop_rotation_mdp import CropRotationMDP
from mdp_project.solvers.multiobjective_backward_induction import ScalarizedMDPView


class CompletePolicyView(ScalarizedMDPView):
    """Expand only the solve domain. Keep the model's reachability API intact."""

    def state_indices_by_time(self):
        if not isinstance(self.mdp, CropRotationMDP):
            return super().state_indices_by_time()
        indices = tuple(range(self.mdp.num_indexed_states))
        return dict.fromkeys(range(self.horizon + 1), indices)

    def states_by_time(self):
        if not isinstance(self.mdp, CropRotationMDP):
            return super().states_by_time()
        states = tuple(
            map(self.mdp.state_from_index, range(self.mdp.num_indexed_states))
        )
        return dict.fromkeys(range(self.horizon + 1), states)
