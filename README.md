# CRP MDP

Research codebase for a finite-horizon Markov Decision Process project on
potato crop-rotation planning.

The current baseline implements the stylised model from Sections 3 and 4 of the
paper draft:

- farm state `((z^1, q^1), ..., (z^M, q^M))`
- crop-regime actions `P` potato and `W` wheat for each field
- state-dependent admissibility: potato is feasible only when `z <= z_bar`
- deterministic potato-intensity update using `Gamma(alpha_z z + eta_z 1{k=P})`
- two-stage health-pressure transition with local carryover and spatial pressure
- stage objective components for gross margin, environmental input, nitrogen,
  fungicide, and high-pressure field-year counts
- exact finite-horizon backward induction
- multi-objective weighted-sum meta-solver that repeatedly runs backward
  induction under different scalarizations

## Structure

- `src/mdp_project/core/`: immutable state, action, policy, and type definitions
- `src/mdp_project/models/`: finite-horizon interfaces, toy MDP, crop MDP, parameters
- `src/mdp_project/transitions/`: intensity and health-pressure transition logic
- `src/mdp_project/rewards/`: stage objective-vector construction
- `src/mdp_project/solvers/`: backward induction and multi-objective meta-solver
- `src/mdp_project/simulation/`: rollout and simulation-based evaluation
- `src/mdp_project/experiments/`: config-driven experiment runner
- `configs/`: baseline and small test YAML configurations
- `tests/`: transition, reward, solver, and crop-model tests

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Run The Baseline Experiment

```powershell
python scripts/run_main_experiment.py
```

The default `configs/experiment_01.yaml` inherits `configs/base.yaml`, builds
the four-field, five-year baseline crop-rotation MDP, and solves it once per
configured scalarization.

## Scalarizations

Weighted sums are configured in YAML:

```yaml
scalarizations:
  - name: profit_environment_health
    weights:
      gross_margin: 1.0
      environmental_input: -1.0
      high_pressure_count: -250.0
```

The crop model always constructs the full objective vector first. Weights and
component discounts live in scalarization specs, so sensitivity analysis can
change trade-offs without editing transition or reward code.

## Run The Toy Smoke Test

```powershell
python scripts/run_small_example.py
```

This still runs the tiny toy MDP, which is useful for checking the generic
solver and simulation path.

## Run Tests

```powershell
python -m pytest
```

## Sensitivity Analysis Entry Points

- intensity and admissibility: `configs/base.yaml` under `transition` and `model`
- local carryover probabilities: `crop_rotation_params.py`
- spatial thresholds and infection matrix: `crop_rotation_params.py` or config
- gross margin and input burdens: `rewards/reward_builder.py`
- baseline yields, prices, costs, and multipliers: `crop_rotation_params.py`
- objective selection and weights: YAML `scalarizations`

The committed-market problem in the paper is not implemented yet. It should
attach as a new reward/objective builder using the same state and transition
kernel.
