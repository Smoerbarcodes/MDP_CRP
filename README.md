# CRP MDP

Research codebase for a finite-horizon Markov Decision Process project on crop
rotation planning.

The package uses a `src/` layout and separates MDP model definitions from
solvers, simulation, experiments, and plotting. This first milestone provides a
high-quality scaffold only: interfaces, signatures, docstrings, tests, and
explicit TODO markers for the scientific model details.

## Structure

- `src/mdp_project/core/`: state, action, policy, and shared type definitions
- `src/mdp_project/models/`: abstract MDP interfaces and crop-rotation scaffold
- `src/mdp_project/solvers/`: solver interfaces and backward induction scaffold
- `src/mdp_project/simulation/`: rollout and policy evaluation utilities
- `src/mdp_project/rewards/`: reward composition placeholders
- `src/mdp_project/transitions/`: transition composition placeholders
- `src/mdp_project/experiments/`: config-driven experiment runner
- `src/mdp_project/visualization/`: plotting placeholders
- `configs/`: YAML configurations for small and main runs
- `tests/`: unit tests for scaffold behavior

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Run

```powershell
python scripts/run_small_example.py
python scripts/run_main_experiment.py
python -m pytest
```

## Milestone 1 Includes

- Base MDP and finite-horizon MDP interfaces
- Crop-rotation MDP scaffold with placeholder transition and reward builders
- Backward induction control flow for enumerable finite-horizon MDPs
- Rollout and repeated policy-evaluation scaffolds
- YAML config loading, logging, random seed, and validation utilities
- Tests that check structure and placeholder behavior

No real crop biology, agricultural parameterization, transition dynamics, or
calibrated reward formulas are implemented yet.
