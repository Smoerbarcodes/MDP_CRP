# CRP MDP

Research codebase for a finite-horizon Markov Decision Process (MDP) for
potato crop-rotation planning.

This README has three purposes:

1. introduce the baseline crop-rotation model;
2. document the five-phase research workflow;
3. maintain a development log of completed work and next priorities.

The five-phase workflow described below is the source of truth for current
development. Older experiment scripts are retained only as compatibility and
smoke-test entry points.

## Research Objective

The project studies crop-rotation decisions across multiple fields when current
crop choices affect future potato intensity, disease pressure, production, and
environmental outcomes.

The implementation separates:

- the **model**, which defines states, actions, transitions, and objective
  components;
- the **solver**, which optimizes a scalarized finite-horizon objective;
- the **policy artifact**, which stores a solved decision rule;
- the **evaluation**, which measures any saved or fixed policy independently
  of how it was created;
- the **analysis**, which compares policies and approximates objective
  trade-offs.

This separation is important. Evaluation and comparison must not silently
rerun optimization, and changing reporting objectives must not change a saved
policy.

## Baseline Model

The current baseline implements the stylised crop-rotation model from Sections
3 and 4 of the paper draft.

### State

The farm state is

```text
((z^1, q^1), ..., (z^M, q^M))
```

where, for each field:

- `z` is the discretized potato-intensity state;
- `q` is the health or disease-pressure state;
- `M` is the configured number of fields.

The baseline model configuration uses:

- four fields;
- potato-intensity levels `z = {0, 1, 2, 3}`;
- disease-pressure levels `q = {0, 1, 2}`;
- a nine-stage horizon;
- discount factor `1.0`;
- initial local state `(z, q) = (0, 0)` for every field.

### Actions And Admissibility

Each field receives one crop-regime action per stage:

- `P`: potato;
- `W`: wheat.

Potato is admissible on a field only when:

```text
z <= z_bar
```

The action for the farm is the joint crop allocation across all fields.

### Potato-Intensity Dynamics

The continuous potato-intensity index is updated deterministically:

```text
alpha_z * z + eta_z * 1{crop = P}
```

It is then mapped to a configured discrete level by `Gamma`. The baseline
configuration is:

```yaml
model:
  num_fields: 4
  z_levels: [0, 1, 2, 3]
  gamma_thresholds: [0.75, 1.50, 2.25]

transition:
  alpha_z: 0.65
  eta_z: 2.0
```

Field count and potato-intensity discretization are therefore changed through
the model configuration, not by editing Python model code.

### Disease-Pressure Dynamics

Disease pressure follows a two-stage stochastic transition:

1. local carryover based on the field's current state and crop;
2. spatial pressure from the other fields through the infection matrix.

The current probability tables, field characteristics, and infection matrix
are defined in
`src/mdp_project/models/crop_rotation_params.py`.

### Objective Components

The reward builder constructs the complete stage objective vector before any
optimization weights are applied:

- `gross_margin`;
- `environmental_input`;
- `high_pressure_count`;
- `nitrogen`;
- `fungicide`.

Optimization uses weighted sums of selected components. Positive weights
maximize a component; negative weights penalize it. Evaluation objectives are
configured separately and may differ from the objectives used to optimize a
saved policy.

### Solution Method

The baseline is solved exactly by finite-horizon backward induction.

The current Pareto workflow is a weighted-sum approximation: it solves the MDP
once for each configured scalarization and evaluates the resulting policies on
a common objective set. It is not yet a dedicated Pareto-front algorithm.

## Five-Phase Workflow

The workflow uses one model configuration and four workflow configuration
types. Only phases 2 and 5 call backward induction.

### Phase 1: Configure The Model

Start from:

```text
configs/models/base_model.yaml
```

The model configuration defines the concrete MDP instance:

- horizon and discount factor;
- field count;
- intensity levels and discretization thresholds;
- initial state and potato-admissibility threshold;
- transition settings;
- reward settings;
- available and default evaluation objectives;
- crop identifiers.

Build and validate the model configuration with:

```powershell
python -m mdp_project.scripts.validate_config configs/models/base_model.yaml
```

Alternative model configurations should be separate files under
`configs/models/`. This makes sensitivity cases reproducible and prevents
baseline parameters from being overwritten.

### Phase 2: Solve And Save A Policy

Example configuration:

```text
configs/solve/solve_policy_example.yaml
```

Run:

```powershell
python -m mdp_project.scripts.solve_policy --config configs/solve/solve_policy_example.yaml
```

The solver:

1. loads the referenced model configuration;
2. constructs the MDP;
3. applies the configured weighted-sum scalarization;
4. solves by backward induction;
5. saves the policy artifact.

Artifacts are written to:

```text
outputs/solved_policies/<policy_run_name>/
```

An artifact can contain:

- `policy.pkl`;
- `value_function.pkl`;
- `q_values.pkl` when requested;
- `metadata.json`;
- `config_snapshot.yaml`.

Metadata records the model-config path and hash, solver, scalarization,
objective order, horizon, discount factor, solve configuration, and creation
time.

### Phase 3: Evaluate One Policy

Example configurations:

```text
configs/evaluate/evaluate_policy_example.yaml
configs/evaluate/evaluate_fixed_rotation_example.yaml
```

Run:

```powershell
python -m mdp_project.scripts.evaluate_policy --config configs/evaluate/evaluate_policy_example.yaml
```

The evaluated policy may be:

- a saved optimized artifact;
- a fixed rotation;
- a myopic scalarized policy.

Evaluation can be exact, simulation-based, or both. It does not call backward
induction for saved or fixed policies.

Outputs are written to:

```text
outputs/evaluations/<evaluation_run_name>/
```

Current outputs include objective totals, objective values by time, state
marginals, terminal-state distributions, trajectory summaries, rotation
summaries, heatmaps, plots, and mechanism diagnostics when the required value
function is available.

### Phase 4: Compare Policies

Example configuration:

```text
configs/compare/compare_policies_example.yaml
```

Run:

```powershell
python -m mdp_project.scripts.compare_policies --config configs/compare/compare_policies_example.yaml
```

Saved artifacts and fixed rotations can be mixed in one comparison. Every
policy is evaluated on the same model and objective set.

Outputs are written to:

```text
outputs/comparisons/<comparison_run_name>/
```

The comparison workflow does not optimize policies. Its purpose is to compare
already-defined decision rules consistently.

### Phase 5: Approximate The Pareto Frontier

Example configurations:

```text
configs/pareto/pareto_frontier_example.yaml
configs/pareto/pareto_frontier_profit_environmental.yaml
configs/pareto/pareto_frontier_profit_disease.yaml
```

Run:

```powershell
python -m mdp_project.scripts.approximate_pareto_frontier --config configs/pareto/pareto_frontier_example.yaml
```

For each configured scalarization, the workflow:

1. solves the MDP by backward induction;
2. saves or reuses the corresponding policy artifact;
3. evaluates the policy on a common objective set;
4. writes the approximate Pareto points and classifications;
5. produces configured pairwise trade-off plots.

Outputs are written to:

```text
outputs/pareto/<pareto_run_name>/
```

By default, policies created during the run are stored below:

```text
outputs/pareto/<pareto_run_name>/solved_policies/
```

## Policy Configuration

A saved policy:

```yaml
policy:
  name: profit_only
  type: saved_artifact
  path: outputs/solved_policies/profit_only
```

A fixed rotation:

```yaml
policy:
  name: fixed_rotation_break_2
  type: fixed_rotation
  potato_crop: P
  wheat_crop: W
  break_years: 2
```

A myopic policy:

```yaml
policy:
  name: myopic_example
  type: myopic
  scalarization:
    type: weighted_sum
    objectives: [gross_margin, environmental_input]
    weights: [1.0, -1.0]
```

When a saved artifact is loaded, its stored model-config hash is compared with
the requested model configuration. A mismatch produces a warning.
State/action incompatibilities fail during evaluation rather than being
silently repaired.

## Project Structure

- `configs/models/`: concrete MDP configurations;
- `configs/solve/`: single-policy optimization configurations;
- `configs/evaluate/`: single-policy evaluation configurations;
- `configs/compare/`: multi-policy comparison configurations;
- `configs/pareto/`: weighted-sum Pareto approximation configurations;
- `src/mdp_project/core/`: states, actions, policies, and shared types;
- `src/mdp_project/models/`: finite-horizon model interfaces and parameters;
- `src/mdp_project/transitions/`: intensity and disease transition logic;
- `src/mdp_project/rewards/`: stage objective construction;
- `src/mdp_project/solvers/`: backward induction and scalarized MDP views;
- `src/mdp_project/io/`: policy artifact serialization;
- `src/mdp_project/policies/`: fixed, myopic, saved, and configured policies;
- `src/mdp_project/analysis/`: policy evaluation, diagnostics, summaries, and plots;
- `src/mdp_project/scripts/`: the five-phase command-line entry points;
- `tests/`: model, transition, reward, solver, policy, and workflow tests;
- `outputs/`: generated artifacts and analysis results.

## Setup And Verification

Create the environment and install the package:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Run all tests:

```powershell
python -B -m pytest
```

Run lint checks:

```powershell
python -m ruff check --no-cache src tests scripts
```

Run the small generic solver smoke test:

```powershell
python -B scripts/run_small_example.py
```

The older `scripts/run_main_experiment.py`, `configs/base.yaml`, and
`configs/experiment_01.yaml` are compatibility entry points. New research runs
should use the five-phase workflow.

## Development Log

### Completed By 2026-06-24

- Implemented the finite-horizon crop-rotation MDP.
- Implemented potato-intensity and disease-pressure transitions.
- Implemented the gross-margin, environmental-input, nitrogen, fungicide, and
  high-pressure objective components.
- Implemented exact backward induction.
- Implemented weighted-sum scalarization without embedding weights in the
  model or reward logic.
- Separated model configuration, optimization, evaluation, comparison, and
  Pareto approximation into five explicit phases.
- Added saving and loading of policy artifacts with configuration hashes and
  readable metadata.
- Added exact and simulation-based policy evaluation.
- Added fixed-rotation and optional myopic benchmark policies.
- Added policy comparisons, summaries, heatmaps, diagnostics, and Pareto plots.
- Consolidated configuration loading and model construction.
- Consolidated configured policy creation into one policy module.
- Removed obsolete compatibility wrappers and duplicate helpers.
- Moved field count, potato-intensity levels, and discretization thresholds
  from hard-coded model implementation into model configuration.
- Added an isolated smoke test covering all five workflow phases.
- Verified the code with Ruff and 27 passing tests.

## Next Work

The items below are planned directions, not implemented features.

### 1. Improve Computation Time

Priority: high.

Before changing algorithms, establish reproducible timing and memory
benchmarks for representative horizons, field counts, and admissibility
settings.

Candidate improvements:

- profile state enumeration, transition construction, reward evaluation, and
  backward-induction loops separately;
- measure the benefit and memory cost of transition and reward caches;
- avoid constructing states that are unreachable at a given time;
- reduce repeated objective-vector calculations across scalarizations;
- reuse compatible value calculations and policy artifacts where mathematically
  valid;
- parallelize independent scalarization solves;
- add benchmark tests that detect computational regressions.

Any optimization must preserve transition probabilities, rewards, selected
actions, and objective values on the existing regression cases.

### 2. Improve Pareto-Front Generation

Priority: high.

The current method uses a manually specified weighted-sum grid. This can miss
non-convex parts of a Pareto frontier and may spend many solves in regions that
produce duplicate policies.

Planned investigation:

- normalize or scale objectives explicitly before generating weights;
- detect and remove duplicate objective points and duplicate policies;
- identify dominated points robustly;
- adaptively refine scalarizations where neighboring solutions differ;
- compare weighted sums with epsilon-constraint or other multi-objective
  methods;
- store solve provenance so a frontier can be resumed incrementally;
- define convergence and coverage diagnostics for approximate frontiers.

The model, solver, and evaluation interfaces should remain separate so new
Pareto algorithms can orchestrate existing solves rather than rewriting model
logic.

### 3. Add Reproducible Sensitivity Analysis

Priority: high.

The first parameterization step is complete: field count, intensity levels,
and intensity thresholds now live in model YAML.

Next steps:

- define named sensitivity scenarios as model configurations;
- add configuration support for remaining scientific parameter tables where
  variation is needed;
- create a runner that varies one parameter or parameter group at a time;
- record model-config hashes and parameter values with every result;
- compare policy changes as well as objective changes;
- add plots and tables for sensitivity ranges and scenario comparisons;
- distinguish structural sensitivity, biological uncertainty, economic
  uncertainty, and preference-weight sensitivity.

Parameters should move to YAML only when there is a concrete sensitivity need.
Large probability tables may remain typed Python data or move to dedicated
data files if YAML becomes difficult to validate.

### 4. Strengthen Scientific Validation

Priority: medium.

- add regression tests for selected baseline policies and objective values;
- document units for all production and environmental parameters;
- verify probability tables and economic assumptions against the paper draft;
- add validation for configured levels against reward and transition table
  domains;
- document how `q` should be interpreted in reported health outcomes;
- define baseline result tables that can be reproduced before each release.

### 5. Extend The Research Model

Priority: later.

- implement the committed-market problem as a new reward/objective extension;
- investigate additional crops or rotation actions;
- consider uncertainty in prices, yields, and biological parameters;
- support alternative initial states and heterogeneous field scenarios;
- evaluate whether the current exact state representation remains practical as
  the model grows.

These extensions should reuse the existing state-transition-policy workflow
unless the research question requires a different model.

### 6. Retire Remaining Compatibility Code

Priority: low.

The old experiment runner is still useful as a toy smoke test and may be used
by old notebooks. Remove it only after checking external notebooks and scripts
for imports of:

- `mdp_project.experiments.run_experiment`;
- `scripts/run_main_experiment.py`;
- `configs/base.yaml`;
- `configs/experiment_01.yaml`.

## Maintaining This README

When a substantial feature or structural change is completed:

1. update the relevant workflow or model section;
2. add a dated bullet under **Development Log**;
3. remove or revise the corresponding item under **Next Work**;
4. record the verification commands and test count;
5. avoid documenting planned behavior as if it already exists.
