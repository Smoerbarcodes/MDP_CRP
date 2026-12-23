# A Multi-Objective Markov Decision Framework for Crop Rotation Planning

This repository accompanies the paper *A Multi-Objective Markov Decision Framework for Crop Rotation Planning*. It implements a finite-horizon, multi-objective crop-rotation MDP, the four-field potato–wheat case study, and workflows for reproducing the paper and evaluating alternative policies.

## EJOR manuscript version

Use release [`v.1.0.0`](https://github.com/Smoerbarcodes/MDP_CRP/releases/tag/v.1.0.0) to reproduce the results in the manuscript prepared for the *European Journal of Operational Research* by Jakob Geertsen Kristensen, Lars Relund Nielsen and Sune Lauth Gadegaard. The preprint has a separate release, [`v.1.0.0-preprint`](https://github.com/Smoerbarcodes/MDP_CRP/releases/tag/v.1.0.0-preprint).

### Optimal policies for the example in Section 3

[Download the policy diagrams (PDF)](supplement/section-3-policies.pdf).
The supplement shows the eight efficient deterministic policies for the
single-field example. The policies are ordered by increasing expected total
yield. The second value counts the expected number of stages with low disease
among stages 4, 5 and 6.

Start at the leftmost box and follow the arrows as the disease level becomes
known. Each box records the two previous crops, most recent first, and the
previous disease level. Solid arrows indicate crop A and dashed arrows indicate
crop B. Each diagram shows only the states reachable under that policy.
The separate four-field potato–wheat case study is documented below.

## Python and R implementations

The Python workflows below solve the model and reproduce the results archived
in [Paper_outputs](Paper_outputs/). The [R implementation](r-model/README.md)
uses MDP2. Its [source document](r-model/model.Rnw) presents the equations
alongside the code for solving the potato–wheat case study, evaluating policies
and generating the case-study tables and figures.

The two implementations run independently. The [R inputs](r-model/data/)
include the baseline, the sensitivity scenarios and the original policy
registers used for comparison. The R report reads the shared mathematical
notation from [notation.tex](r-model/notation.tex) and writes its figures and
tables to the project root. See [Matching R](#matching-r) for implementation differences.

## Reproducing the paper with Python

Use **CPython 3.13.5**, the version recorded in the paper-run environment. From the repository root, create and activate a virtual environment. On Windows PowerShell, use:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

Install the package and run the canonical reproduction:

```sh
python -m pip install -e .
python run_paper_workflow.py
```

The workflow solves the policies, runs the sensitivity and restriction analyses, evaluates the risk profiles, and generates the figures, tables and policy bundles. Allow several hours for the full run. The earlier run took about eight hours. Full-state optimisation can increase the runtime and memory requirements. Regenerated sections and their shared policies go to `Paper_outputs/reproduced/`. Detailed intermediate numerical outputs go to `Paper_outputs/reproduced/analysis/`. The repository includes the reference results under `Paper_outputs/`. Add `--verify` to compare a new run with those results.

## Available workflows

1. **Reproduce all paper outputs.** Run `python run_paper_workflow.py`. The analysis settings are in `configs/paper/settings.yaml`. Outputs use the paper directories described above.
2. **Reproduce selected paper outputs.** Run `python run_paper_components.py baseline fixed-rotations`. Select any combination of `baseline`, `fixed-rotations`, `baseline-pareto`, `profitability`, `disease-sensitivity`, `potato-restrictions`, `nitrogen-limit`, and `risk-profile`. The runner automatically includes the baseline solve for the fixed rotations and the baseline frontier for disease sensitivity, potato restrictions, and the risk profile. The component `profitability` covers both crop profitability and crop response. Selected components write their results to the same paper directories as the full run.
3. **Solve a single scalarisation.** Run `python -m mdp_project.scripts.solve_policy --config configs/solve.yaml`. Set `model_config_path`, `solve.solver_name`, and `solve.scalarization` in the YAML. The command prints the initial scalarised value and saves an artifact under `policies/generated/<policy_run_name>/`.
4. **Evaluate a single policy.** Run `python -m mdp_project.scripts.evaluate_policy --config configs/evaluate.yaml`. The evaluation and comparison examples use the included gross-margin policy. Both can run directly after installation. To select another paper policy, use the `evaluation_path` in its figure or table's `*_policies.csv`, or in the section's `*_policy_registry.csv`. For a generated policy, use its artifact directory or policy pickle. Set the path in `evaluate.policy.path` or pass it with `--policy`. Set `model_config_path`, `evaluation_objectives`, and `evaluate.evaluation.method` to configure the evaluation. Use `exact`, `simulation`, or `both`. The results go to `outputs/evaluations/<evaluation_run_name>/`.
5. **Compare policies.** Run `python -m mdp_project.scripts.compare_policies --config configs/compare.yaml`. The example compares a dynamic gross-margin policy with fixed rotations of one to four break years on the same model. Edit `compare.policies` to select saved artifacts or fixed rotations, and use `compare.evaluation` to set the shared evaluation method. The results go to `outputs/comparisons/<comparison_run_name>/`.

Policy artifacts include Python pickles. Load artifacts from sources you trust and keep each pickle with its metadata and configuration snapshot.

## Mathematical model

The MDP allocates potato or wheat to each field each year over nine decision stages. Each field has a potato-intensity state and a potato-disease state. Potato intensity changes deterministically with crop choice. Disease evolves stochastically from local carryover and spatial interaction between fields. The main objectives are expected total gross margin and expected total nitrogen leaching. Weighted-sum scalarisation combines objectives for backward induction. The Pareto analysis varies those weights by dichotomic search. A dynamic policy can adapt to the current state and remaining horizon. Fixed-rotation benchmarks follow prescribed crop schedules. The identity checks reject an infeasible prescription at any reachable decision. See the paper for the full formulation.

## Configuration files

| Location | Contents |
| --- | --- |
| `configs/models/baseline.yaml` | Paper baseline, including field count, initial states, intensity levels, transition settings, and available objectives |
| `configs/models/potato_restrictions.yaml` and `nitrogen_limit.yaml` | Paper models for the potato-intensity restriction and the farm-level nitrogen input limit. The nitrogen-cap model inherits the baseline initial state. |
| `configs/solve.yaml`, `evaluate.yaml`, and `compare.yaml` | Generic workflow examples |
| `configs/paper/` | Paper baseline solve, scenario catalog, Pareto settings, comparison definitions, and plot settings |

For an alternative farm, copy `configs/models/baseline.yaml` to `configs/models/alternative.yaml`, copy `configs/solve.yaml` to `configs/solve_alternative.yaml`, and set its `model_config_path` to `models/alternative.yaml`. Give the solve a distinct `policy_run_name` and run `python -m mdp_project.scripts.solve_policy --config configs/solve_alternative.yaml`. Apply the same pattern to the evaluation and comparison YAML files. Paths to models and policies can be absolute or relative to the YAML that references them.

Use `model.field_areas` and `model.field_efficiencies` for farm dimensions and productivity, `model.z_bar` for the planting restriction, and `transition` for the intensity update, disease probabilities, and infection matrix. Under `reward.production`, crop-keyed tables accept `P` and `W` overrides for baseline yield, prices, variable costs, nitrogen and fungicide rates, leaching rates, and intensity or disease response factors. The `environmental_costs` table accepts nitrogen and fungicide cost overrides. The scenario catalog contains worked examples of model overrides. Scalarisation uses signed weights. Use a negative weight on nitrogen to penalise leaching in the maximisation problem.

The paper's profitability and crop-response comparison uses policies optimised solely for gross margin in their respective scenarios. The comparison evaluates those policies on the common unrestricted baseline model.

## Model inputs and provenance

All numerical inputs for the paper case study are included. The workflow requires no external datasets. The baseline code supplies the stylised farm structure, agronomic and economic inputs, and disease-transition tables in `src/mdp_project/models/crop_rotation_params.py`. The repository records these values as case-study assumptions and contains no parameter-by-parameter empirical source or calibration record. The paper scenario catalog specifies the alternative disease probabilities, crop returns and crop responses. The nitrogen caps are analysis scenarios.

### Field numbering

The paper and R label the 6 ha field as field 2 and the 4 ha field as field 3. Python uses the reverse numbering. Fields 1 and 4 are unchanged.

## Risk profiles and reproducibility

The risk profile reports the exact mean and standard deviation of the nine-year farm-level totals for gross margin and nitrogen leaching under each policy. The calculation conditions on the baseline initial state and uses the MDP's transition probabilities and rewards. The results are in `pareto_risk_profile.csv` and `pareto_risk_profile.tex`.

With the same configuration and software versions, exact optimisations and evaluations should match to floating-point tolerance. Timing, metadata timestamps, paths and rendered pixels can vary by machine. The verification option checks the gross-margin optimum, fixed-rotation performance, Pareto point counts and coordinates, sensitivity and restriction results, and the exact risk profiles. Omit `--verify` for a paper run with changed settings.

For simulations in the generic evaluation and comparison workflows, set `evaluation.random_seed` and `evaluation.num_replications` under the corresponding workflow section.

## Output structure

| Location | Contents |
| --- | --- |
| `Paper_outputs/<section>/` | Reference figures and tables, their `*_policies.csv` files, and a section policy registry |
| `Paper_outputs/policies/` | Shared reference policy bundles |
| `Paper_outputs/reproduced/` | Regenerated sections, policy bundles and detailed analysis results |
| `policies/generated/` | Policies generated by the single-scalarisation workflow |
| `outputs/` | General policy evaluation and comparison results |

The paper sections are `baseline`, `pareto_frontier`, `sensitivity/disease`, `sensitivity/crop_characteristics`, `production_restrictions/potato_intensity`, `production_restrictions/nitrogen_limits`, and `risk_profiles`. Resolve the `evaluation_path` column from the root of that snapshot and pass the resulting directory as the policy artifact path for evaluation.

Each shared bundle contains a reloadable `policy.pkl` and provenance in `metadata.json`. Its evaluation directories contain a model snapshot, exact objective totals and per-field metrics in `evaluation.json`, and joint state occupancy in `state_occupancy.csv.gz`. The latter contains every positive `Pr(S_t = s)` from the configured initial state, including the terminal stage. Planting counts use the action probabilities at decision stages. Intensity counts use the state at planting, and high-disease counts use the state after each season's transition.

## Policy identity and comparison

The paper and single-scalarisation workflows use backward induction on every physical state at each decision stage. This includes every possible first-year state even though evaluation starts at a single farm state. In the baseline there are 20,736 states and nine decisions per state. The terminal stage has no decision.

| Output | Meaning |
| --- | --- |
| `policy_hash` (alias `policy_hash_full`) | SHA-256 of all decisions, used to store and reload each distinct rule |
| `reachable_policy_hash` (alias `policy_hash_reachable`) | SHA-256 of decisions reachable under the policy in this evaluation |
| `evaluation_context_hash` | Python model and evaluation inputs, including the initial state, transition parameters and restrictions |
| `legacy_policy_hash` | Previous Python identifier for tracing regenerated rules back to the old archive |

Starting at the initial state, the algorithm follows all successors with strictly positive transition probability under the selected action. It takes the union at each stage. Multiplying probabilities along a path could discard a very unlikely sequence through underflow. The support calculation avoids that multiplication, applies no tolerance and also runs for simulation-only reports. Probabilities themselves stay outside both policy hashes.

### Matching R

The formats follow `case_policy_hash` and `case_reachable_policy_hash` in `model.Rnw`. Each UTF-8 stream starts with `crop-policy-v1` or `crop-reachable-policy-v1` and a second line such as `fields=1,2,3,4`. Decision records look like `0|((1,3,2,1),(L,L,L,L))|PWWP`. Records use zero-based stages, then bytewise state-label order. Each line ends with LF, including the last. Field positions remain in physical order. Policy names, scalarisation weights and scenario names do not enter either digest.

Before comparing policy hashes, use the same [field numbering](#field-numbering) for both states and actions. Python breaks scalarisation ties by action order. R can use gross margin and leaching as secondary criteria.

The full hash describes the prescribed schedule even in unreachable states where the schedule would be infeasible. A reachable violation is an error.

### Reading comparisons and figures

Under a common evaluation context, `policy_equivalence.csv` in the comparison directory classifies a pair as `identical` for matching full hashes, `equivalent` for matching reachable hashes alone, and `different` otherwise. The first two imply equal state occupancies and objective distributions for the same returns. Different rules may still yield identical objective values. The comparison helper rejects missing hashes or incompatible domains. Across contexts, it reports full identity or `different_context` and leaves evaluation equality unset.

In both `Paper_outputs/policies/` and `Paper_outputs/reproduced/policies/`, `policy-index.csv` gives one row per reachable hash, `policy-evaluations.csv` records section and scenario uses, and `policy-equivalence.csv` compares distinct full rules in each context. As in R, two evaluations sharing either hash receive a common figure number, including transitive chains of matches. A shared label alone cannot establish pairwise equivalence across scenarios. Fixed groups use hatted break years. The workflow rejects conflicting fixed intervals in a group. Very short horizons can make several schedules coincide.

Section registries and figure/table indexes preserve the original policy names, weights and trial identifiers. Use `policy_number` and `shared_policy_label` for the common figure labels. Numbering follows first appearance in the available paper figures, then the remaining evaluations. A selected run refreshes the lookup and labels for available sections. Numbers can change as new sections are added.

Old archives can contain implicit actions outside the original solve domain. Regenerate those policies before using the new identifiers. Existing reference files stay in place. The legacy column reconstructs the former Python digest using the old state enumeration and fallback solely for migration. The two R-compatible hashes never use this fallback.

## Installation and tests

`pyproject.toml` records the tested runtime dependency versions. Install the test extra and run the lightweight suite with:

```sh
python -m pip install -e ".[test]"
python -m pytest
```

The tests include R-format fixtures, a reduced paper run and end-to-end comparisons. Two reference checks use the included baseline and risk archives and are skipped when these are absent. Use the paper workflow with `--verify` for a complete numerical comparison.

## Citation and release

Cite the software as [`v.1.0.0`](https://github.com/Smoerbarcodes/MDP_CRP/releases/tag/v.1.0.0). See [CITATION.cff](CITATION.cff) for the software and manuscript citation details.
