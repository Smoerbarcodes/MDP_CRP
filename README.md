# Markov Decision Processes for Crop Rotation Problems

This repository accompanies the paper *Markov Decision Processes for Crop Rotation Problems*. It implements a finite-horizon, multi-objective crop-rotation MDP, the four-field potato–wheat case study, and workflows for reproducing the paper and evaluating alternative policies.

## Reproducing the paper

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
python run_paper_workflow.py --verify
```

The workflow solves the policies, runs the sensitivity and restriction analyses, evaluates the risk profiles, and generates the figures, tables and policy bundles. Allow several hours for the full run. The original complete run took about eight hours on its workstation. Regenerated sections and their shared policies go to `Paper_outputs/reproduced/`. Detailed intermediate numerical outputs go to `Paper_outputs/reproduced/analysis/`. The `--verify` option checks the regenerated results against the bundled references.

## Available workflows

1. **Reproduce all paper outputs.** Run `python run_paper_workflow.py --verify`. The analysis settings are in `configs/paper/settings.yaml`. Outputs use the paper directories described above.
2. **Reproduce selected paper outputs.** Run `python run_paper_components.py baseline fixed-rotations --verify`. Select any combination of `baseline`, `fixed-rotations`, `baseline-pareto`, `profitability`, `disease-sensitivity`, `potato-restrictions`, `nitrogen-limit`, and `risk-profile`. The runner automatically includes the baseline solve for the fixed rotations and the baseline frontier for disease sensitivity, potato restrictions, and the risk profile. The component `profitability` covers both crop profitability and crop response. Selected components write their results to the same paper directories as the full run.
3. **Solve a single scalarisation.** Run `python -m mdp_project.scripts.solve_policy --config configs/solve.yaml`. Set `model_config_path`, `solve.solver_name`, and `solve.scalarization` in the YAML. The command prints the initial scalarised value and saves an artifact under `policies/generated/<policy_run_name>/`.
4. **Evaluate a single policy.** Run `python -m mdp_project.scripts.evaluate_policy --config configs/evaluate.yaml`. The example evaluates the bundled gross-margin policy. To select another paper policy, use the `evaluation_path` in its figure or table's `*_policies.csv`, or in the section's `*_policy_registry.csv`. For a generated policy, use its artifact directory or policy pickle. Set the path in `evaluate.policy.path` or pass it with `--policy`. Set `model_config_path`, `evaluation_objectives`, and `evaluate.evaluation.method` to configure the evaluation. Use `exact`, `simulation`, or `both`. The results go to `outputs/evaluations/<evaluation_run_name>/`.
5. **Compare policies.** Run `python -m mdp_project.scripts.compare_policies --config configs/compare.yaml`. The example compares a dynamic gross-margin policy with fixed rotations of one to four break years on the same model. Edit `compare.policies` to select saved artifacts or fixed rotations, and use `compare.evaluation` to set the shared evaluation method. The results go to `outputs/comparisons/<comparison_run_name>/`.

Policy artifacts include Python pickles. Load artifacts from sources you trust and keep each pickle with its metadata and configuration snapshot.

## Mathematical model

The MDP allocates potato or wheat to each field each year over nine decision stages. Each field has a potato-intensity state and a potato-disease state. Potato intensity changes deterministically with crop choice. Disease evolves stochastically from local carryover and spatial interaction between fields. The main objectives are expected total gross margin and expected total nitrogen leaching. Weighted-sum scalarisation combines objectives for backward induction. The Pareto analysis varies those weights by dichotomic search. A dynamic policy can adapt to the current state and remaining horizon. Fixed-rotation benchmarks follow prescribed crop schedules and use the model's feasible-action fallback when needed. See the paper for the full formulation.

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

The paper sections are `baseline`, `pareto_frontier`, `sensitivity/disease`, `sensitivity/crop_characteristics`, `production_restrictions/potato_intensity`, `production_restrictions/nitrogen_limits`, and `risk_profiles`. Resolve the `evaluation_path` column from the root of that snapshot and pass the resulting directory as the policy artifact path for evaluation. See the [paper output guide](Paper_outputs/README.md) for the policy CSV schemas.

Each shared bundle contains a reloadable `policy.pkl` and provenance in `metadata.json`. Its evaluation directories contain a model snapshot, exact objective totals and per-field metrics in `evaluation.json`, and joint state occupancy in `state_occupancy.csv.gz`. The latter contains every positive `Pr(S_t = s)` from the configured initial state, including the terminal stage. Planting counts use the action probabilities at decision stages. Intensity counts use the state at planting, and high-disease counts use the state after each season's transition.

The policy SHA-256 identifies the action prescribed at each decision stage and structurally defined state. Evaluations use a separate model-context identifier so the same policy can link to several scenarios. Regenerated section indexes include evaluated Pareto trials as well as retained points. The existing reference figures and tables predate this archive, so their indexes cover the recovered policies. To promote reviewed outputs to the reference, copy their section files together with the shared policy and evaluation bundles listed by the index.

## Installation and tests

`pyproject.toml` records the tested runtime dependency versions. Install the test extra and run the lightweight suite with:

```sh
python -m pip install -e ".[test]"
python -m pytest
```

The test suite includes small MDP and workflow checks and re-evaluates the bundled baseline policy. Use the paper workflow with `--verify` for a complete numerical comparison.

## Citation and release

See [CITATION.cff](CITATION.cff) for citation metadata. Confirm the final paper author list and publication identifiers before archiving. An open-source license decision is pending.
