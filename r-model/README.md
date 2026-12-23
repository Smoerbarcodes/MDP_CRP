# Potato–wheat case study in R

All model, analysis, verification, persistence and plotting R code is inline in
`model.Rnw`, alongside the relevant equations. Baseline inputs are in
`data/paper-inputs.json`; the separate `data/scenario-inputs.json` contains the
paper's sensitivity cases and both nitrogen-cap grids. There are nine production
stages plus a zero-return terminal stage. The first stage contains the initial
state; each later stage contains all 20736 physical states.

## Inputs and reproduction

The R report reads the manuscript's notation commands from `main.tex` in the
repository root. It also reads the following files under `r-model/data/`.

| File | Purpose |
| --- | --- |
| `paper-inputs.json` | Baseline case |
| `scenario-inputs.json` | Sensitivity cases and nitrogen limits |
| `reference-policy-register/*-policy-registry.csv` | Original reference values for the default comparisons |

The five reference registers cover the baseline, crop characteristics, disease,
potato intensity and nitrogen limits. Keep the original registers with the R
inputs so the numerical comparisons use the same benchmarks as the paper.

After installing the dependencies listed below, start R from the repository
root and run:

```r
options(crop.mode = "fresh", crop.save_cap_instances = FALSE)
knitr::knit("r-model/model.Rnw", output = "r-model/model.tex")
```

No saved results or native binaries are needed before this run. Fresh mode
rebuilds the analyses and runs the verification checks; compiling `model.tex`
into the report PDF is a separate step. This is a substantial computation:
even with cap-instance saving disabled, baseline and non-cap native models are
generated locally and require substantial disk space. The current binary store
is approximately 22 GB; fresh runs alongside existing outputs also need room
for staging and retained recovery copies.

The folder's `.gitignore` excludes `instances/`, `results/`, `previous-*/`,
`fresh-*/` and `model.tex`. The ignore rules also cover the generated report and its LaTeX
intermediates. These files remain available locally but are not supplied by a
normal clone. In particular, output CSVs under `results/paper-data/` are also
ignored. A separate results archive should keep binaries, matching manifests
and policy files together if reloading without recomputation is required.

For reproducible environments, record the R and package versions and the
MDP2 source commit when using a development build. No dependency lockfile is
currently supplied. Saved native models record their MDP2 version and require
a matching installed version when loaded.

## Output layout

| Location | Contents |
| --- | --- |
| `model.pdf` | Compiled report containing Tables 5–6 and Figures 4–7 |
| `instances/` | Flat, prefixed native `.bin` files only |
| `../*.tikz` | Paper plots at the project root without timestamp metadata |
| `../case-policy-comparison.tex`, `../case-variances.tex` | Paper tables at the project root |
| `results/paper-data/` | Output CSVs with the same stems as their plots/tables |
| `results/instances/` | Instance manifests and binary-component catalogue |
| `results/policies/` | Complete policy choices, shared layouts, hash/number index and evaluations |
| `results/table-5/`, `results/table-6/` | Detailed numerical results and policy moment metadata |
| `results/cache/` | Compact analysis models, shared probability kernels and disposable caches |
| `results/verification/` | Reference snapshot, numerical comparisons and binary-reload checks |
| `results/archive/` | Previous generated instances and build material |

There are no table preview PDFs. Table 6 uses the output stem
`case-variances` for matching filenames; its current values are exact
MDP2 moments, not simulations. The four case-study plot stems are
`case-baseline-frontier`, `case-disease-pressure-comparison`,
`case-potato-intensity-restrictions`, and `case-nitrogen-input-limits`.
Figure 7 uses the refined cap grid as a line without point markers or policy labels.
Its plot and CSV use `case-nitrogen-input-limits`; the original coarse-grid optima
remain in the analysis cache and `figure-data.rds$original_cap_grid` for reuse
and reference checks.

## Binary instances

By default, native models are saved for the baseline and non-cap scenarios.
Set `crop.save_cap_instances = TRUE` to save the full nitrogen-cap decision
models as well. This can add about 119 GiB for the current grids. Existing cap
binaries are left intact; this option controls new builds, not deletion.
Full models retain every admissible action at all nine production stages.

Cap optima, complete policies, both policy identifiers, evaluation inputs and
a relative baseline-model reference are always saved in the compact cap result
files. Fixed cap policies can be evaluated under the baseline dynamics. To
optimise again under a cap, call `solve_case_scalarisation(model, 1,
nitrogen_limit = cap)`; this reapplies the annual admissibility mask. Loading an
unrestricted baseline and optimising it directly does not enforce the cap.

`save_case_instance()` writes a **full decision model** with every admissible
action, using a prefix such as `baseline-`. It stages files before publication
and stores each byte-identical component once. A changed price scenario usually
needs only changed return components. Cap scenarios share all components when
their admissible action sets coincide. Identical policies can still correspond
to different decision models when their constraints or inputs differ. The ordered manifest
`results/instances/<name>.rds` specifies the ten binary files, SHA-256 checksums,
parameters, state/action enumeration and admissibility. Its JSON companion gives
the component filenames and checksums for inspection.

After generation the builder is discarded. `load_case_instance(name)` calls
`MDP2::load_mdp()` on the manifest's ordered binary files, checks checksums and
MDP2 version, and returns `mdp` (live native model), `metadata` (manifest), and
`stage_rows` (physical rows in each native stage). It never rebuilds an instance
or reads a native pointer from RDS. Keep the binary store and manifests together.
A loaded model can be optimised again with `MDP2::run_value_ite()`.

Gross margin is retained as a return conditional on next-stage disease.
Leaching is deterministic given the current state and action, so the binary
representation stores it once per action. This mixed representation preserves
both expectations and variances. It does not average the stochastic gross-margin
return before storing it.

Table 6's 13 baseline frontier policies and three fixed rotations (2 to 4 break years) all load the
same baseline model. `set_case_instance_policy()` restores their archived choices
with `MDP2::set_policy()` after mapping MDP2's final state IDs and local action
indices. `load_case_policy_risk_model(hash)` returns that full decision model
with the requested selection restored. Policy metadata and per-state moments
are in `results/table-6/<hash>/model-info.rds`; no policy-specific binaries are
created. Means, variances, second moments and SDs use `run_calc_weights()`.

## Run and reload

Required R packages: MDP2, tidyverse, jsonlite, knitr, kableExtra, here, digest,
ggrepel, tikzDevice and Rcpp. A C++ compiler is needed for the inline streaming
writer. A LaTeX installation is needed for TikZ text measurements during plot
generation; latexmk and pdfLaTeX are also needed to compile the report.
Compilation products are disposable under `results/cache/rcpp/`.

After the initial fresh run, reuse valid calculations from the repository root:

```r
options(crop.mode = "update", crop.save_cap_instances = FALSE)
knitr::knit("r-model/model.Rnw", output = "r-model/model.tex")
```

| Option | Behaviour |
| --- | --- |
| `crop.mode = "update"` (default) | Reuses valid calculations; recomputes missing/stale results and redraws selected outputs. |
| `crop.mode = "render"` | Uses validated calculations to redraw outputs. Never optimises; fails with an update instruction if a required cache is absent or stale. |
| `crop.mode = "fresh"` | Rebuilds kernels, policies, all analyses and non-cap native models from scratch, and runs all checks regardless of section flags. Publishes staged output folders only after success, with rollback on publication errors. Previous folders remain in `previous-*` for recovery. |
| `crop.save_cap_instances = FALSE` (default) | Retains compact cap results and complete policies, without generating native cap binaries. `TRUE` also saves and verifies those binaries. |
| `crop.table5`, `crop.figures`, `crop.table6` | Select report sections in update/render; defaults are `TRUE`. Fresh runs all. |
| `crop.build` | Controls the native scenario batch in update (default `TRUE`). Render skips it; fresh runs it. |
| `crop.verify` | Controls small independent verification in update (default `TRUE`). Render skips it; fresh runs it. |
| `crop.table6_cache` | Reuses valid native moment calculations by default. `FALSE` recalculates in update; render requires caches and fresh ignores them. |
| `crop.frontier_epsilon` | Dichotomic-search tolerance, default 2; changing it invalidates frontier results. |
| `crop.compare_previous` | Compares numerical results against the original paper registers in `data/reference-policy-register/`. Default `TRUE`. |

For a complete rebuild, use `options(crop.mode = "fresh")` before knitting.
No generated calculation cache is read from the previous run. Baseline JSON,
scenario JSON and report source files are never replaced. Failed fresh runs
leave active outputs untouched and their staging folder available for diagnosis.
Recovery folders are not read by update/render. PDF compilation is a separate
final step after a successful knit; fresh publication covers generated data,
binaries, tables and graphics.

Compile the knitted TeX using latexmk. Normal builds use pdfLaTeX, matching the
LaTeX Workshop recipe. Sandbox builds follow `AGENTS.md`: use LuaLaTeX with a
writable temporary output directory and set `TEXMFCACHE`, `TEXMFVAR`,
`TEXMFCONFIG`, and `PAR_GLOBAL_TEMP` to that directory. Copy only the final
`model.pdf` back into this folder. TeX intermediates and caches stay temporary.

## Policies, figures and checks

Each complete state/stage decision rule has a SHA-256 hash, including choices
at unreachable states. Policy hashes exclude evaluation inputs; those have a
separate context hash. Policies and layouts are stored once in `results/policies/`.
Each evaluation also has `reachable_policy_hash`: only stage/state/action
records reachable from the supplied initial state by strictly positive
transitions enter this hash. It uses graph support, without probability pruning
or multiplication, so even extremely unlikely paths are retained. The terminal
stage contributes no action. Changing an off-path action changes `policy_hash`
but leaves `reachable_policy_hash` unchanged. The context hash records the
transition probabilities and inputs; matching reachable records alone do not
imply equal objectives across contexts.

Plots assign the same number when either `policy_hash` or
`reachable_policy_hash` matches. Groups include transitive chains of these
matches, with deterministic first-appearance numbering. Old numbers and legacy
mappings are not preserved. The index has one row per reachable hash; several
rows can share a number. Complete policies remain stored
by `policy_hash` so they can be loaded and evaluated in another context.
Reachable identifiers are scenario-specific: even an identical full policy can
have a different reachable identifier when transition support changes, while
retaining the same policy number through its complete hash. Figure 5 labels each policy/location
once. Figure 6 uses the paper's grey solid baseline, black dashed restriction,
and circle/triangle/square markers. Figure 7 starts with 54 seed caps,
including 2040, 2050, increments of 50, and thresholds bracketing the steep part.
It then scans every rising section: intervals gaining at least 100 EUR are split
at feasible action thresholds until the cap gap is at most 10 kg N or no further
threshold remains inside. Flat sections keep their original spacing. Settings
are in `scenarios.nitrogen_refinement` in the scenario JSON; the final solved
grid and `refinement-intervals.csv` audit are saved under
`results/cache/frontiers/nitrogen-limits-fine/`. This sampling rule does not
provide an interpolation error bound. Grid selection is independent of cache
history; valid calculations are reused. Reference comparisons retain all original
caps, while the audit verifies resolution and monotonicity on the added grid.

Verification covers small-case transitions, native optimisation, full trajectory
moments, binary round trips, admissibility, reachable policy identity and
forward/backward expectations. `results/verification/comparison.csv` compares
corrected results with the original Python paper registers. Scenario economic
endpoints must agree; other differences are exported for review. The old
`before-layout` snapshot describes the superseded spatial-on-wheat convention.

The corrected baseline gross margin is 323771.40 EUR and leaching is 2367.07 kg N.
Fixed rotations read `scenarios.fixed_rotation.field_order = [1,3,2,4]`.
The weaker-yield factor at intensity 2 is 0.94. All nine policy-comparison rows
and the disease, restriction and cap objectives are checked against the same
unrounded original Python registers retained in `data/reference-policy-register/`. Archived Table 6
comparisons are excluded; new native risk calculations retain their independent
forward-mean, trajectory and binary-reload verification.

Render-only mode can display Table 6 calculated with an older MDP2 version
when its results, per-policy metadata and binary manifest agree on that version,
inputs, method and component checksums. It retains the original version in the
metadata and never loads those binaries. New native calculations require the
installed MDP2 version; an upgrade may require a fresh build.

The corrected spatial kernel sets Y=L deterministically under wheat, retaining
local pressure X. Native models and moment results must be rebuilt after this
change. Numerical checks now use the original Python paper registers; the
before-layout snapshot remains historical evidence of the preceding convention.

## Individual label positions

Edit `case_label_offsets` in the plotting section of `model.Rnw`:

```r
case_label_offsets <- tibble::tribble(
  ~figure, ~label, ~scenario,                ~x_nudge_mm, ~y_nudge_mm,
  4L,      "2",    "",                        0,          -2,
  4L,      "5",    "",                        0,          -2,
  5L,      "4",    "higher-disease-pressure", -1.5,         2
)
```

Each row adjusts a displayed policy label in one figure. An empty scenario
selector applies to all occurrences; use `baseline`, `higher-disease-pressure`,
or `lower-disease-pressure` to select an individual occurrence in Figure 5.
Coincident shared labels are drawn once and move together; overlapping selectors
are rejected. Positive x moves
right, positive y moves up; negative values move left or down. Fixed-rotation
labels can be selected using their plot text, for example `"$\\hat{2}$"`.
Offsets are applied after ggrepel in physical millimetres at export size, with
connector starts following the labels. LaTeX resizing scales these distances.
Use `crop.mode="render"` to regenerate figures and the report without solves.
Figure 7 remains line-only. Renumbered policies require reviewing label settings.

## Root paper assets

Both render and update write the two paper tables and all four case-study TikZ
plots directly beside `main.tex`. The report remains in `r-model/` and uses
relative `../` paths to those plots. Fresh mode stages assets inside its temporary
case directory, then publishes only those six named root files with rollback;
it preserves all other root files. Previous outputs remain in a recovery folder.
