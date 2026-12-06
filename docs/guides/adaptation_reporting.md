# Candidate A adaptation reporting

Stage 2D implements the approved [E05 analysis](../plans/e05_evaluation_protocol.md);
it does not itself produce research results or approve the pending X01 freeze.
The reporting command reads saved research predictions; it does not fit models,
load checkpoints, or load canonical test features or labels.

## Inputs and command

After Newton feasibility and an actual final protocol freeze have been approved,
use the project environment and supply the validated Stage 2A manifest, approved
freeze, explicit research run root, and a **new** report directory:

```bash
python -m src.reporting.adaptation \
  --manifest-dir results/adaptation/x01_v1/manifest \
  --freeze /path/to/approved-freeze.json \
  --run-root results/adaptation/x01_v1/research/approved-runs \
  --output-dir results/reports/adaptation/approved-report
```

These are illustrative paths, not a claim that approval or research runs exist.
The run root must be within `results/adaptation/x01_v1/research/`. The report
directory must be separate from the run root and must not exist. See
[X01 Section 10](../plans/x01_adaptation_protocol.md#10-x02-stage-2b-matrix-and-single-run-execution)
for the freeze record and execution gate. Artificial approval-shaped fixtures
belong only in temporary test directories, never in the real results tree.

The reporter validates the approved grid, manifest, freeze, effective scientific
profile, checkpoint hashes recorded by runs, run artifacts and hashes, label
accounting, and ordered fitting/selection/query provenance. It reads canonical
split-assignment identities, not test feature rows or labels. Saved predictions
must contain the exact NHANES test cohort, binary labels, finite probabilities,
and matching 0.5 decisions. Prediction rows are aligned by domain and participant
ID; labels must agree across runs. The observed cohort must have 545 negatives
and 101 positives. Device and checkpoint-location overrides and code revisions
are recorded, not required to be identical; scientific settings and checkpoint
content hashes must match the approved profile.

An unapproved directory or incompatible artifact causes an error rather than
being silently dropped. The output's `inventory.csv` identifies incompatible
run artifacts and `report_status.json` records failure. Missing, running,
failed, and incomplete runs remain visible in the inventory. No existing report
or run artifacts are overwritten, including failed reports; choose a fresh
output directory on retry.

## Output files

- `inventory.csv`: each approved run's identity, status, and diagnostic.
- `run_metrics.csv`: one row per completed run with AUC, average precision,
  Brier score, log loss, fixed-threshold metrics, confusion counts, ECE, and
  10-bin calibration JSON. A run appears once even when reused in contrasts.
- `comparisons.csv`: all approved contrast cells, expected and available paired
  seeds, missing run IDs, and complete/incomplete status.
- `paired_differences.csv`: per-seed metrics and signed improvements for available
  pairs, explicitly marked when their cell is incomplete.
- `summary.csv`: **complete five-seed cells only**, one row per metric,
  containing both condition means and sample SDs, mean paired improvement,
  paired sample SD, and percentile interval.
- `bootstrap_effects.csv`: all bootstrap mean paired effects for complete cells;
  `bootstrap_indices.npy` records the common participant draws when any cell is
  complete. The `.npy` rows contain indices into the ascending canonical test-ID
  order, with negatives followed by positives within each draw.
- `report.md`: concise primary AUC summary, incomplete cells, and limitations.
- `report_metadata.json`: input and code hashes, run metadata hashes and
  deployment provenance, software, bootstrap settings/index hash, counts, and
  reporting time. `report_status.json` marks completion or failure.

An empty research root yields a completed **incomplete** report with an
inventory and no five-seed summaries or intervals. Available partial seed
metrics do not make a comparison complete. A failed report directory is not a
completed report.

## Calculation and interpretation

Mixed versus real-only is primary; mixed versus the corresponding synthetic-only
anchor is a supporting **pipeline contrast**, not an isolated synthetic-utility
effect. AUC and AP use mixed minus comparator; Brier and log loss use comparator
minus mixed, so positive effects are improvements. Metrics are computed for
each seed before averaging; predictions are never averaged into an ensemble.
The real-only run is reused across sources and the anchor across budgets.

One NumPy `default_rng` stream (seed 20261112) makes 2,000 draws, sampling
participants with replacement within outcome classes. All runs, conditions,
seeds, and metrics use the same draws. Each replicate averages the five
within-seed effects, and the 2.5th and 97.5th percentiles use linear
interpolation. The point estimate is the original cohort's mean paired effect.
The existing predictive metric implementations and probability handling are
used. These are pointwise intervals conditional on the fitted models and the
observed cohort/class composition, not full training-sample uncertainty or
simultaneous intervals. The unweighted participant bootstrap ignores NHANES
survey design and does not support national-population inference; crossing zero
does not establish equivalence.

Reporting time is separate from run time. The full 220-run bootstrap has not
been benchmarked here; runtime depends on the number of completed runs and
available hardware.

## Fixture validation

The reporting regression suite exercises the complete report-generation path
with five artificial paired seeds, participant-varying imperfect predictions,
and six fixed stratified draws. It independently computes AUC from positive/
negative pairs, average precision from score thresholds, Brier and log loss
from their formulas, and percentile bounds by linear interpolation. For all
four metrics it checks each saved bootstrap effect, the point estimate, and
both interval bounds; each fixture interval has nonzero width. The fixture
distinguishes per-seed effects from an averaged-probability ensemble and from
unpaired participant draws. A separate artificial test retains the prescribed
2,000-replicate path. No real research predictions were evaluated.

## Candidate A main ROC-AUC figures (Stage 1)

Generate figures from the transferred **completed full-grid report**, without
training, inference, reading prediction values, or recomputing bootstrap draws:

```bash
python -m src.reporting.adaptation_figures \
  --report-dir results/adaptation/x01_v1/reports/full_grid_3c1d1c2 \
  --output-dir results/adaptation/x01_v1/figures/main_roc_auc_v2
```

The output directory must be new, separate from the input report and canonical
research run collection (including ancestor/descendant overlap and resolved
symlink aliases). Nothing is overwritten. The report's Newton deployment paths
and trained-model files need not exist locally. Matplotlib uses the headless
Agg backend; dependencies are already declared in the project environment.

The command accepts `x02_adaptation_report_v1`, verifies completion and counts
(220 unique runs, 48 complete comparisons), and requires the saved E05 bootstrap
settings. It checks exact table columns, unique IDs and scientific keys, all
four models/two sources/three positive budgets/seeds 42–46, and anchor uniqueness.
Every plotted condition has five seeds. All 24 primary ROC-AUC cells are
reconciled with per-run mixed and real-only means and within-seed differences.
The extended shared loader also validates all four metrics and both contrasts,
including the 192 saved means/effects and sample SDs (ddof=1).
Numeric bounds and interval ordering are checked. CSV reconciliation uses
**absolute tolerance 1e-12, relative tolerance zero**. No duplicates, missing
seeds or incomplete comparisons are dropped or filled.

Outputs:
- `roc_auc_by_real_label_budget.pdf` and `.png`: four shared-scale model panels,
  numeric budget spacing, five-seed mean lines and subdued individual points.
  Real-only runs appear once; synthetic-only anchors are excluded. No uncertainty
  band is added.
- `roc_auc_incremental_synthetic_utility.pdf` and `.png`: two source panels with
  the 12 model/budget rows, shared horizontal limits and a zero reference.
  Saved percentile endpoints are drawn directly; an interval need not contain
  its mean effect.
- `captions.md`: budget accounting, estimand, uncertainty and interpretation
  caveats for use alongside the figures.
- `artifact_index.md`: descriptive filenames and suggested manuscript roles
  (added by the Stage 3 implementation; earlier accepted directories are unchanged).
- `figure_manifest.json`: hashes of the five consumed input files, available
  report/deployment identifiers, figure-module hash, library versions, ordered
  plotted values, numerical tolerance, filenames and rendering settings.
- `figure_status.json`: `completed` only after successful PDF/PNG, captions and
  manifest generation and a second input-hash check. Rendering failures retain
  their output evidence and record `failed`; choose a fresh directory to retry.

PDF and 300-DPI PNG exports come from the same figure objects. The figure command
validates saved report-table consistency; it neither regenerates the report nor
newly validates its predictions, bootstrap replicates or model artifacts.
Inspect both PNGs, the captions and completion status before paper use.
The initial `main_roc_auc_v1` export is retained; `main_roc_auc_v2` corrects crowded
effect-axis tick labels without changing results. Stage 1 was reviewed and
accepted on 2026-12-06. Stage 2 is also accepted; final document-layout review
and paper integration remain pending.

## Candidate A supplementary figures and paper tables (Stage 2)

The default command still exports only the two main ROC-AUC figures. Add the
explicit supplementary option to generate the complete package in a **new**
directory:

```bash
python -m src.reporting.adaptation_figures \
  --report-dir results/adaptation/x01_v1/reports/full_grid_3c1d1c2 \
  --output-dir results/adaptation/x01_v1/figures/main_and_supplementary_v1 \
  --include-supplementary
```

This directory has already been generated locally; use a fresh name to rerun.
Earlier Stage 1 directories and the source report are preserved. No raw data,
participant predictions, models, inference or new bootstrap draws are involved.

The 12 figures (each vector PDF and 300-DPI PNG) are:
- The two accepted main ROC-AUC views.
- Absolute-budget and primary paired-effect views for `average_precision`,
  `brier_score` and `log_loss` (six figures). Average precision is not trapezoidal
  PR-AUC; absolute Brier/log-loss axes explicitly state lower is better.
- `{metric}_mixed_vs_synthetic_only_pipeline_contrast` for all four metrics.
  These are mixed-versus-synthetic-only **pipeline contrasts**, not isolated
  effects of adding real rows: selection supervision can also differ. Each
  source/seed anchor is shared across budgets, not counted as extra runs.

All panels retain the Stage 1 model/source/budget/seed order and colors.
Limits are shared within a figure, not forced across different metrics.
Positive improvement is mixed minus comparator for ROC-AUC/AP and comparator
minus mixed for Brier/log loss. Saved percentile endpoints are drawn directly,
even when the interval excludes its point estimate.

The single loader reconciles all 192 rows against the uniquely identified runs:
five-seed arithmetic means, sample between-seed SDs (`ddof=1`), and mean/SD of
correctly signed within-seed differences. Tolerance remains absolute `1e-12`,
relative zero. All numerical values must be finite and SDs nonnegative.
ROC-AUC/AP/Brier values must lie in `[0, 1]` and their differences in `[-1, 1]`.
Log loss is nonnegative without an upper bound of one, and its effects/intervals
have no imposed unit bound. Intervals must be finite and ordered; they are reused,
not recalculated.

Tables:
- `results_table.csv`: 192 tidy rows, with readable model/source/metric/contrast
  labels, budget, five seeds, condition means/SDs, paired improvement/SD, and saved
  interval endpoints. Float serialization retains full round-trip precision.
  All `*_sd` columns describe sample **between-seed variability**, not intervals.
- `table_{metric}_vs_{contrast}.tex`: eight separate 24-row booktabs-compatible
  `tabular` fragments, grouped by source, model and budget. Require
  `\usepackage{booktabs}`; headers use standard `\shortstack`. Use `\input{...}`
  inside separately captioned table/appendix floats. For narrow layouts, use
  `\small`/reduced `\tabcolsep` after checking readability. Do not force a wide
  table into the page by excessive shrinking; review headers or placement instead.

Display means/SDs use four decimals; paired means/SDs and intervals use six.
Nonzero values that would round to zero use scientific notation, avoiding
misleading negative zero. Labels are LaTeX-escaped; there are no rankings, stars,
best-cell highlighting or equivalence claims. Add the supplied caption caveats:
intervals are pointwise, conditional on fitted models and observed class
composition, not full training-sample uncertainty or simultaneous intervals.
The analysis is unweighted and does not support national-population inference;
crossing zero does not establish equivalence. Seed SDs are not confidence intervals.

The accepted Stage 2 manifest inventories all 36 files: 24 image files, nine table files,
captions, manifest and completion status. It records all plotted numerical data,
ordering, sign definitions, table precision, input hashes, library versions and
the module hash covering both plotting and table generation. No additional
code module was introduced. Input hashes are rechecked before completion.

Stage 2 is implemented, generated and fixture-validated (20 figure/table tests
and ten existing adaptation-reporting tests). All 12 PNGs and the LaTeX fragments
were inspected; no presentation correction was identified. Both main PNGs are
byte-identical to the accepted Stage 1 exports. LaTeX compilation was **not**
checked because no LaTeX toolchain was available. The user subsequently accepted
Stages 1 and 2 and independently confirmed all 20 figure/table tests passed.
Compilation and final manuscript-width approval were not established by that
acceptance; paper integration remains pending.

## Candidate A final publication candidate (Stage 3)

Reproduce from the supplied completed report, using NumPy, pandas and Matplotlib
from the declared project environment (Matplotlib uses Agg; no model libraries
or LaTeX installation are required for export):

```bash
python -m src.reporting.adaptation_figures \
  --report-dir results/adaptation/x01_v1/reports/full_grid_3c1d1c2 \
  --output-dir results/adaptation/x01_v1/figures/publication_candidate_v2 \
  --include-supplementary
```

This output already exists locally; the preliminary Stage 3 v1 package is also
retained. To rerun, choose another unused output name;
the command refuses overwrite. The input is the **transferred saved report**,
not a fresh report generated from predictions. Reports and exports under
`results/` are Git-ignored and are **not available in a fresh clone**: supply the
completed report separately at the input location before running this command.
Only the five documented input tables/metadata files are consumed. Neither
raw participants, trained models nor bootstrap replicates need to be supplied
for plotting. This stage does not publish or archive research artifacts.

The final candidate contains **37 files**: 12 vector PDFs, 12 300-DPI PNGs,
the full-precision 192-row CSV, eight 24-row LaTeX fragments, standalone captions,
an artifact index, manifest and completion status. The generated
[`artifact_index.md`](../../results/adaptation/x01_v1/figures/publication_candidate_v2/artifact_index.md)
links every figure and numerical table, without assigning manuscript numbers:

| Group | Stable names | Suggested use |
|---|---|---|
| Two main figures | `roc_auc_by_real_label_budget`, `roc_auc_incremental_synthetic_utility` | Main-text performance context and primary incremental synthetic utility |
| Six secondary primary-comparison figures | `{average_precision,brier_score,log_loss}_{by_real_label_budget,incremental_synthetic_utility}` | Appendix absolute performance and secondary effects |
| Four supporting figures | `{roc_auc,average_precision,brier_score,log_loss}_mixed_vs_synthetic_only_pipeline_contrast` | Appendix pipeline contrasts, not isolated effects of adding real rows |
| Full-precision CSV | `results_table.csv` | Numerical reproducibility source for all 192 cells |
| Eight fragments | `table_{metric}_vs_{real_only,synthetic_only}.tex` | Separate metric/contrast tables; optional main-text ROC-AUC primary companion, others appendix |

The paper need not include all 12 figures. Copy the individual blocks from
[`captions.md`](../../results/adaptation/x01_v1/figures/publication_candidate_v2/captions.md)
with their comparator, budget and uncertainty definitions intact. Absolute
figures show five-seed arithmetic means and individual run points, with no
uncertainty bands. Tables label sample SDs as between-seed variability; effect
plots show mean paired differences and saved participant-bootstrap endpoints,
not SD error bars. Each effect caption independently states the conditional,
pointwise, unweighted analysis limits and that crossing zero is not equivalence.
Supporting captions also explain selection-supervision differences and reuse
of synthetic-only anchors. Average precision is not trapezoidal PR area;
Brier/log-loss improvement uses comparator minus mixed, so positive always
means improvement.

### Manifest scope and final verification

The complete-package schema is now `candidate_a_figures_tables_v3`.
`primary_metric` and `primary_comparison` explicitly identify ROC-AUC and
matched real-only supervision. `package_scope` lists all four exported metrics
and both contrasts, their primary/supporting roles, 12 figures and 192 table
rows. Metric-specific `effect_definitions`, per-figure specifications, full
plotted values and saved endpoints remain present. The ambiguous legacy
top-level `metric`/`contrast` fields are absent from the complete package.
The default two-figure command retains those unambiguous aliases and its v1
schema, with explicit package scope limited to ROC-AUC/real-only. Full report
ordering and reconciliation metadata describe the loader's validation scope,
not additional figures produced by the default command.

The single figure-module hash covers plotting, tables, captions and index;
no material code module was added. Input hashes are checked again before
completion. Missing or empty inventoried artifacts prevent successful status.
Final checks reconciled all 192 numerical rows, sample SDs and paired effects,
144 absolute means and saved endpoints; the source report and all three earlier
export directories retained their hashes. All 12 final PNGs are byte-identical
to the accepted Stage 2 images. The manifest inventory matches the 37 nonempty
files and the implementation hash.

### Publication-size figure review

No repository paper template or confirmed formatting requirement was found.
The representative review layout is **US letter with 0.75-inch margins and
7-inch full-width figures**, not a course requirement. Both main figures and
all ten appendix candidates were inspected as 1,008-pixel-wide previews at
144 DPI, preserving aspect ratio (approximately 5.31-inch height for absolute
plots and 4.59–4.61 inches for effect plots). This was AI-assisted raster review,
not a compiled manuscript or physical print proof.

Labels, legends/long source names, markers, styles, shared limits, interval
endpoints and zero lines remained readable without clipping or overlap.
No observed problem justified a layout change; the accepted rendering settings
and main figures are preserved. Use full-width placement (`figure*` in a
two-column manuscript if appropriate), not a shrunken single-column layout.
The final manuscript's actual page size, fonts and print readability still
require human approval.

### LaTeX review wrapper and remaining checks

No `pdflatex`, `lualatex` or `tectonic` toolchain was available. All eight
fragments received syntax/content review: balanced braces/tabular environments,
six columns, 24 rows each, correct metric/contrast ordering and numerical
rounding agreement with the CSV. **They were not compiled or visually reviewed
in a LaTeX-generated PDF.** Overfull-box checks and final table-width approval
remain pending. No large toolchain was installed.

Copy the following minimal wrapper as `review.tex` into a **separate review
directory** containing copies of the candidate PDFs and eight `.tex` fragments,
or upload those files to a new Overleaf project. It explicitly loads `booktabs`;
`geometry`, `graphicx` and T1 font encoding support this representative layout.
Do not add scratch files to the completed candidate's manifest-controlled directory.

```latex
\documentclass[11pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=0.75in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\newcommand{\reviewtable}[3]{%
  \clearpage
  \section*{#2}
  \noindent\begingroup\small\setlength{\tabcolsep}{2pt}
  \input{#1}\par\endgroup
  \medskip\noindent Five paired seeds; means and sample SDs (ddof=1)
  describe between-seed variability. Paired improvement is #3;
  positive means improvement. Intervals are saved pointwise 95\%
  participant-bootstrap percentile intervals conditional on the five
  fitted models and observed cohort/class composition, not full
  training-sample or simultaneous uncertainty. The analysis is unweighted,
  not national-population inference; crossing zero is not equivalence.
  Synthetic-only tables are pipeline contrasts: selection supervision can
  differ and anchors shared across budgets are not additional runs.
}
\begin{document}
\section*{Main absolute ROC-AUC: full-width review}
\includegraphics[width=\linewidth]{roc_auc_by_real_label_budget.pdf}
\clearpage
\section*{Primary ROC-AUC effects: full-width review}
\includegraphics[width=\linewidth]{roc_auc_incremental_synthetic_utility.pdf}
\reviewtable{table_roc_auc_vs_real_only.tex}{Primary ROC-AUC}{mixed minus matched real-only}
\reviewtable{table_roc_auc_vs_synthetic_only.tex}{Supporting ROC-AUC pipeline contrast}{mixed minus source-matched synthetic-only}
\reviewtable{table_average_precision_vs_real_only.tex}{Average precision versus real-only}{mixed minus matched real-only}
\reviewtable{table_average_precision_vs_synthetic_only.tex}{Supporting Average precision pipeline contrast}{mixed minus source-matched synthetic-only}
\reviewtable{table_brier_score_vs_real_only.tex}{Brier score versus real-only}{matched real-only minus mixed}
\reviewtable{table_brier_score_vs_synthetic_only.tex}{Supporting Brier score pipeline contrast}{source-matched synthetic-only minus mixed}
\reviewtable{table_log_loss_vs_real_only.tex}{Log loss versus real-only}{matched real-only minus mixed}
\reviewtable{table_log_loss_vs_synthetic_only.tex}{Supporting Log loss pipeline contrast}{source-matched synthetic-only minus mixed}
\end{document}
```

Local check, **only where a LaTeX compiler is already installed**:

```bash
review_dir=$(mktemp -d)
cp results/adaptation/x01_v1/figures/publication_candidate_v2/*.tex \
   results/adaptation/x01_v1/figures/publication_candidate_v2/*.pdf "$review_dir/"
# Save the wrapper above as "$review_dir/review.tex", then:
cd "$review_dir"
pdflatex -interaction=nonstopmode -halt-on-error review.tex
pdflatex -interaction=nonstopmode -halt-on-error review.tex
grep -nE 'Overfull|Underfull' review.log
```

The final grep exits 1 when no such warnings occur. Inspect every table page
in `review.pdf` at actual size, not just compilation success. In Overleaf,
select `review.tex` as the main document, use pdfLaTeX, recompile and inspect the
PDF and full log for errors/overfull boxes. Review font/column readability,
clipping and interval formatting. If a table is too wide, adjust headers,
column separation or page placement sensibly rather than applying excessive
`\resizebox` shrinking; preserve the full-precision CSV and documented rounding.
Add individual captions appropriate to the final manuscript, retaining the
scientific limits above and the approved budget accounting.

Stage 3 implementation, automated validation and representative PNG review are
complete. Human approval of the final caption/index wording, actual manuscript
placement and LaTeX compilation/width remains open. Manuscript integration,
final paper writing and unrelated figure tasks are not completed by this package.
