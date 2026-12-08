# Project documentation

Start with [project onboarding](../Readme.md#quick-start) for installation,
data setup, and a first experiment. This index covers detailed workflows, design
records, and written results reviews.

## Guides

Instructions for current workflows:

- [Environment setup and maintenance](guides/environment_setup.md)
- [Data preparation, provenance, and analysis](guides/data_and_analysis.md)
- [Data provenance and measurement appendix (D07)](paper/data_provenance_and_measurement_appendix.md)
- [Shared predictive experiments and artifacts](guides/predictive_experiments.md)
- [FT-Transformer usage](guides/ft_transformer_usage.md)
- [TabPFN usage](guides/tabpfn_usage.md)
- [TabICL setup and usage](guides/tabicl_usage.md)
- [TabPFN inference benchmarking](guides/tabpfn_benchmark.md)
- [Comparison reporting](guides/reporting.md)
- [NHANES adaptation reporting and Candidate A figure/table packages](guides/adaptation_reporting.md)
- [Final Candidate A experiments: Newton execution, inventory, resume and retry](guides/x03_research_execution.md)

## Final experiment workflow

For the completed **220-run Candidate A study**, start with the
[research execution guide](guides/x03_research_execution.md): prepare the approved
inputs and checkpoints, generate and inspect model plans, submit Newton jobs,
and verify the complete run inventory. Its opening pending-status notes record
launcher development; see the [results review](results/x03_candidate_a_results.md)
for completed execution evidence.

After execution, use [adaptation reporting](guides/adaptation_reporting.md) for
paired comparisons and bootstrap intervals, then its
[publication figure/table instructions](guides/adaptation_reporting.md#candidate-a-final-publication-candidate-stage-3).
Generated reports and model artifacts are ignored by Git and must be produced or
obtained separately. Earlier predictive examples are separate from this final
adaptation workflow.

## Workflow shortcuts

- [Dataset provenance and raw-file recovery](guides/data_and_analysis.md#raw-data-and-provenance)
- [Pinned TabICL checkpoint download and verification](guides/tabicl_usage.md#pinned-checkpoint-setup)
- [Full preparation and analysis command sequence](guides/data_and_analysis.md#running-the-current-analysis-pipeline)
- [Four-model comparison report](guides/reporting.md#four-model-comparison-report-e04b)
- [Candidate A final publication candidate: reproduction, artifact index and LaTeX review](guides/adaptation_reporting.md#candidate-a-final-publication-candidate-stage-3)

## Plans

Design decisions and implementation-stage acceptance records. Historical sections
retain their original scope; use each document's current-status notes.

- [Research questions and hypotheses — approved (R04)](plans/research_questions.md)
- [Source and citation inventory — planning review complete (R05)](plans/r05_source_inventory.md)
- [Implemented-model comparison — reviewed (R05)](plans/r05_model_comparison.md)
- [Adaptation and mitigation review](plans/r05_adaptation_mitigation_review.md)
- [R05 closeout and follow-up audit](plans/r05_closeout_audit.md)
- [Research contribution and scope — approved (R06)](plans/r06_research_contribution.md)
- [NHANES adaptation protocol — approved and executed (X01)](plans/x01_adaptation_protocol.md)
- [Evaluation and uncertainty protocol — planning complete (E05)](plans/e05_evaluation_protocol.md)
- [X02 Stage 2E Newton pilot — completed](plans/x02_stage2e_newton_pilot.md)
- [Related-work draft — reviewed](paper/related_work_draft.md)
- [Shift and evaluation discussion — reviewed](paper/shift_and_evaluation_discussion.md)

- [FT-Transformer integration plan](plans/ft_transformer_integration_plan.md)
- [TabICL integration plan](plans/tabicl_integration_plan.md)

## Results reviews

Tracked written analyses and validation records:

- [FT-Transformer predictive results](results/ft_transformer_predictive_results.md)
- [FT-Transformer feasibility evidence](results/ft_transformer_stage3_results.md)
- [TabICL predictive results](results/tabicl_predictive_results.md)
- [TabICL feasibility evidence](results/tabicl_stage3_results.md)
- [Candidate A adaptation results and final figure/table review](results/x03_candidate_a_results.md)

These documents are maintained research narratives. Project scripts do not generate
them. The repository-root `results/` directory holds generated predictions,
metrics, reports, figures, and fitted artifacts; those outputs are ignored by Git.
Moving these written reviews does not change generated-output locations.
The reporting CLI accepts `--output-dir` under `results/reports/` and refuses
existing output directories.

See [PROJECT_CHECKLIST.md](../PROJECT_CHECKLIST.md) for ownership, contributions,
commit/PR evidence, and remaining research tasks.

- [X02 Newton feasibility and approval](results/x02_stage2e_feasibility.md)
- [Approved X01 execution freeze](plans/x01_execution_freeze.json)
