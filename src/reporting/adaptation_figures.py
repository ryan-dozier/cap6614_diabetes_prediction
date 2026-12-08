"""Generate Candidate A figures and paper tables from a completed saved report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.paths import RESULTS_DIR

MODELS = ("catboost", "ft_transformer", "tabpfn", "tabicl")
MODEL_LABELS = ("CatBoost", "FT-Transformer", "TabPFN", "TabICL")
SOURCES = ("source", "kaggle")
SOURCE_LABELS = ("Original Synthetic", "Playground S5E12")
BUDGETS = (250, 500, 1000)
SEEDS = (42, 43, 44, 45, 46)
METRICS = ("roc_auc", "average_precision", "brier_score", "log_loss")
METRIC_LABELS = {
    "roc_auc": "ROC-AUC", "average_precision": "Average precision",
    "brier_score": "Brier score", "log_loss": "Log loss",
}
CONTRASTS = ("real_only", "synthetic_only")
CELL_KEY = ["model", "budget", "source", "contrast"]
RUN_KEY = ["model", "condition", "source", "budget", "seed"]
CSV_COLUMNS = {
    "run_metrics.csv": [
        "run_id", *RUN_KEY, *METRICS, "f1", "precision", "recall", "ece",
        "tn", "fp", "fn", "tp", "calibration_bins_json",
    ],
    "comparisons.csv": [
        *CELL_KEY, "status", "expected_seeds", "available_seeds", "missing_run_ids",
    ],
    "summary.csv": [
        *CELL_KEY, "metric", "n_seeds", "mixed_mean", "mixed_sd", "comparator_mean",
        "comparator_sd", "mean_improvement", "improvement_sd", "ci_lower", "ci_upper",
    ],
}
INPUT_FILES = ("report_status.json", "report_metadata.json", *CSV_COLUMNS)
STEMS = ("roc_auc_by_real_label_budget", "roc_auc_incremental_synthetic_utility")
# Absolute tolerance only: much smaller than displayed metric precision.
CSV_ATOL = 1e-12
STYLES = (
    ("Real-only", "#333333", "o", "-"),
    ("Mixed: Original Synthetic", "#0072B2", "s", "--"),
    ("Mixed: Playground S5E12", "#D55E00", "^", "-."),
)
CAPTIONS = """# Candidate A main ROC-AUC figures

## Absolute ROC-AUC across available real-label budgets

Lines show means across five paired seeds; small points show individual runs.
Points describe run variation, not confidence intervals. The x-axis uses numeric
budget spacing. Available real-label budgets include fitting/context and reserved
selection labels: 200/50, 400/100, and 800/200 for budgets 250, 500, and 1,000.
Mixed conditions contain 2,000 fitting/context rows, so synthetic counts decline
from 1,800 to 1,600 to 1,200 as the real budget increases. Foundation models leave
the reserved selection labels unused. Real-only runs appear once, independently
of their reuse across synthetic-source contrasts. Synthetic-only anchors are
not shown. All panels share the same displayed ROC-AUC range (not necessarily
the full [0, 1] range); no SD or confidence band is shown.

## Incremental synthetic utility

Effects average the five paired seed-level ROC-AUC differences: mixed minus
matched real-only supervision. Positive values indicate improvement. Intervals
are the saved pointwise 95% stratified participant-bootstrap percentile intervals,
conditional on the fitted models and observed cohort/class composition. They are
not between-seed confidence intervals, simultaneous intervals, or NHANES
survey-weighted population inference. Crossing zero does not establish
equivalence. A percentile interval need not contain its point estimate.

## Scope of figure validation

These figures use the transferred completed report, not newly regenerated
predictions or a regenerated report. The figure command checks report completion,
table schemas, unique keys, grid/seed coverage, numeric bounds, and reconciliation
of all four metrics and both contrasts, including five-seed means, sample SDs
(ddof=1), and signed paired effects (absolute tolerance 1e-12, relative tolerance
zero). It does not revalidate prediction contents, trained models, or bootstrap
replicates.
"""


@dataclass
class FigureData:
    metadata: dict[str, Any]
    input_sha256: dict[str, str]
    absolute_by_metric: dict[str, list[dict[str, Any]]]
    effects_by_metric: dict[str, dict[str, list[dict[str, Any]]]]
    table_rows: list[dict[str, Any]]

    @property
    def absolute(self) -> list[dict[str, Any]]:
        return self.absolute_by_metric["roc_auc"]

    @property
    def effects(self) -> list[dict[str, Any]]:
        return self.effects_by_metric["roc_auc"]["real_only"]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False, indent=2) + "\n")


def _keys(frame: pd.DataFrame, columns: list[str], expected: set[tuple], name: str) -> None:
    if frame.duplicated(columns).any():
        duplicates = frame.loc[frame.duplicated(columns, keep=False), columns]
        raise ValueError(f"{name}: duplicate keys: {duplicates.to_dict('records')[:5]}")
    actual = set(frame[columns].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(
            f"{name}: missing or unexpected grid/seed keys; "
            f"missing={sorted(expected - actual, key=str)[:5]}, "
            f"unexpected={sorted(actual - expected, key=str)[:5]}"
        )


def _bounded(frame: pd.DataFrame, columns: list[str], low: float, high: float, name: str) -> None:
    for column in columns:
        try:
            values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        except ValueError as exc:
            raise ValueError(f"{name}: {column} must contain numeric values") from exc
        if not np.isfinite(values).all() or np.any((values < low) | (values > high)):
            raise ValueError(f"{name}: {column} must be finite and within [{low}, {high}]")
        frame[column] = values


def load_report(report_dir: Path) -> FigureData:
    """Validate saved tables only; never load predictions or bootstrap draws."""
    payloads = {name: (report_dir / name).read_bytes() for name in INPUT_FILES}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()}
    documents = {}
    for name in ("report_status.json", "report_metadata.json"):
        try:
            documents[name] = json.loads(payloads[name])
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{name}: malformed JSON: {exc}") from exc
    status, meta = (documents[name] for name in ("report_status.json", "report_metadata.json"))
    if not isinstance(status, dict) or status.get("status") != "completed":
        raise ValueError("report_status.json: report must be completed")
    if not isinstance(meta, dict) or meta.get("status") != "completed":
        raise ValueError("report_metadata.json: report metadata must be completed")
    if meta.get("schema_version") != "x02_adaptation_report_v1":
        raise ValueError("report_metadata.json: unsupported report schema_version")
    counts = {"approved_run_count": 220, "completed_run_count": 220,
              "complete_comparisons": 48, "incomplete_comparisons": 0}
    for key, value in counts.items():
        if meta.get(key) != value:
            raise ValueError(f"report_metadata.json: {key} must be {value} for the completed grid")
    bootstrap = meta.get("bootstrap")
    if not isinstance(bootstrap, dict) or any(bootstrap.get(k) != v for k, v in {
        "seed": 20261112, "replicates": 2000, "rng": "numpy.default_rng",
        "class_counts": {"0": 545, "1": 101},
        "interval": "pointwise 95% percentile, linear interpolation",
    }.items()):
        raise ValueError("report_metadata.json: incompatible saved E05 bootstrap settings")
    if not isinstance(meta.get("metrics"), dict) or meta["metrics"].get("primary") != "roc_auc":
        raise ValueError("report_metadata.json: primary metric must be roc_auc")
    if meta["metrics"].get("secondary") != list(METRICS[1:]):
        raise ValueError("report_metadata.json: secondary metrics must be average_precision, brier_score, log_loss")
    frames = {}
    for name, columns in CSV_COLUMNS.items():
        frame = pd.read_csv(io.StringIO(payloads[name].decode("utf-8")),
                            keep_default_na=False, float_precision="round_trip")
        if list(frame.columns) != columns:
            raise ValueError(f"{name}: unsupported columns; expected {columns}")
        frames[name] = frame
    runs, comparisons, summary = (frames[name] for name in CSV_COLUMNS)
    if runs["run_id"].duplicated().any() or runs["run_id"].eq("").any():
        raise ValueError("run_metrics.csv: run IDs must be nonempty and unique")
    expected_runs = {
        (m, c, s, b, seed)
        for m in MODELS for b in BUDGETS for seed in SEEDS
        for c, s in (("real_only", "none"), ("mixed", "source"), ("mixed", "kaggle"))
    } | {(m, "synthetic_only", s, 0, seed) for m in MODELS for s in SOURCES for seed in SEEDS}
    _keys(runs, RUN_KEY, expected_runs, "run_metrics.csv")
    for row in runs.itertuples(index=False):
        synthetic = 0 if row.condition == "real_only" else 2000 - row.budget * 4 // 5
        expected_id = f"{row.model}_{row.condition}_{row.source}_B{row.budget}_S{synthetic}_seed{row.seed}"
        if row.run_id != expected_id:
            raise ValueError(f"run_metrics.csv: run ID {row.run_id!r} differs from identity {expected_id}")
    _bounded(runs, list(METRICS[:3]), 0, 1, "run_metrics.csv")
    _bounded(runs, ["log_loss"], 0, float("inf"), "run_metrics.csv")
    cells = {(m, b, s, c) for m in MODELS for b in BUDGETS
             for s in SOURCES for c in ("real_only", "synthetic_only")}
    _keys(comparisons, CELL_KEY, cells, "comparisons.csv")
    seed_string = ",".join(map(str, SEEDS))
    if not (comparisons["status"].eq("complete").all()
            and comparisons["expected_seeds"].eq(seed_string).all()
            and comparisons["available_seeds"].eq(seed_string).all()
            and comparisons["missing_run_ids"].eq("").all()):
        raise ValueError("comparisons.csv: every comparison must be complete with paired seeds 42-46")
    _keys(summary, [*CELL_KEY, "metric"],
          {(*cell, metric) for cell in cells for metric in METRICS}, "summary.csv")
    if not summary["n_seeds"].eq(5).all():
        raise ValueError("summary.csv: every cell must have five seeds")
    indexed = runs.set_index(RUN_KEY)
    absolute_by_metric = {}
    effects_by_metric = {}
    table_rows = []
    for metric in METRICS:
        selected = summary.loc[summary["metric"].eq(metric)].copy()
        maximum = float("inf") if metric == "log_loss" else 1
        _bounded(selected, ["mixed_mean", "comparator_mean"], 0, maximum, f"summary.csv {metric}")
        _bounded(selected, ["mixed_sd", "comparator_sd", "improvement_sd"],
                 0, float("inf"), f"summary.csv {metric}")
        effect_bound = float("inf") if metric == "log_loss" else 1
        _bounded(selected, ["mean_improvement", "ci_lower", "ci_upper"],
                 -effect_bound, effect_bound, f"summary.csv {metric}")
        if (selected["ci_lower"] > selected["ci_upper"]).any():
            raise ValueError(f"summary.csv: reversed {METRIC_LABELS[metric]} interval endpoints")
        absolute = []
        for model in MODELS:
            for condition, source in (("real_only", "none"), ("mixed", "source"), ("mixed", "kaggle")):
                for budget in BUDGETS:
                    values = [float(indexed.loc[(model, condition, source, budget, seed), metric])
                              for seed in SEEDS]
                    absolute.append({"model": model, "condition": condition, "source": source,
                                     "budget": budget, "seeds": list(SEEDS), "values": values,
                                     "mean": float(np.mean(values))})
        absolute_by_metric[metric] = absolute
        effects_by_metric[metric] = {}
        summaries = selected.set_index(CELL_KEY)
        for contrast in CONTRASTS:
            effects = []
            for source in SOURCES:
                for model in MODELS:
                    for budget in BUDGETS:
                        mixed = np.array([indexed.loc[(model, "mixed", source, budget, seed), metric]
                                          for seed in SEEDS])
                        comparator_source = "none" if contrast == "real_only" else source
                        comparator_budget = budget if contrast == "real_only" else 0
                        comparator = np.array([
                            indexed.loc[(model, contrast, comparator_source, comparator_budget, seed), metric]
                            for seed in SEEDS
                        ])
                        differences = (mixed - comparator) * (1 if metric in METRICS[:2] else -1)
                        row = summaries.loc[(model, budget, source, contrast)]
                        expected_stats = {
                            "mixed_mean": mixed.mean(), "mixed_sd": mixed.std(ddof=1),
                            "comparator_mean": comparator.mean(), "comparator_sd": comparator.std(ddof=1),
                            "mean_improvement": differences.mean(), "improvement_sd": differences.std(ddof=1),
                        }
                        for column, expected in expected_stats.items():
                            if not np.isclose(row[column], expected, atol=CSV_ATOL, rtol=0):
                                raise ValueError(
                                    f"summary.csv: {model} B{budget} {source} {contrast} {metric} {column} fails "
                                    f"run_metrics.csv reconciliation: saved={row[column]}, expected={expected}"
                                )
                        effects.append({"model": model, "budget": budget, "source": source,
                                        "mean": float(row["mean_improvement"]),
                                        "lower": float(row["ci_lower"]), "upper": float(row["ci_upper"])})
                        table_rows.append({
                            "model": model, "model_name": MODEL_LABELS[MODELS.index(model)],
                            "budget": budget, "source": source, "source_name": SOURCE_LABELS[SOURCES.index(source)],
                            "contrast": contrast, "contrast_name": (
                                "Matched real-only" if contrast == "real_only" else "Synthetic-only pipeline"),
                            "metric": metric, "metric_name": METRIC_LABELS[metric], "n_seeds": 5,
                            **{k: float(row[k]) for k in (
                                "mixed_mean", "mixed_sd", "comparator_mean", "comparator_sd",
                                "mean_improvement", "improvement_sd", "ci_lower", "ci_upper",
                            )},
                        })
            effects_by_metric[metric][contrast] = effects
    return FigureData(meta, hashes, absolute_by_metric, effects_by_metric, table_rows)


def _limits(values: list[float], bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = min(values), max(values)
    margin = max((high - low) * 0.08, 0.01)
    return max(bounds[0], low - margin), min(bounds[1], high + margin)


def absolute_figure(data: FigureData, plt: Any, metric: str = "roc_auc") -> Any:
    compact = metric == "roc_auc"
    figure, axes = plt.subplots(1 if compact else 2, 4 if compact else 2,
                               figsize=(7.0, 2.7) if compact else (6.8, 4.8),
                               sharex=True, sharey=True)
    absolute = data.absolute_by_metric[metric]
    limits = _limits([v for row in absolute for v in row["values"]],
                     (0, float("inf") if metric == "log_loss" else 1))
    for axis, model, label in zip(axes.flat, MODELS, MODEL_LABELS):
        for index, (name, color, marker, line) in enumerate(STYLES):
            condition, source = (("real_only", "none"), ("mixed", "source"), ("mixed", "kaggle"))[index]
            rows = [r for r in absolute if r["model"] == model
                    and r["condition"] == condition and r["source"] == source]
            axis.plot(BUDGETS, [r["mean"] for r in rows], label=name, color=color,
                      marker=marker, linestyle=line, markersize=5, linewidth=1.5, zorder=3)
            for row in rows:
                offsets = (index - 1) * 18 + np.linspace(-6, 6, 5)
                axis.scatter(row["budget"] + offsets, row["values"], color=color,
                             marker=marker, s=12, alpha=0.4, edgecolors="none", zorder=2)
        axis.set_title(label)
        axis.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        axis.set_xlim(200, 1050)
        axis.set_ylim(*limits)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    figure.supxlabel("Available real-label budget")
    label = METRIC_LABELS[metric]
    if metric in METRICS[2:]:
        label += " (lower is better)"
    figure.supylabel(f"NHANES test {label}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 0.995), fontsize=9.5)
    if compact:
        for axis in axes.flat:
            axis.title.set_fontsize(10)
            axis.tick_params(labelsize=9)
        figure.supxlabel("Available real-label budget", fontsize=10)
        figure.supylabel(f"NHANES test {label}", fontsize=10)
        figure.tight_layout(rect=(0.02, 0.05, 1, 0.88), w_pad=0.6)
    else:
        figure.tight_layout(rect=(0.03, 0.03, 1, 0.93))
    return figure


def effect_figure(data: FigureData, plt: Any, metric: str = "roc_auc",
                  contrast: str = "real_only") -> Any:
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    figure, axes = plt.subplots(1, 2, figsize=(6.8, 4.8), sharex=True, sharey=True)
    effects = data.effects_by_metric[metric][contrast]
    bound = float("inf") if metric == "log_loss" else 1
    limits = _limits([0.0, *[r[k] for r in effects for k in ("mean", "lower", "upper")]], (-bound, bound))
    labels = [f"{label if budget == BUDGETS[0] else ''}   {budget}"
              for label in MODEL_LABELS for budget in BUDGETS]
    for axis, source, title, style in zip(axes, SOURCES, SOURCE_LABELS, STYLES[1:]):
        _, color, marker, _ = style
        rows = [r for r in effects if r["source"] == source]
        for y, row in enumerate(rows):
            axis.hlines(y, row["lower"], row["upper"], color=color, linewidth=1.6, zorder=2)
            axis.vlines([row["lower"], row["upper"]], y - 0.09, y + 0.09,
                        color=color, linewidth=1, zorder=2)
            axis.scatter(row["mean"], y, color=color, marker=marker, s=30, zorder=3)
        axis.axvline(0, color="#444444", linewidth=1, linestyle="--")
        for boundary in (2.5, 5.5, 8.5):
            axis.axhline(boundary, color="#dddddd", linewidth=0.6)
        axis.set_title(title)
        axis.set_xlim(*limits)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.set_ylim(11.6, -0.6)
        axis.set_yticks(range(12), labels)
        axis.grid(axis="x", color="#eeeeee", linewidth=0.6)
    axes[0].set_ylabel("Model / available real-label budget")
    comparator = "real-only" if contrast == "real_only" else "synthetic-only"
    direction = f"mixed minus {comparator}" if metric in METRICS[:2] else f"{comparator} minus mixed"
    figure.supxlabel(f"Paired {METRIC_LABELS[metric]} improvement ({direction})")
    if contrast == "synthetic_only":
        figure.suptitle("Mixed versus synthetic-only pipeline contrasts", fontsize=12)
    figure.tight_layout(rect=(0, 0.04, 1, 0.93 if contrast == "synthetic_only" else 1))
    return figure


def figure_specs(include_supplementary: bool) -> list[tuple[str, str, str | None]]:
    specs = [(STEMS[0], "roc_auc", None), (STEMS[1], "roc_auc", "real_only")]
    if include_supplementary:
        for metric in METRICS[1:]:
            specs.extend([(f"{metric}_by_real_label_budget", metric, None),
                          (f"{metric}_incremental_synthetic_utility", metric, "real_only")])
        specs.extend((f"{metric}_mixed_vs_synthetic_only_pipeline_contrast", metric, "synthetic_only")
                     for metric in METRICS)
    return specs


def _latex_escape(label: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in label)


def _display_number(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        if value == 0:
            return f"{0:.{digits}f}"
        coefficient, exponent = f"{value:.3e}".split("e")
        return rf"{coefficient}\times 10^{{{int(exponent)}}}"
    return text


def latex_table(rows: list[dict[str, Any]], metric: str, contrast: str) -> str:
    title = "Mixed versus matched real-only" if contrast == "real_only" else (
        "Mixed versus synthetic-only pipeline contrasts")
    lines = [
        f"% {_latex_escape(METRIC_LABELS[metric])}: {title}. Requires booktabs.",
        "% Mean +/- SD is between-seed variability (sample SD, ddof=1), not a confidence interval.",
        "% Paired intervals are saved pointwise 95% participant-bootstrap percentile intervals.",
        "% Positive improvement: " + ("mixed minus comparator." if metric in METRICS[:2]
                                      else "comparator minus mixed."),
        r"\begin{tabular}{lrllll}",
        r"\toprule",
        r"Model & Budget & \shortstack{Mixed mean\\$\pm$ between-seed SD} & "
        r"\shortstack{Comparator mean\\$\pm$ between-seed SD} & "
        r"\shortstack{Paired improvement\\mean $\pm$ between-seed SD} & "
        r"\shortstack{Paired effect\\95\% interval} \\",
        r"\midrule",
    ]
    for source in SOURCES:
        source_rows = [r for r in rows if r["source"] == source]
        lines.append(r"\multicolumn{6}{l}{" + _latex_escape(source_rows[0]["source_name"])
                     + r" ($n=5$ paired seeds)} \\")
        for model in MODELS:
            for budget in BUDGETS:
                row = next(r for r in source_rows if r["model"] == model and r["budget"] == budget)
                label = _latex_escape(row["model_name"]) if budget == BUDGETS[0] else ""
                mixed = rf"${_display_number(row['mixed_mean'], 4)} \pm {_display_number(row['mixed_sd'], 4)}$"
                comparator = rf"${_display_number(row['comparator_mean'], 4)} \pm {_display_number(row['comparator_sd'], 4)}$"
                effect = rf"${_display_number(row['mean_improvement'], 6)} \pm {_display_number(row['improvement_sd'], 6)}$"
                interval = rf"$[{_display_number(row['ci_lower'], 6)},\,{_display_number(row['ci_upper'], 6)}]$"
                lines.append(f"{label} & {budget} & {mixed} & {comparator} & {effect} & {interval} " + r"\\")
        lines.append(r"\midrule" if source != SOURCES[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def export_tables(data: FigureData, output: Path) -> dict[str, dict[str, Any]]:
    filename = "results_table.csv"
    with (output / filename).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data.table_rows[0]))
        writer.writeheader()
        writer.writerows(data.table_rows)
    artifacts = {filename: {"rows": 192, "precision": "full round-trip float precision"}}
    for metric in METRICS:
        for contrast in CONTRASTS:
            rows = [r for r in data.table_rows if r["metric"] == metric and r["contrast"] == contrast]
            filename = f"table_{metric}_vs_{contrast}.tex"
            with (output / filename).open("x", encoding="utf-8") as handle:
                handle.write(latex_table(rows, metric, contrast))
            artifacts[filename] = {"rows": len(rows), "metric": metric, "contrast": contrast,
                                   "mean_sd_decimal_places": 4, "effect_interval_decimal_places": 6,
                                   "subprecision_nonzero_values": "scientific notation"}
    return artifacts


def figure_caption(metric: str, contrast: str | None) -> str:
    label = METRIC_LABELS[metric]
    budget_note = (
        "Available real-label budgets 250, 500 and 1,000 include fitting/context and reserved "
        "selection labels (200/50, 400/100 and 800/200). Mixed conditions contain 2,000 "
        "fitting/context rows, with 1,800, 1,600 and 1,200 synthetic rows respectively. "
        "Foundation models leave the reserved selection labels unused."
    )
    if contrast is None:
        direction = "Lower is better." if metric in METRICS[2:] else "Higher is better."
        text = (
            f"NHANES test {label} across available real-label budgets for CatBoost, FT-Transformer, "
            "TabPFN and TabICL. Conditions are real-only, mixed Original Synthetic, and mixed "
            "Playground S5E12. Lines connect arithmetic means across five paired seeds (42-46); "
            "small points show individual runs, not confidence intervals. No uncertainty bands "
            "are shown. The x-axis uses numeric budget spacing and all model panels share a "
            f"metric-specific y-axis range. {direction} {budget_note} Real-only runs appear once "
            "despite reuse across source comparisons; synthetic-only anchors are not shown. "
            "The analysis is unweighted and does not support national-population inference."
        )
    else:
        comparator = "matched real-only supervision" if contrast == "real_only" else (
            "source-matched synthetic-only anchors")
        definition = f"mixed minus {comparator}" if metric in METRICS[:2] else (
            f"{comparator} minus mixed")
        title = "Primary incremental synthetic utility" if contrast == "real_only" else (
            "Supporting mixed versus synthetic-only pipeline contrasts")
        text = (
            f"{title} in NHANES test {label}: {definition}. Positive values indicate improvement. "
            "Original Synthetic and Playground S5E12 panels show the four models and ascending "
            "real-label budgets on shared horizontal limits. Points average five within-seed "
            "metric differences (seeds 42-46); bars are saved pointwise 95% stratified "
            "participant-bootstrap percentile intervals, conditional on the five fitted models "
            "and observed cohort/class composition. These are not between-seed confidence "
            "intervals, full training-sample uncertainty or simultaneous intervals. The unweighted "
            "analysis ignores NHANES survey weights, strata and clusters and does not support "
            "national-population inference. Crossing zero does not establish equivalence. "
            f"A percentile interval need not contain its estimate. {budget_note}"
        )
        if contrast == "synthetic_only":
            text += (
                " These are pipeline contrasts, not isolated effects of adding real training rows: "
                "model-selection supervision can also differ. Each source/seed synthetic-only "
                "anchor is shared across budgets; repeated display is not additional independent runs."
            )
    if metric == "average_precision":
        text += " Average precision is not trapezoidal precision-recall area (PR-AUC)."
    return text


def artifact_index(include_supplementary: bool) -> str:
    lines = [
        "# Candidate A artifact index", "",
        "Stable descriptive names, not final manuscript figure numbers. Suggested roles are optional;",
        "the paper need not include every exported figure. Use PDF for manuscript inclusion and PNG for review.",
        "All multi-panel figures are intended for full-width placement, not a narrow single column.",
        "Representative review layout: US letter, 0.75-inch margins, 7-inch figure width;",
        "this is a review choice, not a course or manuscript requirement.", "",
        "| Figure | Suggested role | Files |", "|---|---|---|",
    ]
    for stem, metric, contrast in figure_specs(include_supplementary):
        if metric == "roc_auc" and contrast != "synthetic_only":
            role = "Main text: absolute performance context" if contrast is None else (
                "Main text: primary incremental synthetic utility")
        elif contrast == "synthetic_only":
            role = "Appendix: supporting pipeline contrast"
        else:
            role = "Appendix: secondary absolute performance" if contrast is None else (
                "Appendix: secondary primary-comparison effects")
        lines.append(f"| `{stem}` | {role} | [PDF]({stem}.pdf), [PNG]({stem}.png) |")
    if include_supplementary:
        lines.extend([
            "", "## Numerical tables", "",
            "[Full-precision results CSV](results_table.csv): all 192 metric/contrast cells;",
            "appendix/reproducibility numerical source, not a ranked leaderboard.", "",
            "| Fragment | Suggested role |", "|---|---|",
        ])
        for metric in METRICS:
            for contrast in CONTRASTS:
                filename = f"table_{metric}_vs_{contrast}.tex"
                role = "Optional main-text numerical companion" if (
                    metric == "roc_auc" and contrast == "real_only") else "Appendix numerical companion"
                lines.append(f"| [{filename}]({filename}) | {role} |")
        lines.append(
            "\nEach fragment has 24 rows. Mean +/- sample SD denotes between-seed variability (ddof=1); "
            "the paired-effect 95% interval is a separate quantity. Synthetic-only tables are pipeline contrasts."
        )
    lines.extend([
        "", "## Review and provenance", "",
        "[Standalone figure captions](captions.md), [manifest](figure_manifest.json), "
        "[completion status](figure_status.json).",
        "Caption blocks can be copied individually; retain their comparator and uncertainty definitions.",
        "LaTeX compilation and final manuscript-width approval remain pending when no toolchain is available.",
        "The reporting guide supplies a minimal review wrapper and local/Overleaf instructions.",
        "Generated reports and packages are Git-ignored local artifacts, not supplied by a fresh clone.",
    ])
    return "\n".join(lines) + "\n"


def supplementary_captions() -> str:
    lines = [
        "# Candidate A main and supplementary figures and tables", "",
        "## Shared interpretation and uncertainty limits", "",
        "Absolute figures show arithmetic means across five paired seeds and small individual run points.",
        "Seed points and sample SDs (ddof=1) describe between-seed variability, not confidence intervals.",
        "No SD, standard-error or confidence bands are added. All model panels share a metric-specific scale.",
        "The numeric budgets 250, 500, 1,000 include fitting/context and reserved selection labels:",
        "200/50, 400/100, 800/200. Mixed fitting/context sets contain 2,000 rows, so synthetic counts",
        "decline from 1,800 to 1,600 to 1,200. Foundation models leave reserved selection labels unused.",
        "Real-only runs appear once in absolute figures; synthetic-only anchors are excluded from them.", "",
        "Effects average five paired seed-level metric differences. Positive always indicates improvement.",
        "Saved intervals are pointwise 95% stratified participant-bootstrap percentile intervals conditional",
        "on the five fitted models and observed cohort/class composition. They are not between-seed",
        "confidence intervals, full training-sample uncertainty or simultaneous intervals. The unweighted",
        "analysis ignores NHANES survey design and does not support national-population inference.",
        "Crossing zero does not establish equivalence. Percentile intervals need not contain the estimate.", "",
        "Mixed versus synthetic-only comparisons are pipeline contrasts, not isolated effects of adding",
        "real training rows: model-selection supervision can also differ. A source-matched synthetic-only",
        "anchor is shared across budgets; repeated display does not create additional independent runs.", "",
    ]
    for stem, metric, contrast in figure_specs(True):
        lines.extend([f"## `{stem}`", ""])
        lines.append(figure_caption(metric, contrast))
        lines.append("")
    lines.extend([
        "## Exportable tables", "",
        "`results_table.csv` retains full numerical precision for all 192 metric/contrast cells.",
        "All `*_sd` columns are sample between-seed SDs (ddof=1). Paired intervals are separate from SD.",
        "Eight metric/contrast `.tex` fragments require `\\usepackage{booktabs}` and use standard",
        "`tabular` and `\\shortstack` commands. Include each in its own table/appendix float.",
        "Review at the actual document width with `\\small` and reduced `\\tabcolsep` if needed;",
        "do not force wide tables to fit by shrinking them into unreadable text. Add captions explaining the above",
        "uncertainty and pipeline limits. Means/SDs use four decimals; paired effects, paired SDs and",
        "intervals use six. Nonzero values that would round to zero use scientific notation;",
        "rounding must not turn a small negative effect into `-0.000`. No stars, rankings or best highlighting.", "",
        "## Validation scope", "",
        "The saved report is not regenerated. All four metrics/both contrasts are reconciled with",
        "per-run means, sample SDs and signed paired effects using absolute tolerance 1e-12, relative",
        "tolerance zero. Predictions, model artifacts and bootstrap replicates are not newly validated.",
    ])
    return "\n".join(lines) + "\n"


def generate(report_dir: Path, output_dir: Path, *, include_supplementary: bool = False) -> Path:
    report_dir, output = report_dir.expanduser().resolve(), output_dir.expanduser().resolve()
    if output == report_dir or output.is_relative_to(report_dir) or report_dir.is_relative_to(output):
        raise ValueError("Figure output must not overlap the input report directory")
    data = load_report(report_dir)
    roots = [RESULTS_DIR / "adaptation/x01_v1/research/runs",
             report_dir.parent.parent / "research/runs"]
    if isinstance(data.metadata.get("run_root"), str):
        roots.append(Path(data.metadata["run_root"]))
    for root in roots:
        root = root.resolve()
        if output == root or output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError("Figure output must be separate from the canonical research run collection")
    if output.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Figure output already exists: {output}")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    generated = []
    table_artifacts = {}
    specs = figure_specs(include_supplementary)
    settings: dict[str, Any] = {
        "backend": "Agg", "png_dpi": 300, "font_family": "DejaVu Sans", "font_size": 11,
        "absolute_budget_axis": "numeric", "seed_offsets": "condition +/-18; seed -6,-3,0,3,6",
        "absolute_bands": False, "interval_rendering": "direct endpoints, independently of point",
        "styles": [dict(zip(("label", "color", "marker", "linestyle"), style)) for style in STYLES],
    }
    try:
        with plt.rc_context({"font.family": settings["font_family"], "font.size": 11,
                             "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
            for stem, metric, contrast in specs:
                figure = (absolute_figure(data, plt, metric) if contrast is None
                          else effect_figure(data, plt, metric, contrast))
                try:
                    settings[stem] = {"figsize_inches": list(figure.get_size_inches()),
                                      "x_limits": list(figure.axes[0].get_xlim()),
                                      "y_limits": list(figure.axes[0].get_ylim())}
                    for suffix in ("pdf", "png"):
                        filename = f"{stem}.{suffix}"
                        figure.savefig(output / filename, dpi=300, bbox_inches="tight")
                        if not (output / filename).stat().st_size:
                            raise ValueError(f"Generated empty figure: {filename}")
                        generated.append(filename)
                finally:
                    plt.close(figure)
        if include_supplementary:
            table_artifacts = export_tables(data, output)
        (output / "captions.md").write_text(
            supplementary_captions() if include_supplementary else CAPTIONS, encoding="utf-8")
        (output / "artifact_index.md").write_text(artifact_index(include_supplementary), encoding="utf-8")
        filenames = [*generated, *table_artifacts, "captions.md", "artifact_index.md"]
        if any(not (output / name).is_file() or not (output / name).stat().st_size for name in filenames):
            raise ValueError("Package contains a missing or empty artifact; completion refused")
        current = {name: hashlib.sha256((report_dir / name).read_bytes()).hexdigest() for name in INPUT_FILES}
        if current != data.input_sha256:
            raise ValueError("Source report changed during figure generation; completion refused")
        _write_json(output / "figure_manifest.json", {
            "schema_version": ("candidate_a_figures_tables_v3" if include_supplementary
                               else "candidate_a_main_roc_auc_figures_v1"),
            "report_dir": str(report_dir), "output_dir": str(output), "input_sha256": data.input_sha256,
            "report_identifiers": {k: data.metadata[k] for k in (
                "schema_version", "code_revision", "manifest_sha256", "matrix_sha256", "freeze_sha256",
                "manifest_metadata_sha256", "reporting_code_sha256", "run_root", "manifest_dir", "freeze_path",
            ) if k in data.metadata},
            "figure_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "software": {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "ordering": {"models": list(MODELS), "model_labels": list(MODEL_LABELS),
                         "sources": list(SOURCES), "source_labels": list(SOURCE_LABELS),
                         "budgets": list(BUDGETS), "seeds": list(SEEDS),
                         "metrics": list(METRICS), "contrasts": list(CONTRASTS)},
            **({} if include_supplementary else {
                "metric": "NHANES test ROC-AUC", "contrast": "mixed minus matched real_only",
            }),
            "primary_metric": {"id": "roc_auc", "label": "ROC-AUC", "evaluation": "NHANES test"},
            "primary_comparison": {
                "contrast": "real_only", "label": "mixed versus matched real-only supervision",
                "role": "primary", "pairing": "five root seeds (42-46)",
            },
            "package_scope": {
                "metrics": list(METRICS) if include_supplementary else ["roc_auc"],
                "contrasts": list(CONTRASTS) if include_supplementary else ["real_only"],
                "evaluation": "NHANES test", "figure_count": len(specs),
                "table_rows": 192 if include_supplementary else 0,
                "comparison_roles": {"real_only": "primary", **(
                    {"synthetic_only": "supporting pipeline contrast"} if include_supplementary else {})},
            },
            "interval": data.metadata["bootstrap"]["interval"],
            "reconciliation": {"absolute_tolerance": CSV_ATOL, "relative_tolerance": 0,
                               "primary_cells": 24, "total_comparison_cells": 48, "metric_summary_rows": 192,
                               "absolute_means": 144, "sample_sd_ddof": 1,
                               "unique_run_count": 220, "unique_anchor_count": 40},
            "absolute_data": data.absolute, "effect_data": data.effects,
            "absolute_data_by_metric": data.absolute_by_metric,
            "effect_data_by_metric": data.effects_by_metric,
            "effect_definitions": {metric: ("mixed minus comparator" if metric in METRICS[:2]
                                           else "comparator minus mixed") for metric in METRICS},
            "figure_specs": [{"stem": stem, "metric": metric, "contrast": contrast}
                             for stem, metric, contrast in specs],
            "table_artifacts": table_artifacts,
            "generated_filenames": [*filenames, "figure_manifest.json", "figure_status.json"],
            "plotting_settings": settings,
        })
    except Exception as exc:
        _write_json(output / "figure_status.json", {"status": "failed", "error": str(exc)})
        raise
    _write_json(output / "figure_status.json", {"status": "completed"})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-supplementary", action="store_true",
                        help="Export all 12 figures and the 192-row CSV/eight LaTeX tables")
    args = parser.parse_args()
    print(generate(args.report_dir, args.output_dir, include_supplementary=args.include_supplementary))


if __name__ == "__main__":
    main()
