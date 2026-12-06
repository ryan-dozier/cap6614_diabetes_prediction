from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.reporting import adaptation_figures as figures


class AdaptationFigureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.report = self.root / "reports/artificial"
        self.report.mkdir(parents=True)
        self.output = self.root / "figures/main"
        metadata = {
            "schema_version": "x02_adaptation_report_v1", "status": "completed",
            "approved_run_count": 220, "completed_run_count": 220,
            "complete_comparisons": 48, "incomplete_comparisons": 0,
            "bootstrap": {"seed": 20261112, "replicates": 2000, "rng": "numpy.default_rng",
                          "class_counts": {"0": 545, "1": 101},
                          "interval": "pointwise 95% percentile, linear interpolation"},
            "metrics": {"primary": "roc_auc", "secondary": list(figures.METRICS[1:])},
            "code_revision": {"commit": "artificial-deployment"},
            "run_root": str(self.root / "research/runs"),
        }
        (self.report / "report_metadata.json").write_text(json.dumps(metadata))
        (self.report / "report_status.json").write_text('{"status": "completed"}')
        runs = []
        values = {}
        for model_index, model in enumerate(figures.MODELS):
            for seed in figures.SEEDS:
                for budget in (0, *figures.BUDGETS):
                    conditions = (("synthetic_only", "source"), ("synthetic_only", "kaggle")) if budget == 0 else (
                        ("real_only", "none"), ("mixed", "source"), ("mixed", "kaggle"))
                    for condition, source in conditions:
                        value = 0.72 + model_index * 0.01 + budget * 0.00008 + (seed - 42) * 0.002
                        value -= {"none": 0, "source": 0.04, "kaggle": 0.02}[source]
                        key = (model, condition, source, budget, seed)
                        value += (seed - 44) * {"real_only": 0, "mixed": 0.001,
                                               "synthetic_only": 0.002}[condition]
                        metrics = {"roc_auc": value, "average_precision": value * 0.5 + 0.03,
                                   "brier_score": 0.4 - value * 0.3, "log_loss": 5 - value * 4}
                        values[key] = metrics
                        synthetic = 0 if condition == "real_only" else 2000 - budget * 4 // 5
                        row = dict.fromkeys(figures.CSV_COLUMNS["run_metrics.csv"], 0)
                        row.update(dict(zip(figures.RUN_KEY, key)))
                        row.update(run_id=f"{model}_{condition}_{source}_B{budget}_S{synthetic}_seed{seed}",
                                   **metrics, calibration_bins_json="[]")
                        runs.append(row)
        comparisons, summary = [], []
        for model in figures.MODELS:
            for budget in figures.BUDGETS:
                for source in figures.SOURCES:
                    for contrast in ("real_only", "synthetic_only"):
                        cell = dict(zip(figures.CELL_KEY, (model, budget, source, contrast)))
                        comparisons.append({**cell, "status": "complete", "expected_seeds": "42,43,44,45,46",
                                            "available_seeds": "42,43,44,45,46", "missing_run_ids": ""})
                        other_source = "none" if contrast == "real_only" else source
                        other_budget = budget if contrast == "real_only" else 0
                        for metric in figures.METRICS:
                            mixed = np.array([values[(model, "mixed", source, budget, seed)][metric]
                                              for seed in figures.SEEDS])
                            real = np.array([values[(model, contrast, other_source, other_budget, seed)][metric]
                                             for seed in figures.SEEDS])
                            direction = 1 if metric in figures.METRICS[:2] else -1
                            differences = direction * (mixed - real)
                            mean = sum(differences) / 5
                            summary.append({
                                **cell, "metric": metric, "n_seeds": 5, "mixed_mean": sum(mixed) / 5,
                                "mixed_sd": mixed.std(ddof=1), "comparator_mean": sum(real) / 5,
                                "comparator_sd": real.std(ddof=1),
                                "mean_improvement": mean, "improvement_sd": differences.std(ddof=1),
                                "ci_lower": mean - 0.015, "ci_upper": mean + 0.012,
                            })
        for name, rows in zip(figures.CSV_COLUMNS, (runs, comparisons, summary)):
            with (self.report / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=figures.CSV_COLUMNS[name])
                writer.writeheader()
                writer.writerows(rows)

    def hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.report.iterdir()}

    def mutate(self, name, transform):
        path = self.report / name
        frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
        transform(frame).to_csv(path, index=False)

    def reject(self, message):
        with self.assertRaisesRegex(ValueError, message):
            figures.generate(self.report, self.output)
        self.assertFalse(self.output.exists(), "Invalid input must not create output")

    def test_complete_report_outputs_mapping_and_preservation(self):
        before = self.hashes()
        data = figures.load_report(self.report)
        self.assertEqual(len(data.absolute), 36)
        self.assertEqual(len(data.effects), 24)
        self.assertEqual(sum(len(r["values"]) for r in data.absolute if r["condition"] == "real_only"), 60)
        first = data.absolute[0]
        self.assertEqual((first["model"], first["budget"], first["source"]), ("catboost", 250, "none"))
        self.assertAlmostEqual(first["mean"], (0.74 + 0.742 + 0.744 + 0.746 + 0.748) / 5)
        self.assertAlmostEqual(data.effects[0]["mean"], -0.04)
        figures.generate(self.report, self.output)
        for stem in figures.STEMS:
            pdf = (self.output / f"{stem}.pdf").read_bytes()
            png = (self.output / f"{stem}.png").read_bytes()
            self.assertTrue(pdf.startswith(b"%PDF"))
            self.assertTrue(png.startswith(b"\x89PNG"))
            self.assertGreater(len(pdf), 1000)
            self.assertGreater(len(png), 1000)
        from PIL import Image
        with Image.open(self.output / f"{figures.STEMS[0]}.png") as image:
            self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
        manifest = json.loads((self.output / "figure_manifest.json").read_text())
        self.assertEqual(manifest["input_sha256"], before)
        self.assertEqual(manifest["report_identifiers"]["code_revision"]["commit"], "artificial-deployment")
        self.assertEqual(manifest["ordering"]["models"], list(figures.MODELS))
        self.assertEqual(manifest["metric"], "NHANES test ROC-AUC")
        self.assertEqual(manifest["contrast"], "mixed minus matched real_only")
        self.assertEqual(manifest["package_scope"]["metrics"], ["roc_auc"])
        self.assertEqual(manifest["package_scope"]["contrasts"], ["real_only"])
        self.assertEqual(manifest["package_scope"]["figure_count"], 2)
        self.assertEqual(manifest["absolute_data"], data.absolute)
        self.assertEqual(manifest["effect_data"], data.effects)
        self.assertEqual(manifest["reconciliation"]["primary_cells"], 24)
        self.assertIn("figure_code_sha256", manifest)
        self.assertIn("matplotlib", manifest["software"])
        self.assertEqual(set(manifest["generated_filenames"]), {p.name for p in self.output.iterdir()})
        self.assertEqual(json.loads((self.output / "figure_status.json").read_text()), {"status": "completed"})
        self.assertIn("not between-seed", (self.output / "captions.md").read_text())
        self.assertEqual(self.hashes(), before)

    def test_missing_seed_or_comparison(self):
        for name in ("run_metrics.csv", "comparisons.csv", "summary.csv"):
            with self.subTest(name=name):
                original = (self.report / name).read_bytes()
                self.mutate(name, lambda f: f.iloc[1:])
                self.reject("missing.*grid/seed keys")
                (self.report / name).write_bytes(original)

    def test_duplicate_keys(self):
        for name in figures.CSV_COLUMNS:
            with self.subTest(name=name):
                original = (self.report / name).read_bytes()
                self.mutate(name, lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True))
                self.reject("unique|duplicate keys")
                (self.report / name).write_bytes(original)

    def test_reconcile_every_reported_primary_mean_and_effect(self):
        for column in ("mixed_mean", "comparator_mean", "mean_improvement"):
            with self.subTest(column=column):
                original = (self.report / "summary.csv").read_bytes()
                self.mutate("summary.csv", lambda f: f.assign(**{
                    column: f[column].where(f.index != 0, f[column] + 0.001)}))
                self.reject(f"{column} fails.*reconciliation")
                (self.report / "summary.csv").write_bytes(original)

    def test_numeric_bounds_and_interval_order(self):
        for name, column, value, message in (
            ("run_metrics.csv", "roc_auc", np.nan, "finite"),
            ("run_metrics.csv", "roc_auc", np.inf, "finite"),
            ("run_metrics.csv", "roc_auc", 1.1, "within"),
            ("summary.csv", "mean_improvement", np.inf, "finite"),
            ("summary.csv", "ci_lower", -1.1, "within"),
            ("summary.csv", "ci_lower", 0.5, "reversed"),
        ):
            with self.subTest(column=column, value=value):
                original = (self.report / name).read_bytes()
                def change(frame):
                    frame.loc[0, column] = value
                    return frame
                self.mutate(name, change)
                self.reject(message)
                (self.report / name).write_bytes(original)

    def test_percentile_interval_can_exclude_point_and_shared_plot_contract(self):
        def change(frame):
            frame.loc[0, ["ci_lower", "ci_upper"]] = [-0.09, -0.07]
            return frame
        self.mutate("summary.csv", change)
        data = figures.load_report(self.report)
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        absolute = figures.absolute_figure(data, plt)
        effect = figures.effect_figure(data, plt)
        self.addCleanup(plt.close, absolute)
        self.addCleanup(plt.close, effect)
        for axis in absolute.axes:
            self.assertEqual(list(axis.lines[0].get_xdata()), [250, 500, 1000])
            self.assertEqual(axis.get_ylim(), absolute.axes[0].get_ylim())
            self.assertEqual(len(axis.collections), 9)
        first_interval = effect.axes[0].collections[0].get_segments()[0]
        np.testing.assert_allclose(first_interval[:, 0], [-0.09, -0.07])
        self.assertGreater(data.effects[0]["mean"], first_interval[1, 0])
        self.assertEqual(effect.axes[0].get_xlim(), effect.axes[1].get_xlim())
        effect.savefig(self.root / "excluded_point.png")

    def test_incomplete_or_incompatible_report(self):
        for name, key, value, message in (
            ("report_status.json", "status", "failed", "report must be completed"),
            ("report_metadata.json", "status", "running", "metadata must be completed"),
            ("report_metadata.json", "schema_version", "future_v99", "schema_version"),
            ("report_metadata.json", "completed_run_count", 219, "completed_run_count"),
        ):
            with self.subTest(name=name, key=key):
                original = (self.report / name).read_bytes()
                meta = json.loads(original)
                meta[key] = value
                (self.report / name).write_text(json.dumps(meta))
                self.reject(message)
                (self.report / name).write_bytes(original)
        self.mutate("comparisons.csv", lambda f: f.assign(status="incomplete"))
        self.reject("every comparison must be complete")

    def test_schema_and_unexpected_seed_or_identity(self):
        for name, transform, message in (
            ("run_metrics.csv", lambda f: f.rename(columns={"roc_auc": "auc"}), "unsupported columns"),
            ("run_metrics.csv", lambda f: f.assign(seed=47), "duplicate keys|grid/seed keys"),
            ("run_metrics.csv", lambda f: f.assign(run_id=f["run_id"] + "_wrong"), "differs from identity"),
            ("summary.csv", lambda f: f.assign(n_seeds=4), "five seeds"),
        ):
            with self.subTest(name=name, message=message):
                original = (self.report / name).read_bytes()
                self.mutate(name, transform)
                self.reject(message)
                (self.report / name).write_bytes(original)

    def test_existing_output_and_overlap_refused(self):
        self.output.mkdir(parents=True)
        marker = self.output / "preserve"
        marker.write_text("untouched")
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            figures.generate(self.report, self.output)
        self.assertEqual(marker.read_text(), "untouched")
        for path in (self.report, self.report / "figures", self.report.parent,
                     self.root / "research/runs/figure", self.root / "research"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "overlap|canonical"):
                figures.generate(self.report, path)
        link = self.root / "report_alias"
        link.symlink_to(self.report, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "overlap"):
            figures.generate(self.report, link / "figures")

    def test_failure_does_not_mark_completion(self):
        with patch.object(figures, "effect_figure", side_effect=RuntimeError("artificial plotting failure")):
            with self.assertRaisesRegex(RuntimeError, "artificial plotting failure"):
                figures.generate(self.report, self.output)
        status = json.loads((self.output / "figure_status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertFalse((self.output / "figure_manifest.json").exists())

    def test_serialization_tolerance(self):
        self.mutate("summary.csv", lambda f: f.assign(mixed_mean=f["mixed_mean"] + 1e-13))
        self.assertEqual(len(figures.load_report(self.report).effects), 24)

    def test_cli_does_not_import_models_or_load_outcomes(self):
        script = """
import builtins
import sys
from pathlib import Path
original_import = builtins.__import__
forbidden = ('torch', 'catboost', 'tabpfn', 'tabicl', 'sklearn',
             'src.data', 'src.reporting.adaptation', 'src.experiments.adaptation_runner')
def guarded_import(name, *args, **kwargs):
    if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden):
        raise AssertionError('Forbidden model/outcome dependency: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from src.reporting import adaptation_figures
original_read = Path.read_bytes
def guarded_read(path):
    if path.parent == Path(sys.argv[1]) and path.name not in adaptation_figures.INPUT_FILES:
        raise AssertionError('Forbidden report outcome artifact: ' + str(path))
    return original_read(path)
Path.read_bytes = guarded_read
sys.argv = ['adaptation_figures', '--report-dir', sys.argv[1], '--output-dir', sys.argv[2]]
adaptation_figures.main()
"""
        result = subprocess.run([sys.executable, "-c", script, str(self.report), str(self.output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.output), result.stdout)

    def test_full_package_tables_agree_with_all_plotted_metrics(self):
        before = self.hashes()
        data = figures.load_report(self.report)
        figures.generate(self.report, self.output, include_supplementary=True)
        manifest = json.loads((self.output / "figure_manifest.json").read_text())
        table = pd.read_csv(self.output / "results_table.csv", float_precision="round_trip")
        self.assertEqual(len(table), 192)
        self.assertFalse(table.duplicated([*figures.CELL_KEY, "metric"]).any())
        saved = pd.read_csv(self.report / "summary.csv", float_precision="round_trip")
        merged = table.merge(saved, on=[*figures.CELL_KEY, "metric"], validate="one_to_one",
                             suffixes=("_table", "_saved"))
        for column in ("mixed_mean", "mixed_sd", "comparator_mean", "comparator_sd",
                       "mean_improvement", "improvement_sd", "ci_lower", "ci_upper"):
            np.testing.assert_array_equal(merged[f"{column}_table"], merged[f"{column}_saved"])
        self.assertEqual(len(manifest["figure_specs"]), 12)
        self.assertEqual(manifest["schema_version"], "candidate_a_figures_tables_v3")
        self.assertNotIn("metric", manifest)
        self.assertNotIn("contrast", manifest)
        self.assertEqual(manifest["primary_metric"]["id"], "roc_auc")
        self.assertEqual(manifest["primary_comparison"]["contrast"], "real_only")
        scope = manifest["package_scope"]
        self.assertEqual(set(scope["metrics"]), set(table.metric))
        self.assertEqual(set(scope["contrasts"]), set(table.contrast))
        self.assertEqual(scope["figure_count"], len(manifest["figure_specs"]))
        self.assertEqual(scope["table_rows"], len(table))
        self.assertEqual(scope["comparison_roles"]["synthetic_only"], "supporting pipeline contrast")
        self.assertEqual(set(scope["metrics"]), {spec["metric"] for spec in manifest["figure_specs"]})
        self.assertEqual(set(scope["contrasts"]),
                         {spec["contrast"] for spec in manifest["figure_specs"] if spec["contrast"]})
        self.assertEqual(manifest["effect_definitions"]["brier_score"], "comparator minus mixed")
        index = (self.output / "artifact_index.md").read_text()
        for spec in manifest["figure_specs"]:
            self.assertIn(f"({spec['stem']}.pdf)", index)
            self.assertIn(f"({spec['stem']}.png)", index)
        for filename in manifest["table_artifacts"]:
            self.assertIn(f"({filename})", index)
        self.assertEqual(len(list(self.output.glob("*.pdf"))), 12)
        self.assertEqual(len(list(self.output.glob("*.png"))), 12)
        self.assertEqual(len(list(self.output.glob("*.tex"))), 8)
        for metric in figures.METRICS:
            self.assertEqual(manifest["absolute_data_by_metric"][metric], data.absolute_by_metric[metric])
            for contrast in figures.CONTRASTS:
                plotted = data.effects_by_metric[metric][contrast]
                self.assertEqual(len(plotted), 24)
                for effect in plotted:
                    selected = table[(table.metric == metric) & (table.contrast == contrast)
                                     & (table.model == effect["model"]) & (table.source == effect["source"])
                                     & (table.budget == effect["budget"])].iloc[0]
                    self.assertEqual(selected.mean_improvement, effect["mean"])
                    self.assertEqual(selected.ci_lower, effect["lower"])
                    self.assertEqual(selected.ci_upper, effect["upper"])
                tex = (self.output / f"table_{metric}_vs_{contrast}.tex").read_text()
                self.assertIn(r"\toprule", tex)
                self.assertIn(r"\bottomrule", tex)
                self.assertIn("between-seed", tex)
                self.assertEqual(sum(" & " in line and line.endswith(r"\\")
                                     for line in tex.splitlines()), 25)  # Header and 24 rows.
        self.assertEqual(set(manifest["generated_filenames"]), {p.name for p in self.output.iterdir()})
        self.assertEqual(len(manifest["table_artifacts"]), 9)
        self.assertEqual(self.hashes(), before)
        self.assertEqual(json.loads((self.output / "figure_status.json").read_text())["status"], "completed")

    def test_loss_signs_and_shared_anchor_accounting(self):
        data = figures.load_report(self.report)
        for metric in figures.METRICS:
            primary = data.effects_by_metric[metric]["real_only"][0]
            pipeline = data.effects_by_metric[metric]["synthetic_only"][0]
            self.assertLess(primary["mean"], 0)
            self.assertGreater(pipeline["mean"], 0)
        self.assertAlmostEqual(data.effects_by_metric["brier_score"]["real_only"][0]["mean"], -0.012)
        self.assertAlmostEqual(data.effects_by_metric["log_loss"]["real_only"][0]["mean"], -0.16)
        for metric in figures.METRICS:
            rows = [r for r in data.table_rows if r["metric"] == metric and r["contrast"] == "synthetic_only"]
            for model in figures.MODELS:
                for source in figures.SOURCES:
                    shared = [r for r in rows if r["model"] == model and r["source"] == source]
                    self.assertEqual(len(shared), 3)
                    self.assertEqual(len({r["comparator_mean"] for r in shared}), 1)
                    self.assertEqual(len({r["comparator_sd"] for r in shared}), 1)
        runs = pd.read_csv(self.report / "run_metrics.csv")
        self.assertEqual(len(runs[runs.condition == "synthetic_only"]), 40)

    def test_individual_captions_define_science_without_shared_notes(self):
        for metric in figures.METRICS:
            for contrast in (None, *figures.CONTRASTS):
                with self.subTest(metric=metric, contrast=contrast):
                    caption = figures.figure_caption(metric, contrast)
                    self.assertIn(figures.METRIC_LABELS[metric], caption)
                    self.assertIn("200/50, 400/100 and 800/200", caption)
                    self.assertIn("reserved selection labels unused", caption)
                    self.assertIn("2,000", caption)
                    if contrast is None:
                        self.assertIn("arithmetic means across five paired seeds", caption)
                        self.assertIn("individual runs, not confidence intervals", caption)
                        self.assertIn("real-only, mixed Original Synthetic", caption)
                        if metric in ("brier_score", "log_loss"):
                            self.assertIn("Lower is better", caption)
                    else:
                        comparator = ("matched real-only supervision" if contrast == "real_only"
                                      else "source-matched synthetic-only anchors")
                        definition = (f"mixed minus {comparator}" if metric in figures.METRICS[:2]
                                      else f"{comparator} minus mixed")
                        self.assertIn(definition, caption)
                        self.assertIn("Positive values indicate improvement", caption)
                        self.assertIn("pointwise 95% stratified participant-bootstrap percentile", caption)
                        self.assertIn("conditional on the five fitted models", caption)
                        self.assertIn("full training-sample uncertainty or simultaneous", caption)
                        self.assertIn("unweighted", caption)
                        self.assertIn("national-population inference", caption)
                        self.assertIn("Crossing zero does not establish equivalence", caption)
                        if contrast == "synthetic_only":
                            self.assertIn("model-selection supervision can also differ", caption)
                            self.assertIn("not additional independent runs", caption)
                    if metric == "average_precision":
                        self.assertIn("not trapezoidal precision-recall area", caption)

    def test_missing_or_empty_table_artifact_prevents_completion(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                output = self.root / f"invalid_table_{empty}"

                def broken_export(data, directory):
                    if empty:
                        (directory / "results_table.csv").touch()
                    return {"results_table.csv": {"rows": 192}}

                with patch.object(figures, "figure_specs", return_value=[]), \
                     patch.object(figures, "export_tables", side_effect=broken_export):
                    with self.assertRaisesRegex(ValueError, "missing or empty artifact"):
                        figures.generate(self.report, output, include_supplementary=True)
                self.assertEqual(json.loads((output / "figure_status.json").read_text())["status"], "failed")
                self.assertFalse((output / "figure_manifest.json").exists())

    def test_all_metric_statistics_and_directions_are_reconciled(self):
        original = (self.report / "summary.csv").read_bytes()
        for metric in figures.METRICS:
            for contrast in figures.CONTRASTS:
                for column in ("mixed_mean", "mixed_sd", "comparator_mean", "comparator_sd",
                               "mean_improvement", "improvement_sd"):
                    with self.subTest(metric=metric, contrast=contrast, column=column):
                        def change(frame):
                            mask = (frame.metric == metric) & (frame.contrast == contrast)
                            index = frame[mask].index[0]
                            frame.loc[index, column] += 0.001
                            return frame
                        self.mutate("summary.csv", change)
                        self.reject(f"{metric} {column} fails.*reconciliation")
                        (self.report / "summary.csv").write_bytes(original)
        for metric in ("brier_score", "log_loss"):
            def reverse(frame):
                mask = frame.metric == metric
                frame.loc[mask, "mean_improvement"] *= -1
                return frame
            self.mutate("summary.csv", reverse)
            self.reject(f"{metric} mean_improvement fails")
            (self.report / "summary.csv").write_bytes(original)

    def test_wrong_seed_pairing_rejected_even_with_same_condition_means_and_sds(self):
        def change(frame):
            mask = (frame.model == "catboost") & (frame.condition == "mixed") & (
                frame.source == "source") & (frame.budget == 250)
            for metric in figures.METRICS:
                frame.loc[mask, metric] = frame.loc[mask, metric].to_numpy()[::-1]
            return frame
        self.mutate("run_metrics.csv", change)
        self.reject("roc_auc improvement_sd fails.*reconciliation")

    def test_log_loss_above_one_and_effects_outside_unit_range_are_valid(self):
        self.mutate("run_metrics.csv", lambda f: f.assign(log_loss=f.log_loss * 10))
        def scale(frame):
            mask = frame.metric == "log_loss"
            columns = ["mixed_mean", "mixed_sd", "comparator_mean", "comparator_sd",
                       "mean_improvement", "improvement_sd", "ci_lower", "ci_upper"]
            frame.loc[mask, columns] *= 10
            return frame
        self.mutate("summary.csv", scale)
        data = figures.load_report(self.report)
        self.assertTrue(all(v > 1 for row in data.absolute_by_metric["log_loss"] for v in row["values"]))
        self.assertTrue(any(abs(row["mean"]) > 1 for contrast in figures.CONTRASTS
                            for row in data.effects_by_metric["log_loss"][contrast]))
        import matplotlib.pyplot as plt
        absolute = figures.absolute_figure(data, plt, "log_loss")
        effect = figures.effect_figure(data, plt, "log_loss", "synthetic_only")
        self.addCleanup(plt.close, absolute)
        self.addCleanup(plt.close, effect)
        self.assertGreater(absolute.axes[0].get_ylim()[1], 1)
        self.assertGreater(effect.axes[0].get_xlim()[1], 1)
        self.assertIn("lower is better", absolute._supylabel.get_text())
        self.assertIn("synthetic-only minus mixed", effect._supxlabel.get_text())

    def test_all_metric_bounds_finite_sds_and_intervals(self):
        originals = {name: (self.report / name).read_bytes() for name in figures.CSV_COLUMNS}
        for metric in figures.METRICS:
            with self.subTest(metric=metric):
                def nonfinite(frame):
                    frame.loc[0, metric] = np.inf
                    return frame
                self.mutate("run_metrics.csv", nonfinite)
                self.reject(f"{metric} must be finite")
                (self.report / "run_metrics.csv").write_bytes(originals["run_metrics.csv"])
                for column, value, message in (
                    ("mixed_sd", -0.01, "mixed_sd must be finite"),
                    ("comparator_sd", np.inf, "comparator_sd must be finite"),
                    ("improvement_sd", -0.01, "improvement_sd must be finite"),
                    ("ci_lower", np.inf, "ci_lower must be finite"),
                    ("ci_lower", 0.9, "reversed"),
                ):
                    def change(frame):
                        frame.loc[frame[frame.metric == metric].index[0], column] = value
                        return frame
                    self.mutate("summary.csv", change)
                    self.reject(message)
                    (self.report / "summary.csv").write_bytes(originals["summary.csv"])
        self.mutate("run_metrics.csv", lambda f: f.assign(log_loss=-0.1))
        self.reject("log_loss must be finite")

    def test_latex_escaping_and_tiny_effect_formatting(self):
        data = figures.load_report(self.report)
        rows = [dict(r) for r in data.table_rows if r["metric"] == "roc_auc" and r["contrast"] == "real_only"]
        rows[0].update(model_name=r"A&B_%${x}#\~^", source_name="Original & Synthetic",
                       mean_improvement=-2.5e-8, ci_lower=-5e-8, ci_upper=3e-8)
        text = figures.latex_table(rows, "roc_auc", "real_only")
        self.assertIn(r"A\&B\_\%\$\{x\}\#\textbackslash{}\textasciitilde{}\textasciicircum{}", text)
        self.assertIn(r"Original \& Synthetic", text)
        self.assertIn(r"-2.500\times 10^{-8}", text)
        self.assertNotEqual(figures._display_number(-2.5e-8, 6), "-0.000000")
        self.assertEqual(figures._display_number(-0.0, 6), "0.000000")
        self.assertIn("mean", text)
        self.assertIn("95\\% interval", text)

    def test_table_failure_and_changed_inputs_refuse_completion(self):
        with patch.object(figures, "export_tables", side_effect=OSError("artificial table write failure")):
            with self.assertRaisesRegex(OSError, "table write failure"):
                figures.generate(self.report, self.output, include_supplementary=True)
        self.assertEqual(json.loads((self.output / "figure_status.json").read_text())["status"], "failed")
        self.assertFalse((self.output / "figure_manifest.json").exists())
        other = self.root / "figures/changed"
        original_builder = figures.effect_figure
        def change_during_render(*args, **kwargs):
            result = original_builder(*args, **kwargs)
            path = self.report / "report_status.json"
            path.write_text(path.read_text() + "\n")
            return result
        with patch.object(figures, "effect_figure", side_effect=change_during_render):
            with self.assertRaisesRegex(ValueError, "Source report changed"):
                figures.generate(self.report, other)
        self.assertEqual(json.loads((other / "figure_status.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
