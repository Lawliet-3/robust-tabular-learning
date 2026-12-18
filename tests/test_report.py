import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from robust_tabular.report import create_markdown_report, create_plots


class ReportTests(unittest.TestCase):
    def test_report_and_plots_are_generated(self):
        rows = []
        for score in [0.70, 0.74, 0.72]:
            rows.extend(
                [
                    {
                        "dataset": "demo",
                        "task": "classification",
                        "model": "model_a",
                        "scenario": "standard",
                        "status": "ok",
                        "f1_macro": score,
                        "fit_seconds": 0.2,
                        "relative_performance_degradation": 0.0,
                    },
                    {
                        "dataset": "demo",
                        "task": "classification",
                        "model": "model_a",
                        "scenario": "missingness",
                        "status": "ok",
                        "f1_macro": score - 0.05,
                        "fit_seconds": 0.2,
                        "relative_performance_degradation": 0.05 / score,
                    },
                ]
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "raw_results.csv"
            environment = root / "environment.json"
            report = root / "REPORT.md"
            pd.DataFrame(rows).to_csv(results, index=False)
            environment.write_text(
                json.dumps({"git_commit": "abc123", "platform": "test", "python": "3.12"}),
                encoding="utf-8",
            )
            create_markdown_report(results, report, environment)
            plots = create_plots(results, root / "figures")
            text = report.read_text(encoding="utf-8")
            self.assertIn("0.7200 ± 0.0200", text)
            self.assertIn("abc123", text)
            if plots:
                self.assertEqual(len(plots), 3)
                self.assertTrue(all(path.exists() for path in plots))

    def test_multi_severity_regression_efficiency_and_failures(self):
        rows = [
            {
                "dataset": "reg_ds",
                "task": "regression",
                "model": "model_a",
                "scenario": "standard",
                "severity": 0.0,
                "status": "ok",
                "rmse": 1.0,
                "mae": 0.8,
                "r2": 0.9,
                "fit_seconds": 0.5,
                "predict_seconds": 0.05,
                "latency_ms_per_1000": 5.0,
                "model_size_mb": 0.2,
                "relative_performance_degradation": 0.0,
            },
            {
                "dataset": "reg_ds",
                "task": "regression",
                "model": "model_a",
                "scenario": "missingness",
                "severity": 0.1,
                "status": "ok",
                "rmse": 1.1,
                "fit_seconds": 0.5,
                "relative_performance_degradation": 0.1,
            },
            {
                "dataset": "reg_ds",
                "task": "regression",
                "model": "model_a",
                "scenario": "missingness",
                "severity": 0.5,
                "status": "ok",
                "rmse": 1.4,
                "fit_seconds": 0.5,
                "relative_performance_degradation": 0.4,
            },
            {
                "dataset": "reg_ds",
                "task": "regression",
                "model": "model_b",
                "scenario": "standard",
                "severity": 0.0,
                "status": "skipped",
                "error": "missing optional dep",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "raw_results.csv"
            environment = root / "environment.json"
            report = root / "REPORT.md"
            pd.DataFrame(rows).to_csv(results, index=False)
            environment.write_text(
                json.dumps(
                    {
                        "git_commit": "def456",
                        "platform": "linux",
                        "python": "3.12",
                        "gpu": {"cuda_available": True, "gpu_name": "TestGPU"},
                        "packages": {"numpy": "2.0.0", "tabpfn": None},
                    }
                ),
                encoding="utf-8",
            )
            create_markdown_report(results, report, environment)
            plots = create_plots(results, root / "figures")
            text = report.read_text(encoding="utf-8")
            self.assertIn("## Standard regression", text)
            self.assertIn("## Efficiency", text)
            self.assertIn("## Skipped or failed runs", text)
            self.assertIn("TestGPU", text)
            self.assertIn("numpy=2.0.0", text)
            self.assertEqual(len(plots), 4)
            self.assertTrue((root / "figures" / "severity_curves.png").exists())

    def test_handles_empty_and_missing_standard_gracefully(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_csv = root / "empty.csv"
            empty_csv.write_text("", encoding="utf-8")
            empty_report = root / "EMPTY.md"
            create_markdown_report(empty_csv, empty_report)
            self.assertIn("Successful runs: **0** of **0**", empty_report.read_text())
            self.assertEqual(create_plots(empty_csv, root / "empty_figs"), [])

            no_std = root / "no_std.csv"
            pd.DataFrame(
                [
                    {
                        "dataset": "d",
                        "task": "classification",
                        "model": "m",
                        "scenario": "missingness",
                        "severity": 0.3,
                        "status": "ok",
                        "f1_macro": 0.8,
                        "relative_performance_degradation": 0.05,
                    }
                ]
            ).to_csv(no_std, index=False)
            create_markdown_report(no_std, root / "NOSTD.md")
            plots = create_plots(no_std, root / "no_std_figs")
            self.assertEqual([p.name for p in plots], ["robustness_degradation.png"])


if __name__ == "__main__":
    unittest.main()
