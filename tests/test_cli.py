import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from robust_tabular.cli import main
from robust_tabular.data import DatasetBundle


class CliTests(unittest.TestCase):
    def _write_config(self, directory: str, out_dir: Path, models: list[str] | None = None) -> Path:
        models = models or ["hist_gradient_boosting"]
        config_path = Path(directory) / "cfg.yaml"
        config_path.write_text(
            f"""
seed: 42
repeats: 1
output_dir: {out_dir}
models: {models}
scenarios: [standard, missingness]
missingness_rates: [0.3]
datasets:
  - {{name: syn, openml_id: 1, task: classification}}
""",
            encoding="utf-8",
        )
        return config_path

    def test_dry_run_reports_planned_completed_and_retry_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            out_dir.mkdir(parents=True)
            cfg = self._write_config(directory, out_dir, ["hist_gradient_boosting", "tabpfn"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main([str(cfg), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("total=4 fits, completed=0, remaining=4", buf.getvalue())
            self.assertIn("hist_gradient_boosting: available", buf.getvalue())

            pd.DataFrame(
                [
                    {
                        "dataset": "syn",
                        "openml_id": 1,
                        "task": "classification",
                        "model": "hist_gradient_boosting",
                        "scenario": "standard",
                        "severity": 0.0,
                        "repeat": 0,
                        "seed": 42,
                        "status": "ok",
                    },
                    {
                        "dataset": "syn",
                        "openml_id": 1,
                        "task": "classification",
                        "model": "tabpfn",
                        "scenario": "standard",
                        "severity": 0.0,
                        "repeat": 0,
                        "seed": 42,
                        "status": "failed",
                    },
                ]
            ).to_csv(out_dir / "raw_results.csv", index=False)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main([str(cfg), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("completed=2, remaining=2", buf.getvalue())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main([str(cfg), "--dry-run", "--retry-failed"])
            self.assertEqual(code, 0)
            self.assertIn("completed=1, remaining=3", buf.getvalue())

    def test_report_only_succeeds_and_errors_when_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            cfg = self._write_config(directory, out_dir)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(cfg), "--report-only"]), 1)

            out_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "dataset": "syn",
                        "task": "classification",
                        "model": "hist_gradient_boosting",
                        "scenario": "standard",
                        "severity": 0.0,
                        "status": "ok",
                        "f1_macro": 0.85,
                        "fit_seconds": 0.1,
                        "relative_performance_degradation": 0.0,
                    },
                    {
                        "dataset": "syn",
                        "task": "classification",
                        "model": "hist_gradient_boosting",
                        "scenario": "missingness",
                        "severity": 0.3,
                        "status": "ok",
                        "f1_macro": 0.80,
                        "fit_seconds": 0.1,
                        "relative_performance_degradation": 0.05 / 0.85,
                    },
                ]
            ).to_csv(out_dir / "raw_results.csv", index=False)
            (out_dir / "environment.json").write_text(
                json.dumps({"git_commit": "abc", "platform": "test", "python": "3.12"}),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(cfg), "--report-only"]), 0)
            self.assertTrue((out_dir / "REPORT.md").exists())
            self.assertTrue((out_dir / "figures" / "clean_performance.png").exists())

    def test_main_runs_restart_retry_failed_and_failure_exit_code(self):
        rng = np.random.default_rng(1)
        X = pd.DataFrame({"x1": rng.normal(size=50), "x2": rng.normal(size=50)})
        y = pd.Series((X["x1"] > 0).astype(int))
        bundle = DatasetBundle("syn", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            cfg = self._write_config(directory, out_dir)
            with (
                patch("robust_tabular.runner.load_openml_dataset", return_value=bundle),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([str(cfg), "--restart"]), 0)
                self.assertEqual(main([str(cfg), "--retry-failed"]), 0)

            failed_df = pd.DataFrame([{"status": "failed"}])
            with (
                patch("robust_tabular.cli.run_benchmark", return_value=failed_df),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([str(cfg)]), 1)


if __name__ == "__main__":
    unittest.main()
