import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from robust_tabular.config import BenchmarkConfig, DatasetConfig
from robust_tabular.data import DatasetBundle
from robust_tabular.models import ModelUnavailableError
from robust_tabular.runner import _fit_model, run_benchmark


class RunnerTests(unittest.TestCase):
    def test_end_to_end_with_builtin_model(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame(
            {
                "x1": rng.normal(size=160),
                "x2": rng.normal(size=160),
                "group": pd.Series(np.where(rng.random(160) > 0.5, "a", "b"), dtype="category"),
            }
        )
        y = pd.Series((X["x1"] + 0.3 * X["x2"] > 0).astype(int))
        bundle = DatasetBundle("synthetic", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                seed=5,
                repeats=1,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard", "low_data", "missingness", "covariate_shift"],
                low_data_fractions=[0.5],
                missingness_rates=[0.2],
                output_dir=directory,
                generate_report=True,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                results = run_benchmark(config)
            self.assertEqual(len(results), 4)
            self.assertEqual(set(results["status"]), {"ok"})
            self.assertTrue((Path(directory) / "raw_results.csv").exists())
            self.assertTrue((Path(directory) / "summary.csv").exists())
            self.assertTrue((Path(directory) / "environment.json").exists())
            self.assertTrue((Path(directory) / "REPORT.md").exists())
            self.assertIn("performance_degradation", results)
            self.assertIn("relative_performance_degradation", results)

            summary = pd.read_csv(Path(directory) / "summary.csv")
            self.assertIn("n_runs", summary.columns)
            for forbidden in ("openml_id_mean", "repeat_mean", "seed_mean", "severity_mean"):
                self.assertNotIn(forbidden, summary.columns)

    def test_regression_end_to_end_and_clean_model_reuse(self):
        rng = np.random.default_rng(19)
        X = pd.DataFrame({"x1": rng.normal(size=120), "x2": rng.normal(size=120)})
        y = pd.Series(2.5 * X["x1"] - 1.5 * X["x2"] + 0.1 * rng.normal(size=120))
        bundle = DatasetBundle("reg_syn", "regression", X, y)
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                seed=7,
                repeats=1,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("reg_syn", 2, "regression")],
                scenarios=["standard", "missingness"],
                missingness_rates=[0.2, 0.5],
                output_dir=directory,
                generate_report=False,
            )
            with (
                patch("robust_tabular.runner.load_openml_dataset", return_value=bundle),
                patch("robust_tabular.runner._fit_model", wraps=_fit_model) as fit_spy,
            ):
                results = run_benchmark(config)
            self.assertEqual(len(results), 3)
            self.assertEqual(fit_spy.call_count, 1)
            std_row = results[results["scenario"] == "standard"].iloc[0]
            miss_rows = results[results["scenario"] == "missingness"]
            for _, row in miss_rows.iterrows():
                self.assertAlmostEqual(
                    row["performance_degradation"],
                    row["rmse"] - std_row["rmse"],
                    places=8,
                )

    def test_isolates_skipped_and_failed_models_and_supports_retry_failed(self):
        rng = np.random.default_rng(5)
        X = pd.DataFrame({"x": rng.normal(size=60)})
        y = pd.Series((X["x"] > 0).astype(int))
        bundle = DatasetBundle("synthetic", "classification", X, y)

        fail_xgboost = True

        def fake_fit(bundle_arg, model_name, X_tr, y_tr, seed, params):
            if model_name == "tabpfn":
                raise ModelUnavailableError("tabpfn missing")
            if model_name == "xgboost" and fail_xgboost:
                raise RuntimeError("boom")
            return _fit_model(bundle_arg, "hist_gradient_boosting", X_tr, y_tr, seed, {})

        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                models=["hist_gradient_boosting", "tabpfn", "xgboost"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                repeats=1,
                output_dir=directory,
                generate_report=False,
            )
            with (
                patch("robust_tabular.runner.load_openml_dataset", return_value=bundle),
                patch("robust_tabular.runner._fit_model", side_effect=fake_fit),
            ):
                first = run_benchmark(config)
            statuses = dict(zip(first["model"], first["status"], strict=True))
            self.assertEqual(
                statuses,
                {"hist_gradient_boosting": "ok", "tabpfn": "skipped", "xgboost": "failed"},
            )

            fail_xgboost = False
            retry_cfg = BenchmarkConfig(
                models=["hist_gradient_boosting", "tabpfn", "xgboost"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                repeats=1,
                output_dir=directory,
                generate_report=False,
                retry_failed=True,
            )
            with (
                patch("robust_tabular.runner.load_openml_dataset", return_value=bundle),
                patch("robust_tabular.runner._fit_model", side_effect=fake_fit) as spy,
            ):
                retried = run_benchmark(retry_cfg)
            self.assertEqual(spy.call_count, 2)
            retried_statuses = dict(zip(retried["model"], retried["status"], strict=True))
            self.assertEqual(
                retried_statuses,
                {"hist_gradient_boosting": "ok", "tabpfn": "skipped", "xgboost": "ok"},
            )

    def test_resume_does_not_duplicate_or_reload_completed_dataset(self):
        X = pd.DataFrame({"x": np.arange(40, dtype=float)})
        y = pd.Series([0, 1] * 20)
        bundle = DatasetBundle("synthetic", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                repeats=1,
                output_dir=directory,
                generate_report=False,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle) as loader:
                first = run_benchmark(config)
                self.assertEqual(loader.call_count, 1)
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle) as loader:
                resumed = run_benchmark(config)
                self.assertEqual(loader.call_count, 0)
            self.assertEqual(len(first), 1)
            self.assertEqual(len(resumed), 1)

    def test_empty_checkpoint_recovers_and_restart_clears(self):
        X = pd.DataFrame({"x": np.arange(40, dtype=float)})
        y = pd.Series([0, 1] * 20)
        bundle = DatasetBundle("synthetic", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "raw_results.csv").write_text("", encoding="utf-8")
            config = BenchmarkConfig(
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                repeats=1,
                output_dir=directory,
                generate_report=False,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                results = run_benchmark(config)
            self.assertEqual(len(results), 1)

            restart_cfg = BenchmarkConfig(
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                repeats=1,
                output_dir=directory,
                resume=False,
                generate_report=False,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                restarted = run_benchmark(restart_cfg)
            self.assertEqual(len(restarted), 1)

    def test_resume_rejects_a_different_configuration(self):
        X = pd.DataFrame({"x": np.arange(40, dtype=float)})
        y = pd.Series([0, 1] * 20)
        bundle = DatasetBundle("synthetic", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            original = BenchmarkConfig(
                seed=42,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                output_dir=directory,
                generate_report=False,
            )
            changed = BenchmarkConfig(
                seed=43,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("synthetic", 1, "classification")],
                scenarios=["standard"],
                output_dir=directory,
                generate_report=False,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                run_benchmark(original)
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    run_benchmark(changed)

    def test_native_preprocessing_mar_log_loss_and_legacy_resume(self):
        rng = np.random.default_rng(21)
        X = pd.DataFrame(
            {
                "x1": rng.normal(size=120),
                "x2": rng.normal(size=120),
                "cat": pd.Series(rng.choice(["a", "b", "c"], size=120), dtype="category"),
            }
        )
        y = pd.Series(((X["x1"] + np.where(X["cat"] == "a", 0.4, -0.4)) > 0).astype(int))
        bundle = DatasetBundle("syn_ablation", "classification", X, y)
        with tempfile.TemporaryDirectory() as directory:
            config = BenchmarkConfig(
                seed=9,
                repeats=1,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("syn_ablation", 1, "classification")],
                scenarios=["standard", "missingness"],
                missingness_rates=[0.3],
                missingness_mechanism="mar",
                preprocessing="native",
                output_dir=directory,
                generate_report=True,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                results = run_benchmark(config)
            self.assertEqual(len(results), 2)
            self.assertIn("log_loss_degradation", results.columns)
            std_row = results[results["scenario"] == "standard"].iloc[0]
            miss_row = results[results["scenario"] == "missingness"].iloc[0]
            self.assertAlmostEqual(
                miss_row["log_loss_degradation"],
                miss_row["log_loss"] - std_row["log_loss"],
                places=8,
            )
            env = json.loads((Path(directory) / "environment.json").read_text(encoding="utf-8"))
            self.assertEqual(env["missingness_mechanism"], "mar")
            self.assertEqual(env["preprocessing"], "native")

            # Legacy checkpoint missing new fields can resume with defaults
            legacy_dir = Path(directory) / "legacy"
            legacy_cfg = BenchmarkConfig(
                seed=9,
                repeats=1,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("syn_ablation", 1, "classification")],
                scenarios=["standard"],
                output_dir=str(legacy_dir),
                generate_report=False,
            )
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle):
                run_benchmark(legacy_cfg)
            rc_path = legacy_dir / "run_config.json"
            raw_rc = json.loads(rc_path.read_text(encoding="utf-8"))
            raw_rc.pop("missingness_mechanism", None)
            raw_rc.pop("preprocessing", None)
            rc_path.write_text(json.dumps(raw_rc), encoding="utf-8")
            with patch("robust_tabular.runner.load_openml_dataset", return_value=bundle) as loader:
                run_benchmark(legacy_cfg)
                self.assertEqual(loader.call_count, 0)

            diff_mech = BenchmarkConfig(
                seed=9,
                repeats=1,
                models=["hist_gradient_boosting"],
                datasets=[DatasetConfig("syn_ablation", 1, "classification")],
                scenarios=["standard"],
                missingness_mechanism="mnar",
                output_dir=str(legacy_dir),
                generate_report=False,
            )
            with self.assertRaisesRegex(ValueError, "different configuration"):
                run_benchmark(diff_mech)


if __name__ == "__main__":
    unittest.main()
