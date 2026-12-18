import tempfile
import unittest
from pathlib import Path

from robust_tabular.config import load_config


def _write_yaml(directory: str, text: str) -> Path:
    path = Path(directory) / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _total_fits(path: Path) -> int:
    config = load_config(path)
    cases_per_dataset = (
        int("standard" in config.scenarios)
        + (len(config.low_data_fractions) if "low_data" in config.scenarios else 0)
        + (len(config.missingness_rates) if "missingness" in config.scenarios else 0)
        + int("covariate_shift" in config.scenarios)
    )
    return len(config.datasets) * len(config.models) * cases_per_dataset * config.repeats


class ConfigTests(unittest.TestCase):
    def test_loads_valid_config(self):
        text = """
seed: 7
models: [hist_gradient_boosting]
datasets:
  - {name: demo, openml_id: 1, task: classification}
"""
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(_write_yaml(directory, text))
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.datasets[0].name, "demo")

    def test_rejects_unknown_scenario(self):
        text = """
scenarios: [unknown]
datasets:
  - {name: demo, openml_id: 1, task: classification}
"""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unknown scenarios"):
                load_config(_write_yaml(directory, text))

    def test_rejects_empty_and_unknown_models(self):
        with tempfile.TemporaryDirectory() as directory:
            empty_models = _write_yaml(
                directory,
                """
models: []
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
            )
            with self.assertRaisesRegex(ValueError, "At least one model"):
                load_config(empty_models)

            bad_model = _write_yaml(
                directory,
                """
models: [not_a_model]
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
            )
            with self.assertRaisesRegex(ValueError, "Unknown models"):
                load_config(bad_model)

    def test_rejects_invalid_datasets_scenarios_and_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = [
                ("[]", "YAML mapping"),
                ("models: [hist_gradient_boosting]", "At least one dataset"),
                (
                    """
datasets:
  - {name: dup, openml_id: 1, task: classification}
  - {name: dup, openml_id: 2, task: classification}
""",
                    "unique",
                ),
                (
                    """
scenarios: []
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "At least one scenario",
                ),
                (
                    """
test_size: 1.5
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "test_size",
                ),
                (
                    """
repeats: 0
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "repeats",
                ),
                (
                    """
datasets:
  - {name: demo, openml_id: 1, task: clustering}
""",
                    "Unsupported task",
                ),
                (
                    """
datasets:
  - {name: demo, openml_id: 1, task: classification, max_samples: 4}
""",
                    "max_samples",
                ),
                (
                    """
scenarios: [low_data]
low_data_fractions: []
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "low_data_fractions",
                ),
                (
                    """
scenarios: [missingness]
missingness_rates: []
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "missingness_rates",
                ),
                (
                    """
missingness_rates: [1.0]
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    "between 0 and 1",
                ),
            ]
            for idx, (yaml_text, message) in enumerate(cases):
                path = Path(directory) / f"case_{idx}.yaml"
                path.write_text(yaml_text, encoding="utf-8")
                with self.subTest(case=idx), self.assertRaisesRegex(ValueError, message):
                    load_config(path)

    def test_smoke_core_and_extended_fit_counts(self):
        configs_dir = Path(__file__).parents[1] / "configs"
        self.assertEqual(_total_fits(configs_dir / "smoke.yaml"), 4)
        self.assertEqual(_total_fits(configs_dir / "core_benchmark.yaml"), 180)
        self.assertEqual(_total_fits(configs_dir / "benchmark.yaml"), 840)
        self.assertEqual(_total_fits(configs_dir / "ablation_native.yaml"), 180)
        self.assertEqual(_total_fits(configs_dir / "ablation_mar.yaml"), 90)

    def test_missingness_mechanism_and_preprocessing_options(self):
        with tempfile.TemporaryDirectory() as directory:
            for mech in ("mcar", "mar", "mnar"):
                cfg = load_config(
                    _write_yaml(
                        directory,
                        f"""
missingness_mechanism: {mech}
preprocessing: native
datasets:
  - {{name: demo, openml_id: 1, task: classification}}
""",
                    )
                )
                self.assertEqual(cfg.missingness_mechanism, mech)
                self.assertEqual(cfg.preprocessing, "native")

            with self.assertRaisesRegex(ValueError, "Unknown missingness_mechanism"):
                load_config(
                    _write_yaml(
                        directory,
                        """
missingness_mechanism: bogus
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    )
                )
            with self.assertRaisesRegex(ValueError, "Unknown preprocessing"):
                load_config(
                    _write_yaml(
                        directory,
                        """
preprocessing: bogus
datasets:
  - {name: demo, openml_id: 1, task: classification}
""",
                    )
                )


if __name__ == "__main__":
    unittest.main()
