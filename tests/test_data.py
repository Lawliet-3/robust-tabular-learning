import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from robust_tabular.config import DatasetConfig
from robust_tabular.data import (
    covariate_shift_split,
    inject_missingness,
    load_openml_dataset,
    low_data_subset,
    random_split,
)


class DataStressTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {
                "number": np.arange(100, dtype=float),
                "category": pd.Series(["a", "b"] * 50, dtype="category"),
            }
        )
        self.y = pd.Series([0, 1] * 50)

    def test_missingness_is_reproducible_and_non_mutating(self):
        first = inject_missingness(self.X, 0.3, seed=4)
        second = inject_missingness(self.X, 0.3, seed=4)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(int(self.X.isna().sum().sum()), 0)
        self.assertGreater(int(first.isna().sum().sum()), 0)

    def test_inject_missingness_rejects_invalid_rate(self):
        with self.assertRaises(ValueError):
            inject_missingness(self.X, -0.1, seed=0)
        with self.assertRaises(ValueError):
            inject_missingness(self.X, 1.0, seed=0)

    def test_low_data_preserves_both_classes_and_handles_edge_cases(self):
        X_small, y_small = low_data_subset(self.X, self.y, 0.2, "classification", seed=1)
        self.assertEqual(len(X_small), 20)
        self.assertEqual(set(y_small), {0, 1})

        X_full, y_full = low_data_subset(self.X, self.y, 1.0, "classification", seed=1)
        pd.testing.assert_frame_equal(X_full, self.X)
        pd.testing.assert_series_equal(y_full, self.y)

        with self.assertRaises(ValueError):
            low_data_subset(self.X, self.y, 0.0, "classification", seed=1)

        rare_y = pd.Series([0] * 19 + [1])
        X_rare, y_rare = low_data_subset(self.X.iloc[:20], rare_y, 0.5, "classification", seed=1)
        self.assertEqual(len(X_rare), 10)
        self.assertEqual(len(y_rare), 10)

    def test_random_split_falls_back_when_unstratifiable(self):
        rare_y = pd.Series([0] * 9 + [1])
        X_train, X_test, y_train, y_test = random_split(
            self.X.iloc[:10], rare_y, "classification", test_size=0.2, seed=0
        )
        self.assertEqual(len(X_train), 8)
        self.assertEqual(len(X_test), 2)
        self.assertEqual(len(y_train) + len(y_test), 10)

    def test_shift_split_is_disjoint_and_handles_bool_and_validation(self):
        mixed = self.X.copy()
        mixed["flag"] = [i % 2 == 0 for i in range(100)]
        X_train, X_test, y_train, y_test = covariate_shift_split(
            mixed, self.y, test_size=0.2, seed=2
        )
        self.assertEqual(len(X_test), 20)
        self.assertEqual(len(X_train), 80)
        self.assertFalse(set(X_train.index) & set(X_test.index))
        self.assertEqual(len(y_train) + len(y_test), 100)

        with self.assertRaises(ValueError):
            covariate_shift_split(mixed.iloc[:4], self.y.iloc[:4], test_size=0.2, seed=0)
        with self.assertRaises(ValueError):
            covariate_shift_split(mixed, self.y, test_size=1.0, seed=0)

    def test_load_openml_dataset_classification_and_stratified_max_samples(self):
        X = pd.DataFrame({"x": np.arange(50, dtype=float)})
        y = pd.Series(["neg"] * 45 + ["pos"] * 5, name="class")
        bunch = SimpleNamespace(data=X, target=y)
        cfg = DatasetConfig("demo", 1, "classification", max_samples=20)
        with patch("robust_tabular.data.fetch_openml", return_value=bunch):
            bundle = load_openml_dataset(cfg, seed=42)
        self.assertEqual(len(bundle.X), 20)
        self.assertEqual(set(bundle.y.tolist()), {0, 1})

    def test_load_openml_dataset_regression_custom_target_and_na_drop(self):
        X = pd.DataFrame(
            {
                "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "custom_y": ["10.0", "20.0", np.nan, "40.0", "50.0", "60.0"],
            }
        )
        bunch = SimpleNamespace(data=X, target=None)
        cfg = DatasetConfig("reg", 2, "regression", target="custom_y")
        with patch("robust_tabular.data.fetch_openml", return_value=bunch):
            bundle = load_openml_dataset(cfg, seed=42)
        self.assertEqual(list(bundle.X.columns), ["f1"])
        self.assertEqual(len(bundle.X), 5)
        self.assertTrue(pd.api.types.is_float_dtype(bundle.y))

        missing_target_cfg = DatasetConfig("reg", 2, "regression", target="nope")
        with patch("robust_tabular.data.fetch_openml", return_value=bunch):
            with self.assertRaisesRegex(ValueError, "Target column not found"):
                load_openml_dataset(missing_target_cfg)

        all_nan = SimpleNamespace(
            data=pd.DataFrame({"f1": [1.0, 2.0]}),
            target=pd.Series([np.nan, np.nan]),
        )
        with patch("robust_tabular.data.fetch_openml", return_value=all_nan):
            with self.assertRaisesRegex(ValueError, "non-missing target"):
                load_openml_dataset(DatasetConfig("empty", 3, "regression"))

    def test_mar_and_mnar_missingness_mechanisms(self):
        rng = np.random.default_rng(12)
        n = 600
        frame = pd.DataFrame(
            {
                "num_a": rng.normal(size=n),
                "num_b": rng.normal(size=n),
                "cat": pd.Series(rng.choice(["x", "y", "z"], size=n), dtype="category"),
            }
        )
        for mech in ("mar", "mnar"):
            first = inject_missingness(frame, 0.3, seed=7, mechanism=mech)
            second = inject_missingness(frame, 0.3, seed=7, mechanism=mech)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(int(frame.isna().sum().sum()), 0)
            realized_rate = float(first.isna().to_numpy().mean())
            self.assertAlmostEqual(realized_rate, 0.3, delta=0.06)

        # MNAR masks higher own values more often -> observed mean < full mean
        mnar_only = inject_missingness(frame[["num_a"]], 0.4, seed=9, mechanism="mnar")
        self.assertLess(float(mnar_only["num_a"].dropna().mean()), float(frame["num_a"].mean()))

        # MAR on 1-column DataFrame falls back cleanly; MAR depends on other columns
        mar_single = inject_missingness(frame[["num_a"]], 0.25, seed=9, mechanism="mar")
        self.assertAlmostEqual(float(mar_single.isna().to_numpy().mean()), 0.25, delta=0.06)

        with self.assertRaisesRegex(ValueError, "Unsupported missingness mechanism"):
            inject_missingness(frame, 0.2, seed=0, mechanism="unknown")


if __name__ == "__main__":
    unittest.main()

