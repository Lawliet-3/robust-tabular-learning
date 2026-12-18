import importlib.util
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from robust_tabular.models import (
    PREPROCESSING_MODES,
    SUPPORTED_MODELS,
    FTTransformerClassifier,
    FTTransformerRegressor,
    ModelUnavailableError,
    _columns,
    _NativePreprocessor,
    _normalize_missing,
    build_model,
    check_model_availability,
)


class ModelTests(unittest.TestCase):
    def test_supported_models_and_availability(self):
        self.assertIn("hist_gradient_boosting", SUPPORTED_MODELS)
        self.assertIn("ft_transformer", SUPPORTED_MODELS)
        status = check_model_availability(["hist_gradient_boosting", "nonexistent_model"])
        self.assertEqual(status["hist_gradient_boosting"], (True, "available"))
        self.assertFalse(status["nonexistent_model"][0])

    def test_columns_treats_bool_as_categorical(self):
        df = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0],
                "flag": [True, False, True],
                "nullable_flag": pd.Series([True, pd.NA, False], dtype="boolean"),
                "cat": pd.Series(["a", "b", "c"], dtype="category"),
            }
        )
        numerical, categorical = _columns(df)
        self.assertEqual(numerical, ["num"])
        self.assertEqual(categorical, ["flag", "nullable_flag", "cat"])

    def test_normalize_missing_and_preprocessor_handle_nullable_and_all_nan(self):
        train = pd.DataFrame(
            {
                "num_int": pd.Series([1, pd.NA, 3, 4], dtype="Int64"),
                "all_nan_num": [np.nan, np.nan, np.nan, np.nan],
                "flag": pd.Series([True, pd.NA, False, True], dtype="boolean"),
                "text": pd.Series(["x", "y", pd.NA, "x"], dtype="string"),
                "all_nan_cat": pd.Series([np.nan, np.nan, np.nan, np.nan], dtype=object),
                "cat": pd.Series(["a", "b", "a", "b"], dtype="category"),
            }
        )
        normalized = _normalize_missing(train)
        self.assertIsInstance(normalized["cat"].dtype, pd.CategoricalDtype)
        self.assertTrue(pd.api.types.is_float_dtype(normalized["num_int"]))
        arr = np.ones((2, 2))
        self.assertIs(_normalize_missing(arr), arr)

        y_train = pd.Series([0, 1, 0, 1])
        model = build_model("hist_gradient_boosting", "classification", train, seed=0)
        model.fit(train, y_train)

        test = train.copy()
        test.loc[0, "text"] = "unseen"
        test["cat"] = pd.Series(["unseen", "a", "b", "b"], dtype="category")
        preds = model.predict(test)
        self.assertEqual(len(preds), 4)

    def test_build_model_errors_and_missing_optional_dependency(self):
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        with self.assertRaisesRegex(ValueError, "Unsupported task"):
            build_model("hist_gradient_boosting", "clustering", X, seed=0)
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            build_model("unknown", "classification", X, seed=0)
        with patch("robust_tabular.models.importlib.import_module", side_effect=ImportError("no")):
            with self.assertRaises(ModelUnavailableError):
                build_model("xgboost", "classification", X, seed=0)

    def test_hist_gradient_boosting_regression_and_pickle(self):
        rng = np.random.default_rng(7)
        X = pd.DataFrame(
            {
                "x1": rng.normal(size=40),
                "group": pd.Series(["a", "b"] * 20, dtype="category"),
            }
        )
        y = pd.Series(2.0 * X["x1"] + np.where(X["group"] == "a", 1.0, -1.0))
        model = build_model("hist_gradient_boosting", "regression", X, seed=7)
        model.fit(X, y)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(model.predict(X), restored.predict(X))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_ft_transformer_classification_mixed_features_and_pickle(self):
        rng = np.random.default_rng(11)
        n = 60
        X = pd.DataFrame(
            {
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
                "flag": rng.random(n) > 0.5,
                "cat": pd.Series(rng.choice(["alpha", "beta", "gamma"], size=n), dtype="category"),
            }
        )
        y = pd.Series(((X["x1"] + np.where(X["cat"] == "alpha", 0.5, -0.5)) > 0).astype(int))
        model = build_model(
            "ft_transformer",
            "classification",
            X,
            seed=11,
            params={"epochs": 2, "d_token": 16, "n_heads": 4, "n_layers": 1, "batch_size": 16},
        )
        model.fit(X, y)
        ft = model.named_steps["model"]
        self.assertEqual(ft.n_num_features, 2)
        self.assertEqual(len(ft.model_.cat_embeddings), 2)

        X_unseen = X.iloc[:5].copy()
        X_unseen["cat"] = pd.Series(["unseen"] * 5, dtype="category")
        X_unseen.loc[0, "x1"] = np.nan
        probs = model.predict_proba(X_unseen)
        self.assertEqual(probs.shape, (5, 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-5)

        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(model.predict_proba(X_unseen), restored.predict_proba(X_unseen))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
    def test_ft_transformer_regression_batched_inference_and_validation(self):
        rng = np.random.default_rng(13)
        n = 300
        X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
        y = pd.Series(3.0 * X["x1"] - X["x2"])
        model = build_model(
            "ft_transformer",
            "regression",
            X,
            seed=13,
            params={"epochs": 2, "d_token": 16, "n_heads": 4, "n_layers": 1, "batch_size": 32},
        )
        model.fit(X, y)
        preds = model.predict(X)
        self.assertEqual(preds.shape, (n,))
        self.assertTrue(np.all(np.isfinite(preds)))

        bad = FTTransformerClassifier(d_token=10, n_heads=4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            bad.fit(np.ones((4, 2)), np.array([0, 1, 0, 1]))
        bad_reg = FTTransformerRegressor(d_token=10, n_heads=4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            bad_reg.fit(np.ones((4, 2)), np.array([1.0, 2.0, 3.0, 4.0]))

    def test_native_preprocessor_and_native_build_model(self):
        self.assertEqual(PREPROCESSING_MODES, ("default", "native"))
        train = pd.DataFrame(
            {
                "num": pd.Series([1, np.nan, 3, 4, 5, 6], dtype="Int64"),
                "flag": pd.Series([True, pd.NA, False, True, False, True], dtype="boolean"),
                "cat": pd.Series(["a", "b", pd.NA, "a", "b", "a"], dtype="category"),
            }
        )
        test = pd.DataFrame(
            {
                "num": pd.Series([2, np.nan], dtype="Int64"),
                "flag": pd.Series([pd.NA, True], dtype="boolean"),
                "cat": pd.Series(["unseen", np.nan], dtype="category"),
            }
        )

        cat_prep = _NativePreprocessor(categorical_mode="category").fit(train)
        cat_out = cat_prep.transform(test)
        self.assertIsInstance(cat_out["cat"].dtype, pd.CategoricalDtype)
        self.assertTrue(pd.isna(cat_out["num"].iloc[1]))
        self.assertTrue(pd.isna(cat_out["cat"].iloc[0]))

        str_prep = _NativePreprocessor(categorical_mode="string").fit(train)
        str_out = str_prep.transform(test)
        self.assertEqual(str_out["cat"].iloc[1], "__missing__")
        restored_prep = pickle.loads(pickle.dumps(cat_prep))
        pd.testing.assert_frame_equal(cat_out, restored_prep.transform(test))

        with self.assertRaisesRegex(ValueError, "Unsupported categorical_mode"):
            _NativePreprocessor(categorical_mode="invalid").fit(train)

        y_train = pd.Series([0, 1, 0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "Unsupported preprocessing"):
            build_model(
                "hist_gradient_boosting",
                "classification",
                train,
                seed=0,
                preprocessing="bad",
            )

        hgb = build_model(
            "hist_gradient_boosting",
            "classification",
            train,
            seed=0,
            preprocessing="native",
        )
        hgb.fit(train, y_train)
        preds = hgb.predict(test)
        self.assertEqual(len(preds), 2)
        hgb_restored = pickle.loads(pickle.dumps(hgb))
        np.testing.assert_allclose(hgb.predict_proba(test), hgb_restored.predict_proba(test))

        captured: dict[str, dict] = {}

        class FakeEstimator:
            def __init__(self, **kwargs):
                captured[kwargs.get("random_state", kwargs.get("random_seed", 0))] = kwargs

        with patch("robust_tabular.models._optional_class", return_value=FakeEstimator):
            xgb_pipe = build_model(
                "xgboost", "classification", train, seed=101, preprocessing="native"
            )
            cb_pipe = build_model(
                "catboost", "classification", train, seed=202, preprocessing="native"
            )
        self.assertTrue(captured[101]["enable_categorical"])
        self.assertEqual(captured[202]["cat_features"], ["flag", "cat"])
        self.assertEqual(xgb_pipe.named_steps["preprocess"].categorical_mode, "category")
        self.assertEqual(cb_pipe.named_steps["preprocess"].categorical_mode, "string")


if __name__ == "__main__":
    unittest.main()
