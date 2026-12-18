import unittest

import numpy as np

from robust_tabular.metrics import evaluate


class MetricTests(unittest.TestCase):
    def test_classification_metrics(self):
        metrics = evaluate(
            "classification",
            np.array([0, 0, 1, 1]),
            np.array([0, 0, 1, 1]),
            np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]),
            labels=[0, 1],
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_macro"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertLess(metrics["log_loss"], 0.25)

    def test_multiclass_and_single_class_metrics(self):
        probs = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.7, 0.2, 0.1],
            ]
        )
        metrics = evaluate(
            "classification",
            np.array([0, 1, 2, 0]),
            np.array([[0], [1], [2], [0]]),
            probs,
            labels=[0, 1, 2],
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIn("roc_auc", metrics)
        self.assertIn("log_loss", metrics)

        single = evaluate(
            "classification",
            np.array([0, 0]),
            np.array([0, 0]),
            np.array([[0.9, 0.1], [0.8, 0.2]]),
            labels=[0, 1],
        )
        self.assertNotIn("roc_auc", single)
        self.assertIn("log_loss", single)

    def test_regression_metrics_and_invalid_task(self):
        metrics = evaluate("regression", np.array([1.0, 2.0]), np.array([[1.0], [2.0]]))
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["r2"], 1.0)

        with self.assertRaisesRegex(ValueError, "Unsupported task"):
            evaluate("ranking", np.array([1, 2]), np.array([1, 2]))


if __name__ == "__main__":
    unittest.main()

