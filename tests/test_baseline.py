import unittest

from src.baseline import evaluate
from src.load_data import load_data


class BaselineTests(unittest.TestCase):
    def test_stratified_holdout_and_model_output(self):
        report = evaluate(load_data())
        self.assertEqual((report["train_rows"], report["test_rows"]), (712, 179))
        for name in ("majority", "logistic_regression"):
            matrix = report[name]["confusion_matrix"]
            self.assertEqual(sum(sum(row) for row in matrix), report["test_rows"])
            self.assertEqual(list(map(sum, matrix)), [110, 69])
        self.assertGreater(report["logistic_regression"]["f1"], report["majority"]["f1"])

    def test_missing_target_column(self):
        data = load_data()
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            evaluate(data.drop(columns=["survived"]))

    def test_invalid_target(self):
        data = load_data()
        data.loc[data.index[0], "survived"] = float("nan")
        with self.assertRaisesRegex(ValueError, "survived"):
            evaluate(data)

    def test_cross_validation_metrics(self):
        report = evaluate(load_data())
        for name in ("majority", "logistic_regression"):
            for metric in ("cv_accuracy_mean", "cv_f1_mean"):
                self.assertGreaterEqual(report[name][metric], 0)
                self.assertLessEqual(report[name][metric], 1)
