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
