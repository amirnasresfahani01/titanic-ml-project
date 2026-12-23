import unittest

import pandas as pd
from sklearn.model_selection import train_test_split

from src.baseline import evaluate
from src.load_data import load_data


class BaselineTests(unittest.TestCase):
    def test_holdout_diagnostics(self):
        report = evaluate(load_data())
        metrics = report["logistic_regression"]
        self.assertEqual(report["majority"]["roc_auc"], 0.5)
        self.assertGreater(metrics["roc_auc"], 0.5)
        self.assertLess(metrics["brier"], report["majority"]["brier"])

    def test_rare_class_cannot_support_stratified_folds(self):
        data = load_data().head(20).assign(survived=[1] * 5 + [0] * 15)
        with self.assertRaisesRegex(ValueError, "6 rows"):
            evaluate(data)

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

    def test_missing_predictor_is_rejected(self):
        data = load_data()
        with self.assertRaisesRegex(ValueError, "Missing required columns: fare"):
            evaluate(data.drop(columns=["fare"]))

    def test_nonbinary_or_single_class_target_is_rejected(self):
        original = load_data()
        for value in (2, 0):
            with self.subTest(value=value):
                data = original.copy()
                if value == 0:
                    data["survived"] = 0
                else:
                    data.loc[data.index[0], "survived"] = value
                with self.assertRaisesRegex(ValueError, "both binary classes"):
                    evaluate(data)

    def test_missing_predictors_and_unseen_holdout_category(self):
        data = load_data()
        train, holdout = train_test_split(
            data.index, test_size=0.2, random_state=42, stratify=data["survived"]
        )
        data.loc[train[0], "age"] = float("nan")
        data.loc[train[1], "embarked"] = float("nan")
        data.loc[holdout[0], "embarked"] = "synthetic-unseen-port"
        before = data.copy(deep=True)
        report = evaluate(data)
        self.assertEqual(report["test_rows"], 179)
        matrix = report["logistic_regression"]["confusion_matrix"]
        self.assertEqual(sum(map(sum, matrix)), 179)
        pd.testing.assert_frame_equal(data, before)

    def test_repeated_evaluation_is_deterministic(self):
        data = load_data()
        self.assertEqual(evaluate(data), evaluate(data))
