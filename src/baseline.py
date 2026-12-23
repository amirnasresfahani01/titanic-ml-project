"""Evaluate a Titanic classification baseline on a stratified holdout."""
import argparse
import json

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.load_data import load_data

NUMERIC = ["age", "fare", "sibsp", "parch"]
CATEGORICAL = ["pclass", "sex", "embarked"]


def evaluate(data):
    required = NUMERIC + CATEGORICAL + ["survived"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if data["survived"].isna().any() or set(data["survived"].unique()) != {0, 1}:
        raise ValueError("survived must contain both binary classes and no missing values")
    if data["survived"].value_counts().min() < 6:
        raise ValueError("Each class needs at least 6 rows for holdout and five folds")
    features = data[NUMERIC + CATEGORICAL]
    target = data["survived"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    if y_train.value_counts().min() < 5:
        raise ValueError("Each class needs at least 5 training rows after holdout")
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL),
    ])
    report = {"train_rows": len(x_train), "test_rows": len(x_test)}
    for name, model in {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(preprocessing, LogisticRegression(max_iter=1000)),
    }.items():
        cv = cross_validate(model, x_train, y_train, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                            scoring={"accuracy": "accuracy", "f1": "f1"}, error_score="raise")
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        report[name] = {
            "cv_accuracy_mean": round(cv["test_accuracy"].mean(), 4),
            "cv_f1_mean": round(cv["test_f1"].mean(), 4),
            "accuracy": round(accuracy_score(y_test, prediction), 4),
            "f1": round(f1_score(y_test, prediction, zero_division=0), 4),
            "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
        }
        from sklearn.metrics import roc_auc_score, brier_score_loss
        probability = model.predict_proba(x_test)[:, 1]
        report[name]["roc_auc"] = round(float(roc_auc_score(y_test, probability)), 4)
        report[name]["brier"] = round(float(brier_score_loss(y_test, probability)), 4)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(evaluate(load_data()), indent=2))


if __name__ == "__main__":
    main()
