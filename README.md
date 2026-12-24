# Titanic Survival Prediction

[Portfolio](https://amirnasresfahani01.github.io/amirnasresfahani01/) · [Interactive report](https://amirnasresfahani01.github.io/amirnasresfahani01/report-5.html) · [Download PDF](docs/project-report.pdf)

**Can a simple, well-evaluated model beat an obvious guess?** This project predicts Titanic survival from seven passenger features and shows why accuracy alone is a poor way to judge a classifier.

[![Automated checks](https://github.com/amirnasresfahani01/titanic-ml-project/actions/workflows/baseline.yml/badge.svg?branch=main)](https://github.com/amirnasresfahani01/titanic-ml-project/actions/workflows/baseline.yml)

[Run locally](#run-the-classification-baseline) · [Evaluation protocol](#evaluation-protocol) · [Full report](docs/verified-baseline-evaluation.md) · [Notebook archive](docs/notebook-archive.md)

[![179 held-out passengers   •   Stratified split with seed 42. Majority baseline 61.45%, Logistic regression 80.45%](assets/results-summary.svg)](docs/verified-baseline-evaluation.md)

Always predicting the majority class gave a positive-class F1 of zero. Logistic regression reached 0.7244, showing why accuracy alone is incomplete on this split.

## Probability diagnostics

| Model | ROC AUC | Brier score | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0.5000 | 0.3855 | 0 | 69 |
| Logistic regression | 0.8427 | 0.1447 | 12 | 23 |

Recorded on Windows with Python 3.12 on the same 179 held-out passengers. Logistic regression recovered 46 of 69 positive cases at the default decision threshold.

The baseline also reports ROC AUC for ranking and Brier score for probability error. Higher AUC and lower Brier are better. Compare both against the majority predictor on the same held-out passengers. The threshold-dependent confusion matrix remains available.

## Run the classification baseline

From the repository root in an activated Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-baseline.txt
python -m src.baseline
```

A seeded, stratified 80/20 split is shared by logistic regression and a
majority-class baseline. The preprocessing pipeline fits on the training
split. The command prints held-out accuracy, F1, and confusion matrices
with class order `[0, 1]`. It neither reads nor writes a saved model.
These metrics are separate from the historical notebook results.

In the verified Windows run, logistic regression reached 0.8045 accuracy and 0.7244 F1 on 179 held-out rows. The majority baseline reached 0.6145 accuracy. These figures describe one seeded split.

To use your own data, supply at least six examples of each outcome. The stratified split must leave at least five training examples per class so each validation fold can include both outcomes.

### Run the automated tests

After installing `requirements-baseline.txt` in the Python 3.12 environment above, run from the repository root:

```bash
python -B -m unittest discover -s tests -v
```

This is the same unit-test command used by the [baseline CI workflow](.github/workflows/baseline.yml) on Ubuntu and Windows. It discovers tests under `tests/`, including the checks in [`tests/test_baseline.py`](tests/test_baseline.py). The baseline evaluation command is separate from the test suite.

### Evaluation protocol

Both models share one fixed 80/20 split (seed 42). Five-fold cross-validation uses only the training part.

<details>
<summary>Evaluation protocol and verified Ubuntu run</summary>

The fixed stratified 80/20 split uses random seed 42. The training portion is evaluated with shuffled five-fold StratifiedKFold cross-validation (seed 42). Each logistic regression fold fits its own preprocessing pipeline. The held-out test portion is excluded from cross-validation.

| JSON field | Meaning |
| --- | --- |
| `cv_accuracy_mean` | Mean validation accuracy across five training folds |
| `cv_f1_mean` | Mean positive-class F1 across the five folds |
| `accuracy`, `f1` | Independent held-out classification metrics |
| `confusion_matrix` | Held-out counts, with class order 0, 1 |

Missing required columns, missing target values, and targets without both binary classes are rejected. The previously documented Windows metrics are historical held-out results, not newly measured cross-validation results. See the [CI workflow](.github/workflows/baseline.yml) for automated execution.

**Verified Ubuntu evaluation**

Source revision: [`7ad23ee`](https://github.com/amirnasresfahani01/titanic-ml-project/commit/7ad23ee4bc47c755b1badef3522e8b6f942b3047). The [Ubuntu CI job](https://github.com/amirnasresfahani01/titanic-ml-project/actions/runs/47938985561/job/147047144297) completed successfully on 2026-12-07; all four unit tests passed. 712 training rows; 179 held-out rows.

| Metric | Majority baseline | Logistic regression |
| --- | ---: | ---: |
| Mean CV accuracy | 0.6166 | 0.8020 |
| Mean CV F1 | 0.0000 | 0.7301 |
| Test accuracy | 0.6145 | 0.8045 |
| Test F1 | 0.0000 | 0.7244 |

These results describe a single historical dataset and fixed split, not prospective predictions. The F1 score uses the positive class. Results are recorded from the cited Ubuntu execution and may vary slightly across environments. See the run for evidence rather than treating this table as a live status indicator.

</details>

### Visual evaluation

![Verified baseline evaluation](assets/verified-baseline-evaluation.svg)

[Read the visual evaluation report](docs/verified-baseline-evaluation.md).

## Limitations

- One historical dataset and one fixed split. The metrics do not show how the model would perform elsewhere.
- The default 0.5 threshold missed 23 of 69 survivors. A different threshold would trade false negatives for false positives.
- The model describes associations in the passenger records, not causes of survival.

## Notebook archive

Five earlier [notebooks](notebooks/README.md) cover exploration, feature engineering and a comparison with random forest and gradient boosting. Their results are summarized in the [notebook archive](docs/notebook-archive.md).

**Author:** [Amir Nasr Esfahani](https://github.com/amirnasresfahani01) · [Citation](CITATION.cff)

The code is under the [MIT licence](LICENSE). The licence does not cover the passenger dataset in `data/`.
