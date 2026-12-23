# Titanic Survival Prediction

[Portfolio](https://amirnasresfahani01.github.io/amirnasresfahani01/) · [Interactive report](https://amirnasresfahani01.github.io/amirnasresfahani01/report-5.html) · [Download PDF](docs/project-report.pdf)

Compare logistic regression with a majority-class prediction using seven passenger features from the Titanic dataset.

[![Automated checks](https://github.com/amirnasresfahani01/titanic-ml-project/actions/workflows/baseline.yml/badge.svg?branch=main)](https://github.com/amirnasresfahani01/titanic-ml-project/actions/workflows/baseline.yml)

[Run locally](#run-the-classification-baseline) · [Evaluation protocol](#evaluation-protocol) · [Full report](docs/verified-baseline-evaluation.md) · [Notebook archive](#notebook-archive)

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

Supply at least six examples of each outcome. The stratified split must leave at least five training examples per class so each validation fold can include both outcomes.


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

### Run the automated tests

After installing `requirements-baseline.txt` in the Python 3.12 environment above, run from the repository root:

```bash
python -B -m unittest discover -s tests -v
```

This is the same unit-test command used by the [baseline CI workflow](.github/workflows/baseline.yml) on Ubuntu and Windows. It discovers tests under `tests/`, including the checks in [`tests/test_baseline.py`](tests/test_baseline.py). The baseline evaluation command is separate from the test suite.

### Evaluation protocol

The fixed stratified 80/20 split uses random seed 42. The training portion is evaluated with shuffled five-fold StratifiedKFold cross-validation (seed 42). Each logistic regression fold fits its own preprocessing pipeline. The held-out test portion is excluded from cross-validation.

| JSON field | Meaning |
| --- | --- |
| `cv_accuracy_mean` | Mean validation accuracy across five training folds |
| `cv_f1_mean` | Mean positive-class F1 across the five folds |
| `accuracy`, `f1` | Independent held-out classification metrics |
| `confusion_matrix` | Held-out counts, with class order 0, 1 |

Missing required columns, missing target values, and targets without both binary classes are rejected. The previously documented Windows metrics are historical held-out results, not newly measured cross-validation results. See the [CI workflow](.github/workflows/baseline.yml) for automated execution.

### Verified Ubuntu evaluation

Source revision: [`7ad23ee`](https://github.com/amirnasresfahani01/titanic-ml-project/commit/7ad23ee4bc47c755b1badef3522e8b6f942b3047). The [Ubuntu CI job](https://github.com/amirnasresfahani01/titanic-ml-project/actions/runs/47938985561/job/147047144297) completed successfully on 2026-12-07; all four unit tests passed. 712 training rows; 179 held-out rows.

| Metric | Majority baseline | Logistic regression |
| --- | ---: | ---: |
| Mean CV accuracy | 0.6166 | 0.8020 |
| Mean CV F1 | 0.0000 | 0.7301 |
| Test accuracy | 0.6145 | 0.8045 |
| Test F1 | 0.0000 | 0.7244 |

These results describe a single historical dataset and fixed split, not prospective predictions. The F1 score uses the positive class. Results are recorded from the cited Ubuntu execution and may vary slightly across environments. See the run for evidence rather than treating this table as a live status indicator.

### Visual evaluation

![Verified baseline evaluation](assets/verified-baseline-evaluation.svg)

[Read the visual evaluation report](docs/verified-baseline-evaluation.md).

## Notebook archive

<details>
<summary>Explore historical models, figures and notebook instructions</summary>

These earlier experiments use a separate workflow. Use the commands above to reproduce the baseline.

## Project Preview

![Correlation matrix for the Titanic dataset](assets/Correlation%20Matrix.png)

This project demonstrates a complete end-to-end data science workflow using the Titanic dataset. The objective is to build and evaluate machine learning models that predict whether a passenger survived the Titanic disaster.

The project follows a structured machine learning pipeline including data understanding, exploratory data analysis (EDA), feature engineering, baseline modeling, model comparison, and evaluation.

---

## Key Features

- Complete end-to-end machine learning workflow
- Exploratory Data Analysis (EDA) with visualizations
- Feature engineering including family size and passenger title
- Baseline model using Logistic Regression
- Comparison of multiple machine learning models
- Model evaluation using confusion matrix and classification report

---


## Project Workflow

The workflow of this project follows a standard data science process:

1. Data Understanding  
2. Exploratory Data Analysis (EDA)  
3. Feature Engineering  
4. Baseline Model (Logistic Regression)  
5. Model Comparison  
6. Model Evaluation  

---

## Dataset

The dataset used in this project is the Titanic dataset, which contains information about passengers such as:

- Passenger class (pclass)
- Age
- Gender
- Number of siblings/spouses aboard
- Number of parents/children aboard

The target variable is:
survived

which indicates whether a passenger survived the Titanic disaster.

---

## Project Structure
```text
titanic-ml-project
│
├── assets
│   └── Correlation Matrix.png
│
├── data
│   └── titanic.csv
│
├── models
│   └── titanic_model.pkl
│
├── notebooks
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_model.ipynb
│   └── 05_model_comparison.ipynb
│
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── load_data.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
│
├── README.md
└── requirements.txt
```

## Notebooks Overview

### 01_data_understanding
This notebook performs the initial exploration of the dataset including dataset structure, missing values, and summary statistics.

### 02_eda
This notebook contains exploratory data analysis using visualizations to better understand relationships between variables and survival rates.

### 03_feature_engineering
New features are created to improve the dataset, including:

- `family_size`
- `is_alone`
- `title` extracted from passenger names

These engineered features help capture patterns that may influence survival.

### 04_baseline_model
This notebook builds a baseline machine learning model using Logistic Regression.

Steps included:
- Feature selection
- Data preprocessing
- Train-test split
- Model training
- Model evaluation

### 05_model_comparison
This notebook compares multiple machine learning models including:

- Logistic Regression
- Random Forest
- Gradient Boosting

Models are evaluated using accuracy and additional classification metrics.

---

## Machine Learning Models

The following models were tested in this project:

- Logistic Regression (baseline model)
- Random Forest
- Gradient Boosting

Each model is trained on the training dataset and evaluated on the test dataset.

---

## Model Evaluation

Model performance is evaluated using the following metrics:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-score

These metrics provide a more detailed understanding of model performance beyond simple accuracy.

---

## Feature Engineering

Several features were engineered to improve model performance:

- **family_size** = sibsp + parch + 1  
- **is_alone** = indicates whether the passenger was traveling alone  
- **title** extracted from passenger names  

These features help capture demographic and social patterns that influence survival probability.

## Results

Historical notebook comparison (rounded accuracy):

| Model | Accuracy |
|------|---------|
| Logistic Regression | 0.81 |
| Random Forest | 0.79 |
| Gradient Boosting | 0.81 |

Logistic Regression and Gradient Boosting tied at the reported two-decimal accuracy. These historical notebook results are separate from the reproducible baseline below.

---

## How to Run the Project

1. Clone the repository
https://github.com/amirnasresfahani01/titanic-ml-project.git

2. Navigate to the project folder
cd titanic-ml-project

3. Install dependencies
pip install -r requirements.txt

4. Run the notebooks in order:
01_data_understanding
02_eda
03_feature_engineering
04_baseline_model
05_model_comparison

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Future Improvements

Possible improvements for this project include:

- Hyperparameter tuning
- Cross-validation
- More advanced feature engineering
- Testing additional machine learning models

---

## Author

Amir Nasr Esfahani

This project is part of my learning journey in data science and machine learning.

</details>
