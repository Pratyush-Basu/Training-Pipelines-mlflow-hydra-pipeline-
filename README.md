# Training-Pipelines-ML

A clean, configurable training pipeline that loads datasets (CSV or sklearn built-ins), performs robust data cleaning (duplicate/missing/outlier handling), preprocessing (imputation, scaling, encoding), , imbalance handling (SMOTE), trains models (with optional GridSearchCV), evaluates and logs everything with MLflow. Built to be configurable with Hydra and easy to extend.

## Key features

Load custom CSVs or sklearn datasets (iris, california_housing, diabetes).

Duplicate removal and safe handling of missing values.

Optional outlier detection/removal (IQR, safe with missing values).

Preprocessing pipeline:

Numeric: median imputation → StandardScaler

Categorical: most-frequent imputation → OneHotEncoder

Binary-numeric columns automatically treated as categorical

Imbalance handling (SMOTE) applied only to training data and triggered automatically when class ratio is below a threshold.

Config-driven (Hydra), with MLflow logging and traces enabled.

Repo layout (important files)
src/
  data/
    load_data.py        # load_dataset(cfg.dataset)
  preprocessing/
    preprocess.py       # preprocess_data(X_train, X_test, y_train, task_type, ...)
  models/
    train_model.py      # get_model_instance(), train_model()
  evaluation/
    evaluate.py         # evaluate_model()
  train.py              # main script (Hydra + MLflow orchestration)
configs/
  cons.yaml             # main config (dataset, model, training, preprocess flags)
README.md

Quick setup

Create & activate a virtual environment (recommended):

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows


Install dependencies:

pip install -r requirements.txt
# or, if you don't have requirements.txt:
pip install numpy pandas scikit-learn hydra-core mlflow imbalanced-learn matplotlib seaborn

Configuration (example)

Place dataset/model flags in configs/cons.yaml (or override from CLI). Example dataset section:

dataset:
  # use one or the other:
  # path: "data/mydata.csv"
  name: "custom"         # use "iris" | "california_housing" | "diabetes" or leave to use `path`
  target: "label"        # required only for custom CSV
  type: "classification" # or "regression"
  test_size: 0.2
  random_state: 42
  handle_outliers: true


Preprocessing flags (add to config or pass from CLI):

preprocess:
  imbalance:
    method: "smote"           # "smote" or "none"
    threshold: 0.7            # apply when minority/majority < threshold

## How to run

From project root, run training with Hydra config:

python src/train.py


Override config values from the command line, e.g.:

# use iris dataset & disable grid search
python src/train.py dataset.name=iris dataset.type=classification train.search.enabled=false preprocess.feature_selection=false


If you use a CSV:

python src/train.py dataset.path="data/mydata.csv" dataset.target="target_col" dataset.type=classification


## To view MLflow UI:

mlflow ui
# open http://localhost:5000

Pipeline flow (high level)

load_dataset(cfg.dataset)

Load CSV or sklearn dataset.

Drop exact duplicate rows.

Optionally remove outliers (IQR by default).

Split into X_train, X_test, y_train, y_test (use stratify for classification).

Label-encode y for classification if necessary.

preprocess_data(X_train, X_test, y_train, task_type, ...)

Detect numeric/categorical features (move binary-numeric to categorical).

Fit ColumnTransformer:

Numeric pipeline: SimpleImputer(strategy="median") → StandardScaler

Categorical pipeline: SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")

Transform train & test with fitted preprocessor.

Imbalance handling (SMOTE) — applied only to X_train & y_train_processed, based on class ratio threshold. Returns X_train_proc, X_test_proc, y_train_proc, preprocessor.

Model creation and training

get_model_instance() picks model by config.

Optionally GridSearchCV using X_train_proc, y_train_proc.

Train the final model on processed (and resampled if applicable) training data.

## Evaluation

Evaluate on X_test_proc, y_test (test is never resampled).

Log metrics, figures (confusion matrix, ROC) and model to MLflow.

Important rules & gotchas (read carefully)

Never apply SMOTE or any resampling on the test set. Only on training data.

Imputation must be learned from training data and then applied to test. SimpleImputer is fit on X_train via the pipeline and then transform is called on test.

If you apply SMOTE, the sizes of X_train and y_train will change. Always use the post-processed labels (y_train_proc) for:

GridSearchCV training

model.fit()

computing training metrics (accuracy on training set)

## Common errors you may encounter and fixes:

ValueError: not enough values to unpack (expected 5, got 4)
Fix: ensure the number of returned values from preprocess_data and the unpacking in train.py match. Recommended return: X_train_proc, X_test_proc, y_train_proc, preprocessor.

ValueError: Found input variables with inconsistent numbers of samples: [47338, 30039]
Fix: you passed mismatched X and y to a fitting function (e.g., GridSearchCV.fit(X_train_proc, y_train) where y_train is the old un-resampled vector). Use y_train_proc returned by preprocessing.

Found input variables with inconsistent numbers of samples when calculating accuracy: ensure y_train_pred was produced from the same X_train_proc you trained on, and compare it to the matching y_train_proc.

Outlier detection with missing values: the pipeline uses a temporary median fill during threshold computation to avoid NaN issues, while keeping the original NaNs for the imputer step later.

In train.py, call preprocess with flags (example snippet):

X_train_proc, X_test_proc, y_train_proc, preprocessor = preprocess_data(
    X_train, X_test, y_train,
    task_type=task_type,
    feature_selection=cfg.preprocess.feature_selection,
    imbalance_method=cfg.preprocess.imbalance.method,
    imbalance_threshold=cfg.preprocess.imbalance.threshold
)


## Tips for model development

Start with no feature selection and no resampling to get a baseline.

Tree models (RandomForest, Gradient Boosting) often require less feature selection; they handle irrelevant features better.

Log everything to MLflow: parameters, metrics, confusion matrix/ROC, and the model artifact.

## Troubleshooting checklist

Are you passing y_train_proc (not y_train) to GridSearch/fit after SMOTE? 

Are you using the same X (X_train_proc) for both model.fit() and model.predict() for training metrics?

Does preprocess_data return the same number of outputs you unpack in train.py?

Did you forget to set dataset.target when using a custom CSV? (config error)

Extending the pipeline

Add new sklearn datasets in load_data.py.

Add custom feature engineering module (e.g., feature_engineering.py) and call it in load_dataset() before preprocessing.

Add new imbalance techniques (RandomUnderSampler, SMOTE variants) by adding options in config and implementing selection logic in preprocess_data.

Add richer logging to MLflow (e.g., pre/post class distribution).

Author / Contact

Author: Pratyush Basu
Contact: basupratyush76@gmail.com

For questions / help: open an issue in the repo or message the maintainer.

## Others

![PyPI version](https://img.shields.io/pypi/v/Training-Pipelines.svg)
[![Documentation Status](https://readthedocs.org/projects/Training-Pipelines/badge/?version=latest)](https://Training-Pipelines.readthedocs.io/en/latest/?version=latest)

Reusable machine learning training pipeline with Hydra configs, cross-validation, and MLflow logging.

* PyPI package: https://pypi.org/project/Training-Pipelines/
* Free software: MIT License
* Documentation: https://Training-Pipelines.readthedocs.io.

## Credits

This package was created with [Cookiecutter](https://github.com/audreyfeldroy/cookiecutter) and the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) project template.
