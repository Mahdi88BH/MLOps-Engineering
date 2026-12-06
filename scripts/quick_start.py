# Defer evaluation of type annotations until runtime; enables modern syntax like
# `dict[str, Any] | None` cleanly across Python versions.
from __future__ import annotations

from typing import Any

# Core MLflow API for experiments, runs, parameters, metrics, tags, and pyfunc loading
import mlflow

# Scikit-learn flavor for saving and loading scikit-learn estimators with MLflow metadata
import mlflow.sklearn
import pandas as pd
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def load_and_split_data(
    test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
  """Load the Iris dataset with feature names and split into train and test sets."""
  # Load Iris as pandas objects (`as_frame=True`) so feature columns and Series indices stay intact
  iris = datasets.load_iris(as_frame=True)
  features_df: pd.DataFrame = iris.data
  target_series: pd.Series = iris.target
  feature_names: list[str] = list(iris.feature_names)

  # Split into training and test subsets (`test_size=0.2` -> 20% test, 80% train).
  # `random_state` makes the shuffle repeatable, and `stratify=target_series` preserves
  # the exact class distribution across both splits.
  x_train, x_test, y_train, y_test = train_test_split(
      features_df,
      target_series,
      test_size=test_size,
      random_state=random_state,
      stratify=target_series,
  )
  return x_train, x_test, y_train, y_test, feature_names


def evaluate_predictions(
    y_true: pd.Series, y_pred: Any
) -> dict[str, float]:
  """Compute standard multi-class classification metrics."""
  # Iris has three target classes (0, 1, 2). Using `average="weighted"` computes each
  # metric per class and averages them weighted by each class's true support count.
  # `zero_division=0` prevents warnings/errors if a predicted class has zero samples.
  return {
      "accuracy": float(accuracy_score(y_true, y_pred)),
      "precision_weighted": float(
          precision_score(y_true, y_pred, average="weighted", zero_division=0)
      ),
      "recall_weighted": float(
          recall_score(y_true, y_pred, average="weighted", zero_division=0)
      ),
      "f1_weighted": float(
          f1_score(y_true, y_pred, average="weighted", zero_division=0)
      ),
  }


def run_experiment(
    experiment_name: str = "MLflow Iris Classification",
    run_name: str = "logistic_regression_baseline",
    params: dict[str, Any] | None = None,
    test_size: float = 0.2,
    split_seed: int = 42,
) -> None:
  """Train a LogisticRegression model, track parameters/metrics/model in MLflow, and verify inference."""
  # Use caller-supplied hyperparameters if provided; otherwise fall back to baseline defaults.
  # (`or` works here because an empty dict `{}` would otherwise be falsy—pass explicit kwargs if needed.)
  model_params: dict[str, Any] = params or {
      "solver": "lbfgs",
      "max_iter": 1000,
      "random_state": 8888,
  }

  # Activate the named experiment in MLflow (creates it if it does not exist yet).
  # All subsequent runs in this function will be grouped under this experiment.
  mlflow.set_experiment(experiment_name)

  # Enable MLflow autologging before training so supported libraries (such as scikit-learn)
  # automatically capture estimator parameters, training metrics, model signatures, and the
  # fitted model artifact without requiring manual log_param / log_model calls for those items.
  # You can pass options such as log_input_examples=True or exclusive=False to tune behavior.
  # mlflow.sklearn.autolog(log_input_examples=True)

  # Prepare train/test splits once before starting the MLflow run
  x_train, x_test, y_train, y_test, feature_names = load_and_split_data(
      test_size=test_size, random_state=split_seed
  )

  # Start a tracked MLflow run context manager. Because `run_id` is omitted, MLflow
  # assigns a new unique `run_id` on every execution, and automatically closes/ends the
  # run when exiting the `with` block (even if an error occurs).
  with mlflow.start_run(run_name=run_name) as active_run:

    # Log both model hyperparameters and dataset split settings as run parameters
    # so every run records exact inputs used to generate its results.
    mlflow.log_params({
        **model_params,
        "test_size": test_size,
        "split_seed": split_seed,
    })

    # Instantiate and fit the LogisticRegression classifier on the training split only
    model = LogisticRegression(**model_params)
    model.fit(x_train, y_train)

    # Persist the trained scikit-learn model to MLflow's artifact store along with
    # `MLmodel` metadata and dependency specifications; `model_info.model_uri` points to it.
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="iris_model",
    )

    # Run inference on the held-out test features and compute multi-class metrics
    test_predictions = model.predict(x_test)
    metrics = evaluate_predictions(y_test, test_predictions)

    # Log all computed metrics in one call to MLflow's tracking store
    mlflow.log_metrics(metrics)

    # Attach key-value tags for human-readable filtering, grouping, and run annotations
    mlflow.set_tags({
        "model_family": "LogisticRegression",
        "dataset": "iris",
        "stage": "baseline",
    })

    # Reload the persisted model via MLflow's generic `pyfunc` wrapper to verify that
    # the saved artifact can be loaded and executed independently of the in-memory `model`.
    loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    reloaded_predictions = loaded_model.predict(x_test)

    # Build a side-by-side DataFrame of test features, ground truth, and reloaded predictions
    results_df = x_test.copy()
    results_df.columns = feature_names
    results_df["actual_class"] = y_test.values
    results_df["predicted_class"] = reloaded_predictions

    # Print a quick preview (first 4 rows) to stdout
    print("\nSample predictions from reloaded MLflow pyfunc model:")
    print(results_df.head(4))


# Execute the experiment only when the script is run directly as the main program,
# not when its functions are imported by another module or test suite.
if __name__ == "__main__":
  run_experiment()