# Defer evaluation of type annotations until runtime; enables modern syntax like
# `dict[str, Any] | None` cleanly across Python versions.
from __future__ import annotations

from typing import Any

# Core MLflow API for experiments, runs, parameters, metrics, tags, and pyfunc loading
import mlflow

# Scikit-learn flavor for saving and loading scikit-learn estimators with MLflow metadata
import mlflow.sklearn

# Optuna library for hyperparameter optimization studies and trial sampling
import optuna
import pandas as pd
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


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


def sample_logistic_params(trial: optuna.Trial, seed: int = 8888) -> dict[str, Any]:
  """Define the hyperparameter search space for an Optuna trial."""
  # Sample inverse regularization strength `C` on a log scale (smaller = stronger regularization)
  c_value = trial.suggest_float("C", 1e-3, 1e2, log=True)

  # Sample discrete solver and class-weighting options for this trial
  solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear"])
  class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])

  # Sample maximum solver iterations in steps of 200 to allow convergence
  max_iter = trial.suggest_int("max_iter", 200, 2000, step=200)

  # Return the full parameter dictionary used to instantiate LogisticRegression
  return {
      "C": c_value,
      "solver": solver,
      "class_weight": class_weight,
      "max_iter": max_iter,
      "random_state": seed,
  }


def run_tuning_experiment(
    experiment_name: str = "MLflow Iris Classification",
    parent_run_name: str = "optuna_logistic_regression_tuning",
    n_trials: int = 25,
    cv_splits: int = 5,
    test_size: float = 0.2,
    split_seed: int = 42,
    model_seed: int = 8888,
) -> None:
  """Tune LogisticRegression with Optuna, log trials in MLflow, and evaluate the best model."""
  # Activate the named experiment in MLflow (creates it if it does not exist yet)
  mlflow.set_experiment(experiment_name)

  # Prepare train/test splits once; `x_test` and `y_test` stay held out until the end
  x_train, x_test, y_train, y_test, feature_names = load_and_split_data(
      test_size=test_size, random_state=split_seed
  )

  # Use stratified k-fold CV on the training set so each trial is scored fairly
  cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=split_seed)

  # Parent MLflow run groups all Optuna trial runs and stores the final winning model
  with mlflow.start_run(run_name=parent_run_name):
    # Log tuning configuration and seeds on the parent run
    mlflow.log_params({
        "n_trials": n_trials,
        "cv_splits": cv_splits,
        "test_size": test_size,
        "split_seed": split_seed,
        "model_seed": model_seed,
    })

    # Tag the parent run so tuning runs are easy to filter in the MLflow UI
    mlflow.set_tags({
        "model_family": "LogisticRegression",
        "dataset": "iris",
        "optimizer": "optuna",
        "stage": "tuning",
    })

    def objective(trial: optuna.Trial) -> float:
      # Draw candidate hyperparameters for this Optuna trial
      trial_params = sample_logistic_params(trial, seed=model_seed)

      # Log each trial as a nested MLflow run so every hyperparameter combination is traceable
      with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.log_params(trial_params)

        # Evaluate the estimator across CV folds on `x_train` / `y_train` only
        estimator = LogisticRegression(**trial_params)
        cv_scores = cross_val_score(
            estimator,
            x_train,
            y_train,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=-1,
        )
        mean_cv_f1 = float(cv_scores.mean())

        # Record the trial's mean CV score in MLflow and return it to Optuna
        mlflow.log_metric("cv_f1_weighted", mean_cv_f1)
        return mean_cv_f1

    # Create an Optuna study that maximizes weighted F1 using seeded TPE sampling
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=split_seed),
    )

    # Run `n_trials` iterations of `objective(trial)` and update Optuna's search model
    study.optimize(objective, n_trials=n_trials)

    # Combine fixed model seed with Optuna's best trial parameters
    best_params: dict[str, Any] = {
        **study.best_params,
        "random_state": model_seed,
    }

    # Log the winning hyperparameters and best CV score on the parent run
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_metric("best_cv_f1_weighted", float(study.best_value))

    # Fit the winning model on the full training split and evaluate on held-out test data
    best_model = LogisticRegression(**best_params)
    best_model.fit(x_train, y_train)

    test_predictions = best_model.predict(x_test)
    test_metrics = evaluate_predictions(y_test, test_predictions)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    # Log the final tuned scikit-learn model artifact under the parent run
    model_info = mlflow.sklearn.log_model(
        sk_model=best_model,
        name="best_iris_model",
    )

    # Reload via `pyfunc` to verify artifact serialization and run test predictions
    loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    reloaded_predictions = loaded_model.predict(x_test)

    # Build a DataFrame comparing test features, ground truth, and reloaded predictions
    results_df = x_test.copy()
    results_df.columns = feature_names
    results_df["actual_class"] = y_test.values
    results_df["predicted_class"] = reloaded_predictions

    # Print summary metrics and a sample preview of test predictions
    print(f"\nBest CV weighted F1: {study.best_value:.4f}")
    print(f"Best params: {best_params}")
    print(f"Test metrics: {test_metrics}")
    print("\nSample predictions from reloaded best MLflow pyfunc model:")
    print(results_df.head(4))


# Execute tuning only when the script is run directly as the main program
if __name__ == "__main__":
  run_tuning_experiment()