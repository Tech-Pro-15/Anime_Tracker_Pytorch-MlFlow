"""Train, tune, evaluate, and track a PyTorch model with MLflow.

Run after the existing ETL pipeline has populated anime_tracker.db:
    python torch_training.py
"""
import json
import os
import random
import sqlite3
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from optuna_tuning import run_optuna_tuning

from config import settings
from load import TABLE_NAME
from mlflow_config import (
    BEST_MODEL_DIR, BEST_MODEL_PATH, EXPERIMENT_NAME, METRICS_PATH,
    MODEL_INFO_PATH, PREPROCESSOR_PATH, RESULTS_DIR, TRACKING_DIR,
)
from torch_model import AnimeRatingNet

NUMERIC_FEATURES = ["year", "num_episodes", "genre_count", "studio_count"]
CATEGORICAL_FEATURES = ["season", "genres", "studios"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "mean"
RANDOM_SEED = 42

# Optuna performs a small, reproducible search across 10 trials.
OPTUNA_TRIALS = 10


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(db_path: str) -> pd.DataFrame:
    """Load the already-cleaned Project 2 table and prepare supervised rows."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database '{db_path}' not found. Run 'python main.py' first."
        )
    with sqlite3.connect(db_path) as connection:
        try:
            frame = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", connection)
        except Exception as exc:
            raise RuntimeError(
                f"Table '{TABLE_NAME}' is unavailable. Run the existing ETL first."
            ) from exc

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Missing database columns: " + ", ".join(missing))

    # Use one row per anime so repeated seasonal appearances do not leak
    # between the training and held-out test partitions.
    if "id" in frame.columns:
        frame = frame.drop_duplicates(subset=["id"], keep="last")
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    frame = frame.dropna(subset=[TARGET_COLUMN]).copy()

    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].fillna("Unknown").astype(str)
        frame[column] = frame[column].replace("", "Unknown")

    if len(frame) < 20:
        raise ValueError(
            f"Only {len(frame)} usable rated anime records were found. "
            "Collect more records before training."
        )
    return frame[FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)


def create_preprocessor() -> ColumnTransformer:
    """Fit-safe preprocessing: numeric scaling and categorical one-hot encoding."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def as_tensors(x: Any, y: pd.Series) -> Tuple[torch.Tensor, torch.Tensor]:
    dense = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    x_tensor = torch.tensor(dense, dtype=torch.float32)
    y_tensor = torch.tensor(y.to_numpy(dtype=np.float32).reshape(-1, 1))
    return x_tensor, y_tensor


def train_one_model(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_validation: torch.Tensor,
    y_validation: torch.Tensor,
    config: Dict[str, Any],
) -> Tuple[AnimeRatingNet, float]:
    """Train one candidate and return its validation MAE."""
    model = AnimeRatingNet(x_train.shape[1], config["hidden_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_function = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=config["batch_size"],
        shuffle=True,
    )

    for _epoch in range(config["epochs"]):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(x_validation).cpu().numpy().ravel()
    actual = y_validation.cpu().numpy().ravel()
    validation_mae = float(mean_absolute_error(actual, predictions))
    return model, validation_mae


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, Any]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
    }


def run_training(db_path: str = settings.db_path) -> Dict[str, Any]:
    """Tune candidates on validation data, test once, and log the final model."""
    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    os.makedirs(TRACKING_DIR, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = load_dataset(db_path)
    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(float)

    # The test partition is held aside before tuning and is never used to
    # choose hyperparameters.
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_SEED
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_full, y_train_full, test_size=0.20, random_state=RANDOM_SEED
    )

    preprocessor = create_preprocessor()
    x_train_processed = preprocessor.fit_transform(x_train)
    x_validation_processed = preprocessor.transform(x_validation)
    x_test_processed = preprocessor.transform(x_test)

    train_x, train_y = as_tensors(x_train_processed, y_train)
    validation_x, validation_y = as_tensors(x_validation_processed, y_validation)
    test_x, test_y = as_tensors(x_test_processed, y_test)

    print(f"Usable records: {len(data)}")
    print(f"Train: {len(train_x)} | Validation: {len(validation_x)} | Test: {len(test_x)}")
    print(f"MLflow tracking folder: {os.path.abspath(TRACKING_DIR)}")

    # Each Optuna trial trains one model and is recorded as its own MLflow run.
    def objective(trial: Any) -> float:
        set_seed()
        config = {
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 96, 128]),
            "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.01, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "epochs": trial.suggest_int("epochs", 50, 120, step=10),
        }
        with mlflow.start_run(run_name=f"optuna_trial_{trial.number + 1}"):
            mlflow.log_params(config)
            mlflow.log_param("model_type", "PyTorch feed-forward regression")
            mlflow.log_param("tuning_tool", "Optuna")
            mlflow.log_param("optuna_trial_number", trial.number + 1)
            mlflow.log_param("input_features", len(FEATURE_COLUMNS))
            mlflow.log_param("training_records", len(train_x))
            _, validation_mae = train_one_model(
                train_x, train_y, validation_x, validation_y, config
            )
            mlflow.log_metric("validation_mae", validation_mae)
            mlflow.log_metric("validation_records", len(validation_x))
            print(
                f"Optuna trial {trial.number + 1}/{OPTUNA_TRIALS}: "
                f"validation MAE = {validation_mae:.4f}"
            )
        return validation_mae

    study = run_optuna_tuning(objective, n_trials=OPTUNA_TRIALS)
    best_config = dict(study.best_params)
    best_validation_mae = float(study.best_value)
    print("Best Optuna parameters:", best_config)
    print(f"Best validation MAE: {best_validation_mae:.4f}")

    # Refit the selected configuration using train + validation records.
    # The preprocessor is also refitted on train + validation only.
    x_development = pd.concat([x_train, x_validation], axis=0)
    y_development = pd.concat([y_train, y_validation], axis=0)
    final_preprocessor = create_preprocessor()
    development_processed = final_preprocessor.fit_transform(x_development)
    final_test_processed = final_preprocessor.transform(x_test)
    development_x, development_y = as_tensors(development_processed, y_development)
    final_test_x, final_test_y = as_tensors(final_test_processed, y_test)

    final_model = AnimeRatingNet(development_x.shape[1], best_config["hidden_size"])
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_config["learning_rate"])
    loss_function = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(development_x, development_y),
        batch_size=best_config["batch_size"],
        shuffle=True,
    )
    for _epoch in range(best_config["epochs"]):
        final_model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(final_model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

    final_model.eval()
    with torch.no_grad():
        test_predictions = final_model(final_test_x).cpu().numpy().ravel()
    test_actual = final_test_y.cpu().numpy().ravel()
    test_metrics = calculate_metrics(test_actual, test_predictions)

    # Persist local files for the Streamlit app and for reproducible reruns.
    torch.save({
        "state_dict": final_model.state_dict(),
        "input_size": int(development_x.shape[1]),
        "hidden_size": int(best_config["hidden_size"]),
    }, BEST_MODEL_PATH)
    joblib.dump(final_preprocessor, PREPROCESSOR_PATH)

    model_info = {
        "experiment_name": EXPERIMENT_NAME,
        "tracking_uri": os.path.abspath(TRACKING_DIR),
        "best_parameters": best_config,
        "best_validation_mae": best_validation_mae,
        "test_metrics": test_metrics,
        "training_records": int(len(development_x)),
        "test_records": int(len(final_test_x)),
        "model_file": BEST_MODEL_PATH,
        "preprocessor_file": PREPROCESSOR_PATH,
        "model_type": "PyTorch feed-forward neural network",
        "target": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
    }
    with open(MODEL_INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(model_info, file, indent=2)

    # The final MLflow run records the selected configuration, held-out test
    # metrics, serialized PyTorch model, preprocessing object, and metadata.
    with mlflow.start_run(run_name="final_selected_model"):
        mlflow.log_params(best_config)
        mlflow.log_param("model_type", "PyTorch feed-forward regression")
        mlflow.log_param("selected_by", "Optuna lowest validation MAE")
        mlflow.log_param("optuna_trials", OPTUNA_TRIALS)
        mlflow.log_param("training_records", len(development_x))
        mlflow.log_param("test_records", len(final_test_x))
        mlflow.log_metric("best_validation_mae", best_validation_mae)
        for metric_name, metric_value in test_metrics.items():
            if metric_value is not None:
                mlflow.log_metric(f"test_{metric_name}", metric_value)
        example_input = development_x[:1].detach().cpu().numpy()
        signature = infer_signature(
            example_input,
            final_model(development_x[:1]).detach().cpu().numpy(),
        )
        mlflow.pytorch.log_model(
            final_model,
            artifact_path="pytorch_model",
            signature=signature,
            input_example=example_input,
        )
        mlflow.log_artifact(PREPROCESSOR_PATH, artifact_path="preprocessing")
        mlflow.log_artifact(MODEL_INFO_PATH, artifact_path="metadata")

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)

    print("\n===== PROJECT 3 TEST RESULTS =====")
    for name, value in test_metrics.items():
        print(f"{name.upper()}: {value}")
    print("Selected parameters:", best_config)
    print("Final model saved:", BEST_MODEL_PATH)
    print("MLflow experiment:", EXPERIMENT_NAME)
    print("Open the MLflow UI using: mlflow ui --backend-store-uri ./mlruns")

    return model_info


if __name__ == "__main__":
    run_training()
