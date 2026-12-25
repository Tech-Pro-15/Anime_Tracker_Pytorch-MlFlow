"""Paths and names used by the Project 3 MLflow workflow."""
import os

RESULTS_DIR = "results"
BEST_MODEL_DIR = "models"
TRACKING_DIR = "mlruns"
EXPERIMENT_NAME = "Anime_Rating_PyTorch_Experiments"
BEST_MODEL_PATH = os.path.join(BEST_MODEL_DIR, "anime_rating_pytorch.pth")
PREPROCESSOR_PATH = os.path.join(BEST_MODEL_DIR, "anime_rating_preprocessor.joblib")
METRICS_PATH = os.path.join(RESULTS_DIR, "pytorch_evaluation_metrics.json")
MODEL_INFO_PATH = os.path.join(RESULTS_DIR, "pytorch_model_info.json")
