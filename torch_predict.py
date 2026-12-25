"""Load the trained PyTorch model and predict an anime rating."""
import os
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import torch

from mlflow_config import BEST_MODEL_PATH, PREPROCESSOR_PATH
from torch_model import AnimeRatingNet
from torch_training import FEATURE_COLUMNS


def predict_rating_pytorch(anime_features: Dict[str, Any]) -> float:
    missing = [name for name in FEATURE_COLUMNS if name not in anime_features]
    if missing:
        raise ValueError("Missing prediction fields: " + ", ".join(missing))
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            "PyTorch model is missing. Run 'python torch_training.py' first."
        )

    frame = pd.DataFrame(
        [{name: anime_features[name] for name in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    transformed = preprocessor.transform(frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    tensor = torch.tensor(np.asarray(transformed), dtype=torch.float32)

    checkpoint = torch.load(BEST_MODEL_PATH, map_location="cpu", weights_only=True)
    model = AnimeRatingNet(checkpoint["input_size"], checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        prediction = float(model(tensor).item())
    return max(0.0, min(10.0, prediction))
