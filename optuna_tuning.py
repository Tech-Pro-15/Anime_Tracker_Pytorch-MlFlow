"""Small Optuna helper for selecting PyTorch hyperparameters."""
from typing import Any, Callable, Dict

import optuna


def run_optuna_tuning(
    objective: Callable[[optuna.Trial], float],
    n_trials: int = 10,
) -> optuna.Study:
    """Run a reproducible, student-sized search and return the completed study."""
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name="anime_rating_pytorch_tuning",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study
