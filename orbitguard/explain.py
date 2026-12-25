import numpy as np

from orbitguard.models import Forecaster, predict


def feature_name(index: int) -> str:
    return "Telemetry target" if index == 0 else f"Command feature {index}"


def reconstruction_contributors(errors: np.ndarray, limit: int = 5) -> list[dict]:
    """Rank feature residuals by share of the endpoint reconstruction score."""
    observed = np.flatnonzero(np.isfinite(errors))
    indices = observed[np.argsort(-errors[observed], kind="stable")[:limit]]
    total = float(np.nansum(errors))
    return [
        {
            "feature": feature_name(index),
            "squared_residual": float(errors[index]),
            "share": float(errors[index] / total) if total else 0.0,
        }
        for index in indices
    ]


def forecast_contributors(
    model: Forecaster,
    history: np.ndarray,
    target: float,
    limit: int = 5,
) -> list[dict]:
    """Measure absolute changes in residual when a feature history is set to its train median."""
    width = history.shape[1]
    variants = np.repeat(history[None], width + 1, axis=0)
    for index in range(width):
        variants[index + 1, :, index] = 0.0
    forecasts = predict(model, variants, batch_size=128)[:, 0]
    residual = np.abs(forecasts - target)
    changes = residual[1:] - residual[0]
    magnitudes = np.abs(changes)
    total = float(magnitudes.sum())
    if total == 0:
        return []
    return [
        {
            "feature": feature_name(index),
            "residual_change": float(changes[index]),
            "share": float(magnitudes[index] / total),
        }
        for index in np.argsort(-magnitudes, kind="stable")[:limit]
    ]
