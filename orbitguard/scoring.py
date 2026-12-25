from dataclasses import dataclass

import numpy as np

from orbitguard.config import TrainingConfig
from orbitguard.models import Autoencoder, Forecaster, predict
from orbitguard.preprocess import Normalizer, windows


@dataclass
class NeuralScores:
    actual: np.ndarray
    forecast: np.ndarray
    reconstruction: np.ndarray
    forecast_error: np.ndarray
    reconstruction_error: np.ndarray
    feature_errors: np.ndarray


def score_neural(
    raw: np.ndarray,
    normalized: np.ndarray,
    normalizer: Normalizer,
    forecaster: Forecaster,
    autoencoder: Autoencoder,
    config: TrainingConfig,
) -> NeuralScores:
    n = len(raw)
    w = config.window
    forecast = np.full(n, np.nan)
    reconstructed = np.full(n, np.nan)
    forecast_errors = np.full(n, np.nan)
    feature_errors = np.full((n, raw.shape[1]), np.nan)
    if n > w:
        frames = windows(normalized, w)
        predicted = predict(forecaster, frames[:-1], config.batch_size)[:, 0]
        decoded = predict(autoencoder, frames[1:], config.batch_size)[:, -1, :]
        forecast[w:] = normalizer.center[0] + normalizer.scale[0] * predicted
        reconstructed[w:] = normalizer.center[0] + normalizer.scale[0] * decoded[:, 0]
        forecast_errors[w:] = np.square(predicted - normalized[w:, 0])
        feature_errors[w:] = np.square(decoded - normalized[w:])
    observed = np.isfinite(raw[:, 0])
    forecast_errors[~observed] = np.nan
    feature_errors[~observed] = np.nan
    # Imputed command features must not supply anomaly evidence.
    feature_errors[~np.isfinite(raw)] = np.nan
    valid_reconstruction = np.isfinite(feature_errors).any(axis=1)
    reconstruction_errors = np.full(n, np.nan)
    reconstruction_errors[valid_reconstruction] = np.nanmean(
        feature_errors[valid_reconstruction],
        axis=1,
    )
    return NeuralScores(
        np.where(observed, raw[:, 0], np.nan),
        forecast,
        reconstructed,
        forecast_errors,
        reconstruction_errors,
        feature_errors,
    )
