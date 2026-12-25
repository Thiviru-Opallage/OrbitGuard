import json
import os
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from statsmodels.robust.scale import mad

from orbitguard.alerts import alert_trace, calibrate
from orbitguard.checkpoint import Detector
from orbitguard.config import TrainingConfig
from orbitguard.data import catalog, load_split
from orbitguard.evaluation import evaluate
from orbitguard.models import Autoencoder, Forecaster, fit_network
from orbitguard.preprocess import Normalizer, split_training, windows
from orbitguard.scoring import score_neural

METHODS = ("forecast", "autoencoder", "robust_mad", "isolation_forest", "persistence")


def baseline_scores(raw, values, forest, mad_scale, config, warmup):
    scores = {
        "robust_mad": np.abs(values[:, 0]) / mad_scale,
        "isolation_forest": -forest.score_samples(values),
        "persistence": np.r_[np.nan, np.square(np.diff(values[:, 0]))],
    }
    for score in scores.values():
        score[~np.isfinite(raw[:, 0])] = np.nan
        if warmup:
            score[: config.window] = np.nan
    return scores


def train_channel(root: Path, output: Path, name: str, config: TrainingConfig) -> dict:
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    w = config.window
    original = load_split(root, name, "train")
    boundary = split_training(original, config.validation_fraction, w)
    normalizer = Normalizer.fit(original[:boundary])
    values = normalizer.transform(original)
    frames = windows(values, w)
    forecaster = Forecaster(values.shape[1], config.hidden)
    autoencoder = Autoencoder(values.shape[1], config.hidden)
    observed = np.isfinite(original[w:, 0])
    train_targets = observed[: boundary - w]
    val_targets = observed[boundary - w :]
    training = {
        "forecast": fit_network(
            forecaster,
            frames[: boundary - w][train_targets],
            values[w:boundary, :1][train_targets],
            (frames[boundary - w : -1][val_targets], values[boundary:, :1][val_targets]),
            config,
        ),
        "autoencoder": fit_network(
            autoencoder,
            frames[: boundary - w + 1],
            frames[: boundary - w + 1],
            (frames[boundary - w + 1 :], frames[boundary - w + 1 :]),
            config,
        ),
    }
    forest = IsolationForest(n_estimators=150, random_state=config.seed, n_jobs=config.threads)
    forest.fit(values[:boundary])
    mad_scale = max(float(mad(values[:boundary, 0])), 1e-6)
    validation_neural = score_neural(original, values, normalizer, forecaster, autoencoder, config)
    validation = {
        "forecast": validation_neural.forecast_error,
        "autoencoder": validation_neural.reconstruction_error,
        **baseline_scores(original, values, forest, mad_scale, config, warmup=False),
    }
    calibration = {
        method: calibrate(scores[boundary:], config.quantile)
        for method, scores in validation.items()
    }
    output = output / name
    checkpoint = output / "detector.pt"
    detector = Detector(
        uuid4().hex,
        name,
        config,
        normalizer,
        forecaster,
        autoencoder,
        {method: calibration[method] for method in ("forecast", "autoencoder")},
    )
    # Model selection and threshold calibration end before opening held-out data or labels.
    detector.save(checkpoint)
    test = load_split(root, name, "test")
    metadata = catalog(root)[name]
    if test.shape[1] != values.shape[1] or len(test) != metadata.length:
        raise ValueError(f"Held-out shape does not match metadata for {name}")
    scaled = normalizer.transform(test)
    neural = score_neural(test, scaled, normalizer, forecaster, autoencoder, config)
    scores = {
        "forecast": neural.forecast_error,
        "autoencoder": neural.reconstruction_error,
        **baseline_scores(test, scaled, forest, mad_scale, config, warmup=True),
    }
    metrics = {}
    for method in METHODS:
        _, ratios, alerts, events = alert_trace(scores[method], calibration[method], config)
        metrics[method] = evaluate(ratios, alerts, events, metadata.intervals)
    report = {
        "channel": name,
        "mission": metadata.mission,
        "model_version": detector.version,
        "train_samples": boundary,
        "validation_samples": len(values) - boundary,
        "test_samples": len(test),
        "settings": asdict(config),
        "training": training,
        "metrics": metrics,
    }
    report_path = output / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if os.getenv("MLFLOW_TRACKING_URI"):
        from orbitguard.tracking import log_run

        log_run(report, checkpoint, report_path)
    return report
