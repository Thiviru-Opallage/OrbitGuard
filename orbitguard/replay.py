from pathlib import Path

import numpy as np
import pandas as pd

from orbitguard.alerts import alert_trace, severity
from orbitguard.checkpoint import Detector
from orbitguard.data import load_split
from orbitguard.explain import forecast_contributors, reconstruction_contributors
from orbitguard.scoring import score_neural


class Replay:
    """Causal, sample-indexed inference. Precomputed windows never contain future samples."""

    def __init__(self, detector: Detector, raw: np.ndarray, method: str):
        if method not in detector.calibration:
            raise ValueError("Choose forecast or autoencoder")
        if raw.ndim != 2 or raw.shape[1] != len(detector.normalizer.center) or not len(raw):
            raise ValueError("Observations must match the detector feature schema")
        self.detector = detector
        self.method = method
        normalized = detector.normalizer.transform(raw)
        self.normalized = normalized
        neural = score_neural(
            raw,
            normalized,
            detector.normalizer,
            detector.forecaster,
            detector.autoencoder,
            detector.config,
        )
        signal = neural.forecast_error if method == "forecast" else neural.reconstruction_error
        limits, ratios, flags, self.events = alert_trace(
            signal,
            detector.calibration[method],
            detector.config,
        )
        self.feature_errors = neural.feature_errors
        self.samples = pd.DataFrame(
            {
                "actual": neural.actual,
                "forecast": neural.forecast,
                "reconstruction": neural.reconstruction,
                "forecast_error": neural.forecast_error,
                "reconstruction_error": neural.reconstruction_error,
                "score": signal,
                "threshold": limits,
                "ratio": ratios,
                "alert": flags,
            }
        ).rename_axis("sample")
        self.samples["severity"] = [
            severity(ratio) if np.isfinite(ratio) else "Unavailable" for ratio in ratios
        ]

    @classmethod
    def from_files(cls, data: Path, artifacts: Path, channel: str, method: str):
        raw = load_split(data, channel, "test")
        detector = Detector.load(artifacts / channel / "detector.pt")
        if detector.channel != channel:
            raise ValueError("Checkpoint channel differs from the requested channel")
        return cls(detector, raw, method)

    def contributions(self, index: int):
        errors = self.feature_errors[index]
        if not np.isfinite(errors).any():
            return []
        if self.method == "forecast":
            window = self.detector.config.window
            return forecast_contributors(
                self.detector.forecaster,
                self.normalized[index - window : index],
                self.normalized[index, 0],
            )
        return reconstruction_contributors(errors)

    def release(self, start: int, stop: int):
        """Yield observations as they become visible to a replay subscriber."""
        if not 0 <= start <= stop <= len(self.samples):
            raise ValueError("Invalid replay range")
        for sample, row in self.samples.iloc[start:stop].iterrows():
            # JSON uses null for unavailable/warm-up values.
            fields = {key: value if pd.notna(value) else None for key, value in row.items()}
            yield {"sample": sample, **fields}
