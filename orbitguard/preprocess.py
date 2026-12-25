from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Normalizer:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray):
        # Per-column fitting avoids warnings and gives empty columns an explicit fallback.
        center = np.zeros(values.shape[1])
        scale = np.ones(values.shape[1])
        for column, series in enumerate(values.T):
            finite = series[np.isfinite(series)]
            if finite.size:
                low, center[column], high = np.quantile(finite, [0.25, 0.5, 0.75])
                spread = high - low
                if spread == 0:
                    spread = finite.std()
                scale[column] = spread or 1.0
        return cls(center, scale)

    def step(self, values: np.ndarray, previous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        filled = np.where(np.isfinite(values), values, previous)
        normalized = (filled - self.center) / self.scale
        with np.errstate(over="ignore"):
            normalized = normalized.astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("Telemetry exceeds the supported numeric range")
        return normalized, filled

    def transform(self, values: np.ndarray) -> np.ndarray:
        result = np.empty(values.shape, dtype=np.float32)
        previous = self.center
        for index, row in enumerate(values):
            result[index], previous = self.step(row, previous)
        return result

    def state(self):
        return {"center": self.center.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def restore(cls, state):
        return cls(np.asarray(state["center"]), np.asarray(state["scale"]))


def split_training(values: np.ndarray, fraction: float, window: int) -> int:
    boundary = int(len(values) * (1 - fraction))
    if boundary <= window or len(values) - boundary < 8:
        raise ValueError("Insufficient training history for window and validation split")
    return boundary


def windows(values: np.ndarray, window: int) -> np.ndarray:
    """Window i ends at i + window - 1; forecasting uses the previous window."""
    view = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
    return view.swapaxes(1, 2)

