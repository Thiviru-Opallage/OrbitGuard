from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.stats import median_abs_deviation

from orbitguard.config import TrainingConfig


def calibrate(scores: np.ndarray, quantile: float) -> tuple[float, list[float]]:
    finite = scores[np.isfinite(scores)]
    if len(finite) < 8:
        raise ValueError("At least eight finite validation scores are required")
    return max(float(np.quantile(finite, quantile)), 1e-8), finite.tolist()


class DynamicThreshold:
    def __init__(self, floor: float, seed: list[float], history: int):
        self.floor = floor
        self.background = deque(seed[-history:], maxlen=history)

    def observe(self, score: float) -> tuple[float, float]:
        values = np.asarray(self.background)
        median = float(np.median(values))
        sigma = float(median_abs_deviation(values, scale="normal"))
        threshold = max(self.floor, median + 4 * sigma)
        # Score against past background first and keep exceedances out of the update.
        if np.isfinite(score) and score <= threshold:
            self.background.append(score)
        return threshold, score / threshold


@dataclass
class Event:
    start: int
    detected_at: int
    end: int
    peak_ratio: float

    @property
    def severity(self) -> str:
        return severity(self.peak_ratio)


def severity(ratio: float) -> str:
    if ratio >= 3:
        return "Critical"
    if ratio >= 1.5:
        return "High"
    if ratio > 1:
        return "Elevated"
    return "Normal"


class AlertGrouper:
    def __init__(self, config: TrainingConfig):
        self.required = config.consecutive
        self.gap = config.merge_gap
        self.events: list[Event] = []
        self.active: Event | None = None
        self.streak = 0
        self.peak = 0.0

    def observe(self, index: int, ratio: float) -> bool:
        above = ratio > 1
        if self.active is not None and index - self.active.end > self.gap + 1:
            self.active = None
        if not above:
            self.streak = 0
            self.peak = 0.0
            return False
        self.streak += 1
        self.peak = max(self.peak, ratio)
        if self.active is not None:
            self.active.end = index
            self.active.peak_ratio = max(self.active.peak_ratio, ratio)
            return True
        if self.streak == self.required:
            self.active = Event(index - self.streak + 1, index, index, self.peak)
            self.events.append(self.active)
            return True
        return False


def alert_trace(scores: np.ndarray, calibration, config: TrainingConfig):
    threshold = DynamicThreshold(*calibration, config.history)
    grouper = AlertGrouper(config)
    limits, ratios, alerted = [], [], []
    for index, score in enumerate(scores):
        limit, ratio = threshold.observe(float(score))
        limits.append(limit)
        ratios.append(ratio)
        alerted.append(grouper.observe(index, ratio))
    return np.asarray(limits), np.asarray(ratios), np.asarray(alerted), grouper.events

