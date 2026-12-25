import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from orbitguard.alerts import Event


def evaluate(
    ratios: np.ndarray,
    alerts: np.ndarray,
    events: list[Event],
    truth: tuple[tuple[int, int], ...],
) -> dict[str, float | int | None]:
    labels = np.zeros(len(ratios), dtype=bool)
    for start, end in truth:
        labels[start : end + 1] = True
    valid = np.isfinite(ratios)
    labels_scored = labels[valid]
    predictions = alerts[valid]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_scored,
        predictions,
        average="binary",
        zero_division=0,
    )
    negatives = int((~labels_scored).sum())
    # Maximize one-to-one matches, then favor earlier confirmations among valid assignments.
    costs = np.ones((len(events), len(truth)), dtype=float)
    divisor = (len(ratios) + 1) * (min(costs.shape) + 1)
    for i, event in enumerate(events):
        for j, (start, end) in enumerate(truth):
            if event.end >= start and event.detected_at <= end:
                costs[i, j] = max(0, event.detected_at - start) / divisor
    rows, columns = linear_sum_assignment(costs)
    delays = [
        max(0, events[i].detected_at - truth[j][0])
        for i, j in zip(rows, columns, strict=True)
        if costs[i, j] < 1
    ]
    matches = len(delays)
    return {
        "point_precision": float(precision),
        "point_recall": float(recall),
        "point_f1": float(f1),
        "pr_auc_ap": (
            float(average_precision_score(labels_scored, ratios[valid]))
            if labels_scored.any()
            else None
        ),
        "false_alarm_rate": float((predictions & ~labels_scored).sum() / negatives)
        if negatives
        else None,
        "event_precision": matches / len(events) if events else 0.0,
        "event_recall": matches / len(truth) if truth else 0.0,
        "event_f1": 2 * matches / (len(events) + len(truth)) if events or truth else 0.0,
        "median_latency_samples": float(np.median(delays)) if delays else None,
        "matched_events": matches,
        "predicted_events": len(events),
        "labelled_events": len(truth),
        "scored_points": int(valid.sum()),
    }
