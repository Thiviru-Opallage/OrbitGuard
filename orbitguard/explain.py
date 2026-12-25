import numpy as np


def reconstruction_contributors(errors: np.ndarray, limit: int = 5) -> list[dict]:
    """Rank feature residuals by share of the endpoint reconstruction score."""
    observed = np.flatnonzero(np.isfinite(errors))
    indices = observed[np.argsort(-errors[observed], kind="stable")[:limit]]
    total = float(np.nansum(errors))
    return [
        {
            "feature": "Telemetry target" if index == 0 else f"Command feature {index}",
            "squared_residual": float(errors[index]),
            "share": float(errors[index] / total) if total else 0.0,
        }
        for index in indices
    ]

