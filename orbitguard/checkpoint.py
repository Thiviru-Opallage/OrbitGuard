from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch

from orbitguard.config import TrainingConfig
from orbitguard.models import Autoencoder, Forecaster
from orbitguard.preprocess import Normalizer


@dataclass
class Detector:
    version: str
    channel: str
    config: TrainingConfig
    normalizer: Normalizer
    forecaster: Forecaster
    autoencoder: Autoencoder
    calibration: dict

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{uuid4().hex}.tmp")
        try:
            torch.save(
                {
                    "format": 1,
                    "version": self.version,
                    "channel": self.channel,
                    "config": asdict(self.config),
                    "normalizer": self.normalizer.state(),
                    "forecast": self.forecaster.state_dict(),
                    "autoencoder": self.autoencoder.state_dict(),
                    "calibration": self.calibration,
                },
                temporary,
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != 1:
            raise ValueError("Unsupported checkpoint format")
        config = TrainingConfig(**state["config"])
        normalizer = Normalizer.restore(state["normalizer"])
        modules = [
            Forecaster(len(normalizer.center), config.hidden),
            Autoencoder(len(normalizer.center), config.hidden),
        ]
        for model, name in zip(modules, ("forecast", "autoencoder"), strict=True):
            model.load_state_dict(state[name])
            model.eval()
        return cls(
            state["version"],
            state["channel"],
            config,
            normalizer,
            *modules,
            state["calibration"],
        )
