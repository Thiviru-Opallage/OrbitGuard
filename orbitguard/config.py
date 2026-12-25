from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    window: int = 32
    hidden: int = 32
    epochs: int = 12
    batch_size: int = 128
    learning_rate: float = 0.001
    validation_fraction: float = 0.2
    quantile: float = 0.99
    history: int = 128
    consecutive: int = 2
    merge_gap: int = 3
    seed: int = 42
    threads: int = 2

    def __post_init__(self):
        if min(self.window, self.hidden, self.epochs, self.batch_size, self.threads) < 1:
            raise ValueError("Window, hidden size, epochs, batch size and threads must be positive")
        if self.window < 2 or self.history < 8:
            raise ValueError("Window must be at least 2 and history at least 8")
        if not 0 < self.validation_fraction < 0.5 or not 0.5 < self.quantile < 1:
            raise ValueError("Invalid validation fraction or calibration quantile")
        if not 0 < self.learning_rate < 1 or self.consecutive < 1 or self.merge_gap < 0:
            raise ValueError("Invalid learning rate or alert policy")

