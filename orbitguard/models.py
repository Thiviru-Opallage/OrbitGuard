import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from orbitguard.config import TrainingConfig


class Forecaster(nn.Module):
    def __init__(self, features: int, hidden: int):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, windows):
        _, (hidden, _) = self.encoder(windows)
        return self.head(hidden[-1])


class Autoencoder(nn.Module):
    def __init__(self, features: int, hidden: int):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, windows):
        _, (hidden, _) = self.encoder(windows)
        latent = hidden[-1].unsqueeze(1).expand(-1, windows.shape[1], -1)
        decoded, _ = self.decoder(latent)
        return self.head(decoded)


def fit_network(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    validation: tuple[np.ndarray, np.ndarray],
    cfg: TrainingConfig,
) -> dict[str, float | int]:
    train = TensorDataset(torch.tensor(inputs), torch.tensor(targets))
    valid = TensorDataset(*(torch.tensor(array) for array in validation))
    batches = DataLoader(
        train,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    validation_batches = DataLoader(valid, batch_size=cfg.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best = None
    best_epoch = 0

    for epoch in range(cfg.epochs):
        model.train()
        for x, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = sum(
                criterion(model(x), target).item() * len(x) for x, target in validation_batches
            ) / len(valid)
        if val_loss < best_loss:
            best_loss, best = val_loss, copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
    if best is None:
        raise ValueError("Network failed to produce a finite validation loss")
    model.load_state_dict(best)
    return {"validation_loss": best_loss, "best_epoch": best_epoch}


@torch.inference_mode()
def predict(model: nn.Module, inputs: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [
            model(torch.tensor(inputs[i : i + batch_size])).numpy()
            for i in range(0, len(inputs), batch_size)
        ]
    )
