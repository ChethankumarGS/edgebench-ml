"""Small reference models used to exercise the pipeline.

Weights are random but seeded, so a run is repeatable. These are test
models for the tooling, not trained models.
"""
import torch
from torch import nn


class TinyMLP(nn.Module):
    def __init__(self, in_features: int = 64, hidden: int = 128, classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(x)


class TinyCNN(nn.Module):
    def __init__(self, classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Linear(16 * 7 * 7, classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


MODELS = {
    "mlp": (TinyMLP, (1, 64)),
    "cnn": (TinyCNN, (1, 1, 28, 28)),
}


def build(name: str, seed: int = 0):
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}', choose from {sorted(MODELS)}")
    cls, shape = MODELS[name]
    torch.manual_seed(seed)
    model = cls().eval()
    return model, shape


def sample_inputs(shape, n: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g) for _ in range(n)]
