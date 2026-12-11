from __future__ import annotations

import torch
import torch.nn as nn


class EMADetrender(nn.Module):

    def __init__(self, n_channels: int, gamma: float = 0.99):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("mean", torch.zeros(1, 1, n_channels))

    @torch.no_grad()
    def update(self, x: torch.Tensor, gamma: float | None = None) -> None:
        g = self.gamma if gamma is None else float(gamma)
        mu = x.mean(dim=tuple(range(x.ndim - 1)), keepdim=True)
        self.mean.mul_(g).add_((1.0 - g) * mu)

    def reset(self) -> None:
        self.mean.zero_()


def _mlp(sizes, last_act: bool) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class M2N2MLP(nn.Module):

    def __init__(self, window: int, n_channels: int, latent: int = 16,
                 gamma: float = 0.99, detrend: bool = True):
        super().__init__()
        self.W, self.C = window, n_channels
        d = window * n_channels
        self.encoder = _mlp([d, d // 2, d // 4, latent], last_act=True)
        self.decoder = _mlp([latent, d // 4, d // 2, d], last_act=False)
        self.detrend = detrend
        self.detrender = EMADetrender(n_channels, gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        if self.detrend:
            x = x - self.detrender.mean
        out = self.decoder(self.encoder(x.reshape(B, -1))).reshape(B, self.W, self.C)
        if self.detrend:
            out = out + self.detrender.mean
        return out


def timestep_scores(model: M2N2MLP, x: torch.Tensor) -> torch.Tensor:
    return ((model(x) - x) ** 2).mean(dim=2)
