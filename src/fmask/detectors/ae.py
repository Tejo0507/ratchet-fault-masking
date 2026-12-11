from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from ..data.common import DEFAULT_L, fit_scaler, to_tensor_array
from .base import Detector, get_device, set_seed


class ConvAENet(nn.Module):
    def __init__(self, C: int, hidden: int = 32, latent: int = 16, variational: bool = False,
                 ctrl_idx: Sequence[int] | None = None, use_adapter: bool = False):
        super().__init__()
        self.variational = variational
        self.bn_in = nn.BatchNorm1d(C, affine=False)

        def down(i, o):
            return [nn.Conv1d(i, o, 5, 2, 2), nn.BatchNorm1d(o), nn.ReLU()]

        def up(i, o):
            return [nn.Upsample(scale_factor=2), nn.Conv1d(i, o, 5, 1, 2), nn.BatchNorm1d(o), nn.ReLU()]

        self.enc = nn.Sequential(*down(C, hidden), *down(hidden, hidden), *down(hidden, hidden))
        self.to_z = nn.Conv1d(hidden, latent * (2 if variational else 1), 1)
        self.dec = nn.Sequential(nn.Conv1d(latent, hidden, 1), nn.BatchNorm1d(hidden), nn.ReLU(),
                                 *up(hidden, hidden), *up(hidden, hidden),
                                 nn.Upsample(scale_factor=2), nn.Conv1d(hidden, C, 5, 1, 2))
        self.ctrl_idx = list(ctrl_idx or [])
        self.adapter = None
        if use_adapter:
            if not self.ctrl_idx:
                raise ValueError("TAAD adapter needs control channel indices")
            last = nn.Conv1d(hidden, C, 5, 1, 2, bias=False)
            nn.init.zeros_(last.weight)
            self.adapter = nn.Sequential(nn.Conv1d(len(self.ctrl_idx), hidden, 5, 1, 2, bias=False),
                                         nn.ReLU(), last)

    def forward(self, x, sample: bool = False):
        xn = self.bn_in(x)
        h = self.to_z(self.enc(xn))
        mu = logvar = None
        if self.variational:
            mu, logvar = h.chunk(2, dim=1)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        else:
            z = h
        rec = self.dec(z)
        if self.adapter is not None:
            rec = rec + self.adapter(xn[:, self.ctrl_idx])
        return xn, rec, mu, logvar


class AEDetector(Detector):
    name = "ae"
    variational = False
    modes = ("finetune", "adabn", "taad")

    def __init__(self, L: int = DEFAULT_L, hidden: int = 32, latent: int = 16, epochs: int = 40,
                 batch_size: int = 32, lr: float = 1e-3, ft_lr: float = 1e-4, ft_epochs: int = 3,
                 taad_lr: float = 1e-3, taad_epochs: int = 5, beta: float = 1e-3,
                 ctrl_idx: Sequence[int] | None = None, use_adapter: bool = False, device=None):
        assert L % 8 == 0, "L must be divisible by 8"
        self.L, self.hidden, self.latent = L, hidden, latent
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.ft_lr, self.ft_epochs, self.taad_lr, self.taad_epochs = ft_lr, ft_epochs, taad_lr, taad_epochs
        self.beta = beta
        self.ctrl_idx = list(ctrl_idx or [])
        self.use_adapter = use_adapter
        self.device = device or get_device()
        self.n_updates = 0

    def _arr(self, cycles) -> torch.Tensor:
        return torch.from_numpy(to_tensor_array(cycles, self.scaler, self.L))

    def _loss(self, x, sample=True):
        xn, rec, mu, logvar = self.net(x, sample=sample)
        loss = ((rec - xn) ** 2).mean()
        if self.variational and mu is not None:
            loss = loss + self.beta * (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).mean())
        return loss

    def _train(self, X: torch.Tensor, params, lr: float, epochs: int, seed: int, bn_train: bool = True):
        opt = torch.optim.Adam(params, lr=lr)
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            self.net.train(bn_train)
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch_size):
                idx = perm[i:i + self.batch_size]
                if len(idx) < 2:
                    continue
                xb = X[idx].to(self.device)
                opt.zero_grad()
                self._loss(xb, sample=True).backward()
                opt.step()
        self.net.eval()

    def fit(self, train, seed: int = 0):
        set_seed(seed)
        self.seed = seed
        self.scaler = fit_scaler(train)
        X = self._arr(train)
        self.net = ConvAENet(X.shape[1], self.hidden, self.latent, self.variational,
                             self.ctrl_idx, self.use_adapter).to(self.device)
        self._train(X, self.net.parameters(), self.lr, self.epochs, seed)
        return self

    @torch.no_grad()
    def score(self, cycles) -> np.ndarray:
        self.net.eval()
        X = self._arr(cycles)
        out = []
        for i in range(0, len(X), 256):
            xn, rec, _, _ = self.net(X[i:i + 256].to(self.device), sample=False)
            out.append(((rec - xn) ** 2).mean(dim=(1, 2)).cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)

    def _bn_layers(self):
        return [m for m in self.net.modules() if isinstance(m, nn.BatchNorm1d)]

    @torch.no_grad()
    def adabn(self, X: torch.Tensor):
        bns = self._bn_layers()
        saved = [m.momentum for m in bns]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
        self.net.train()
        for i in range(0, len(X), 256):
            self.net(X[i:i + 256].to(self.device), sample=False)
        for m, mom in zip(bns, saved):
            m.momentum = mom
        self.net.eval()

    def partial_update(self, cycles, mode: str):
        if mode not in self.modes:
            raise NotImplementedError(mode)
        if len(cycles) < 2:
            return
        self.n_updates += 1
        useed = self.seed * 100003 + self.n_updates
        X = self._arr(cycles)
        if mode == "finetune":
            self._train(X, self.net.parameters(), self.ft_lr, self.ft_epochs, useed, bn_train=True)
        elif mode == "adabn":
            self.adabn(X)
        elif mode == "taad":
            self.adabn(X)
            if self.net.adapter is None:
                raise RuntimeError("taad mode needs use_adapter=True")
            self._train(X, self.net.adapter.parameters(), self.taad_lr, self.taad_epochs, useed,
                        bn_train=False)
