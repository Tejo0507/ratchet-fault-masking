"""MVT-Flow normalising flow, ported to torch 2.x without FrEIA.

Port of `normalizing_flow.py`, `coupling_layers.py` and `graph_inn.py` from the
official voraus-AD repository (https://github.com/vorausrobotik/voraus-ad-dataset,
commit a91a86a; Brockmann et al., IEEE T-RO 2024, doi:10.1109/TRO.2023.3332224).
Those files are MIT-licensed (see LICENSE_voraus-ad_MIT.txt in this folder) and
are themselves based on FrEIA (https://github.com/VLL-HD/FrEIA, MIT):
`PermuteRandom` and `_BaseCouplingBlock` (split/forward logic, ATAN soft clamp
0.636*atan) are re-implemented here from FrEIA's code at commit 14484f1.

The official net is a plain chain [PermuteRandom -> CouplingBlock] x n_blocks,
so FrEIA's graph machinery is not needed. Only differences to the official code:
* log|det J| is returned per time step, shape (B, T), instead of per element
  (B, C/2, T); summing it over T gives exactly the official value. This lets a
  cycle's NLL be averaged over its valid (unpadded) time steps.
* the subnet uses the coupling's split sizes for its in/out channels, so odd
  channel counts work; for even C it is identical to the official subnet
  (in = C/2, hidden = C*scale, out = C).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class FlowConfig:
    n_coupling_blocks: int = 4
    clamp: float = 1.2
    scale: int = 2
    n_hidden_layers: int = 0
    kernel_size_1: int = 13
    dilation_1: int = 2
    kernel_size_2: int = 1
    dilation_2: int = 1
    kernel_size_3: int = 1
    dilation_3: int = 1


class _ReplicateConv1d(nn.Conv1d):

    def __init__(self, cin, cout, k, d):
        super().__init__(cin, cout, kernel_size=k, dilation=d)
        total = d * (k - 1)
        self.pl, self.pr = total // 2, total - total // 2

    def forward(self, x):
        if self.pl or self.pr:
            x = torch.cat([x[:, :, :1].expand(-1, -1, self.pl), x,
                           x[:, :, -1:].expand(-1, -1, self.pr)], 2)
        return super().forward(x)


def _conv(cin, cout, k, d):
    return _ReplicateConv1d(cin, cout, k, d)


class InternalNetwork(nn.Module):

    def __init__(self, dims_in: int, dims_out: int, n_signals: int, cfg: FlowConfig):
        super().__init__()
        hid = n_signals * cfg.scale
        layers = [_conv(dims_in, hid, cfg.kernel_size_1, cfg.dilation_1), nn.ReLU()]
        for _ in range(cfg.n_hidden_layers):
            layers += [_conv(hid, hid, cfg.kernel_size_2, cfg.dilation_2), nn.ReLU()]
        layers.append(_conv(hid, dims_out, cfg.kernel_size_3, cfg.dilation_3))
        self.layer1 = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer1(x)


class PermuteRandom(nn.Module):

    def __init__(self, n_signals: int, rng: np.random.Generator):
        super().__init__()
        perm = rng.permutation(n_signals)
        self.register_buffer("perm", torch.as_tensor(perm, dtype=torch.long))
        self.register_buffer("perm_inv", torch.as_tensor(np.argsort(perm), dtype=torch.long))

    def forward(self, x, rev: bool = False):
        return x[:, self.perm_inv if rev else self.perm]


class CouplingBlock(nn.Module):

    def __init__(self, n_signals: int, cfg: FlowConfig):
        super().__init__()
        self.len1 = n_signals - n_signals // 2
        self.len2 = n_signals // 2
        self.clamp = cfg.clamp
        self.subnet1 = InternalNetwork(self.len1, 2 * self.len2, n_signals, cfg)
        self.subnet2 = InternalNetwork(self.len2, 2 * self.len1, n_signals, cfg)

    def _f_clamp(self, s):
        return self.clamp * 0.636 * torch.atan(s)

    def forward(self, x, rev: bool = False):
        x1, x2 = x[:, : self.len1], x[:, self.len1:]
        if not rev:
            a2 = self.subnet2(x2)
            s2 = self._f_clamp(a2[:, : self.len1])
            y1 = torch.exp(s2) * x1 + a2[:, self.len1:]
            a1 = self.subnet1(y1)
            s1 = self._f_clamp(a1[:, : self.len2])
            y2 = torch.exp(s1) * x2 + a1[:, self.len2:]
            return torch.cat([y1, y2], 1), s2.sum(1) + s1.sum(1)
        a1 = self.subnet1(x1)
        s1 = self._f_clamp(a1[:, : self.len2])
        y2 = (x2 - a1[:, self.len2:]) * torch.exp(-s1)
        a2 = self.subnet2(y2)
        s2 = self._f_clamp(a2[:, : self.len1])
        y1 = (x1 - a2[:, self.len1:]) * torch.exp(-s2)
        return torch.cat([y1, y2], 1), -(s2.sum(1) + s1.sum(1))


class NormalizingFlow(nn.Module):

    def __init__(self, n_signals: int, cfg: FlowConfig = FlowConfig(), seed: int = 0):
        super().__init__()
        rng = np.random.default_rng(seed)
        mods = []
        for _ in range(cfg.n_coupling_blocks):
            mods += [PermuteRandom(n_signals, rng), CouplingBlock(n_signals, cfg)]
        self.blocks = nn.ModuleList(mods)

    def forward(self, x, rev: bool = False):
        logdet = torch.zeros(x.shape[0], x.shape[2], device=x.device, dtype=x.dtype)
        for m in (reversed(self.blocks) if rev else self.blocks):
            if isinstance(m, PermuteRandom):
                x = m(x, rev)
            else:
                x, ld = m(x, rev)
                logdet = logdet + ld
        return x, logdet


def train_loss(z, logdet):
    return torch.mean((z ** 2).sum((1, 2)) - logdet.sum(1)) / (z.shape[1] * z.shape[2])


def nll_per_step(z, logdet):
    return 0.5 * (z ** 2).sum(1) - logdet
