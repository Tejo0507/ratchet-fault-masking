from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
from fmask.data.common import Cycle, fit_scaler
from mvtflow_model import FlowConfig, NormalizingFlow, nll_per_step, train_loss

STRATEGIES = ("frozen", "finetune")


@dataclass
class MVTFlowConfig:
    epochs: int = 70
    batch_size: int = 32
    lr: float = 8e-4
    milestones: str = "11,61"
    gamma: float = 0.1
    frequency_divider: int = 1
    n_coupling_blocks: int = 4
    clamp: float = 1.2
    scale: int = 2
    n_hidden_layers: int = 0
    kernel_size_1: int = 13
    dilation_1: int = 2
    score_norm: str = "length"
    alpha: float = 0.01
    update_every: int = 20
    window: int = 100
    ft_epochs: int = 3
    ft_lr: float = 1e-4
    score_batch: int = 64
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def flow(self) -> FlowConfig:
        return FlowConfig(n_coupling_blocks=self.n_coupling_blocks, clamp=self.clamp, scale=self.scale,
                          n_hidden_layers=self.n_hidden_layers, kernel_size_1=self.kernel_size_1,
                          dilation_1=self.dilation_1)


class Prep:

    def __init__(self, train: Sequence[Cycle], divider: int = 1):
        self.div = divider
        self.scaler = fit_scaler(train)
        self.L = max(len(c.signals[::divider]) for c in train)

    def arrays(self, cycles: Sequence[Cycle]):
        C = cycles[0].signals.shape[1]
        X = np.zeros((len(cycles), C, self.L), np.float32)
        lens = np.zeros(len(cycles), np.int64)
        for i, c in enumerate(cycles):
            x = self.scaler.transform(c.signals[::self.div])[: self.L]
            X[i, :, : len(x)] = x.T
            lens[i] = len(x)
        return X, lens


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit(model, X, epochs, lr, batch_size, device, gen, milestones=(), gamma=0.1):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, list(milestones), gamma) if milestones else None
    Xt = torch.from_numpy(X)
    losses = []
    model.train()
    for _ in range(epochs):
        tot, nb = 0.0, 0
        for idx in torch.randperm(len(Xt), generator=gen).split(batch_size):
            xb = Xt[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = train_loss(*model(xb))
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        losses.append(tot / max(nb, 1))
        if sched:
            sched.step()
    return losses


@torch.no_grad()
def score(model, X, lens, device, norm: str = "length", batch: int = 64):
    model.eval()
    out = []
    C, L = X.shape[1], X.shape[2]
    for i in range(0, len(X), batch):
        nll = nll_per_step(*model(torch.from_numpy(X[i:i + batch]).to(device)))
        if norm == "sum":
            s = nll.sum(1)
        else:
            ln = torch.as_tensor(lens[i:i + batch], device=device)
            mask = torch.arange(L, device=device)[None] < ln[:, None]
            s = (nll * mask).sum(1) / (ln * C)
        out.append(s.double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_model(train, cfg: MVTFlowConfig, seed: int):
    seed_all(seed)
    prep = Prep(train, cfg.frequency_divider)
    Xtr, _ = prep.arrays(train)
    model = NormalizingFlow(Xtr.shape[1], cfg.flow(), seed=seed).to(cfg.device)
    gen = torch.Generator().manual_seed(seed)
    ms = [int(m) for m in cfg.milestones.split(",") if m.strip()]
    losses = fit(model, Xtr, cfg.epochs, cfg.lr, cfg.batch_size, cfg.device, gen, ms, cfg.gamma)
    return model, prep, gen, losses


def run_mvtflow(train, calib, stream, cfg: MVTFlowConfig, seed: int, strategy: str = "frozen"):
    assert strategy in STRATEGIES, strategy
    t0 = time.time()
    model, prep, gen, losses = train_model(train, cfg, seed)
    Xc, lc = prep.arrays(calib)
    cal = score(model, Xc, lc, cfg.device, cfg.score_norm, cfg.score_batch)
    thr = float(np.percentile(cal, 100 * (1 - cfg.alpha)))
    t1 = time.time()
    Xs, ls = prep.arrays(stream)
    n = len(stream)
    if strategy == "frozen":
        s = score(model, Xs, ls, cfg.device, cfg.score_norm, cfg.score_batch)
    else:
        s = np.zeros(n)
        for i in range(0, n, cfg.update_every):
            j = min(n, i + cfg.update_every)
            s[i:j] = score(model, Xs[i:j], ls[i:j], cfg.device, cfg.score_norm, cfg.score_batch)
            if j < n:
                fit(model, Xs[max(0, j - cfg.window):j], cfg.ft_epochs, cfg.ft_lr, cfg.batch_size,
                    cfg.device, gen)
    t2 = time.time()
    info = dict(threshold=thr, final_train_loss=losses[-1], L=prep.L, fit_s=t1 - t0, stream_s=t2 - t1,
                stream_s_per_1000=(t2 - t1) / max(n, 1) * 1000)
    return s, (s > thr).astype(int), info
