from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from fmask.data.common import fit_scaler, resample_array
from m2n2_model import M2N2MLP, timestep_scores

STRATEGIES = {
    "m2n2": (True, True),
    "m2n2_static": (True, False),
    "m2n2_notrend": (False, True),
    "frozen": (False, False),
}


@dataclass
class M2N2Config:
    L: int = 256
    window: int = 8
    latent: int = 16
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    gamma: float = 0.99
    ttlr: float = 1e-3
    q_update: float = 0.99
    q_alarm: float = 0.99
    unit: str = "window"
    agg: str = "mean"
    device: str = "cpu"
    threads: int = 4


def cycle_windows(cycles, scaler, cfg: M2N2Config) -> np.ndarray:
    n_win = cfg.L // cfg.window
    out = [resample_array(scaler.transform(c.signals), cfg.L)[: n_win * cfg.window]
           .reshape(n_win, cfg.window, -1) for c in cycles]
    return np.stack(out).astype(np.float32)


def _aggregate(a: np.ndarray, how: str) -> float:
    return float(a.max() if how == "max" else a.mean())


def train_model(Xtr: np.ndarray, cfg: M2N2Config, seed: int, detrend: bool) -> M2N2MLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    W, C = Xtr.shape[2], Xtr.shape[3]
    model = M2N2MLP(W, C, cfg.latent, cfg.gamma, detrend).to(cfg.device)
    data = torch.from_numpy(Xtr.reshape(-1, W, C)).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(data), generator=g).split(cfg.batch_size):
            x = data[idx]
            loss = ((model(x) - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def _stream_pass(model: M2N2MLP, X: np.ndarray, cfg: M2N2Config, tau_w: float | None,
                 update: bool):
    opt = torch.optim.SGD(model.parameters(), lr=cfg.ttlr) if update else None
    n_win = X.shape[1]
    steps = [slice(i, i + 1) for i in range(n_win)] if cfg.unit == "window" else [slice(0, n_win)]
    g_step = cfg.gamma if cfg.unit == "window" else cfg.gamma ** n_win
    per_cycle, used, total = [], 0, 0
    for k in range(len(X)):
        xc = torch.from_numpy(X[k]).to(cfg.device)
        a_cycle = []
        for sl in steps:
            x = xc[sl]
            if model.detrend:
                model.detrender.update(x, g_step)
            A = timestep_scores(model, x)
            a_cycle.append(A.detach().cpu().numpy().ravel())
            if update:
                mask = (A < tau_w).float()
                loss = (A * mask).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                used += int(mask.sum().item())
                total += mask.numel()
        per_cycle.append(np.concatenate(a_cycle))
    return per_cycle, (used / total if total else float("nan"))


def run_m2n2(train, calib, stream, cfg: M2N2Config, seed: int, strategy: str = "m2n2"):
    detrend, update = STRATEGIES[strategy]
    torch.set_num_threads(cfg.threads)
    scaler = fit_scaler(train)
    Xtr, Xca, Xst = (cycle_windows(c, scaler, cfg) for c in (train, calib, stream))
    model = train_model(Xtr, cfg, seed, detrend)
    model.eval()

    with torch.no_grad():
        cal, _ = _stream_pass(model, Xca, cfg, None, update=False)
    tau_w = float(np.quantile(np.concatenate(cal), cfg.q_update))
    cal_scores = np.array([_aggregate(a, cfg.agg) for a in cal])
    tau_c = float(np.quantile(cal_scores, cfg.q_alarm))

    if update:
        st, frac = _stream_pass(model, Xst, cfg, tau_w, update=True)
    else:
        with torch.no_grad():
            st, frac = _stream_pass(model, Xst, cfg, tau_w, update=False)
    scores = np.array([_aggregate(a, cfg.agg) for a in st])
    alarms = (scores > tau_c).astype(int)
    info = dict(tau_w=tau_w, tau_c=tau_c, frac_points_updated=frac,
                calib_alarm_rate=float((cal_scores > tau_c).mean()),
                final_trend_norm=float(model.detrender.mean.norm()))
    return scores, alarms, info
