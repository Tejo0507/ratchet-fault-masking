# Per-cycle streaming adaptation of CANDI (Kim, Mok, Lee, Shin & Yoon, AAAI 2026).
# Adapted from external/CANDI/TSB-AD/TSB_AD/models/CANDI.py (MLP_Trainer.train,
# MLP_Tester.online, CANDI.fit). CANDI is (c) 2026 HyunGi Kim, Modified MIT License
# (Non-Commercial with Permission), see LICENSE_CANDI. See README.md for the mapping.
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import chi2

from fmask.data.common import Cycle, fit_scaler
from candi_model import MLP, SANA


@dataclass
class CANDIConfig:
    win_size: int = 50
    stride: int = 10
    decimate: int = 1
    latent_dim: int = 64
    batch_size: int = 256
    epochs: int = 50
    patience: int = 5
    lr: float = 1e-3
    valid_size: float = 0.2
    ttlr: float = 0.01
    tta_steps: int = 5
    gating_init: float = 0.5
    anomaly_ratio: float = 5.0
    min_samples: int = 16
    chi2_q: float = 0.05
    d_model: int = 128
    d_ff: int = 128
    n_heads: int = 8
    ref_cap: int = 2000
    cov: str = "auto"
    cycle_agg: str = "top10"
    alpha: float = 0.01
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _prep(c: Cycle, scaler, cfg: CANDIConfig) -> np.ndarray:
    x = scaler.transform(c.signals)
    if cfg.decimate > 1:
        from scipy.signal import decimate
        x = decimate(x, cfg.decimate, axis=0, zero_phase=True).astype(np.float32)
    return x


def windows(x: np.ndarray, L: int, s: int) -> np.ndarray:
    if x.shape[0] < L:
        x = np.pad(x, ((0, L - x.shape[0]), (0, 0)), mode="edge")
    n = (x.shape[0] - L) // s + 1
    idx = np.arange(L)[None, :] + s * np.arange(n)[:, None]
    return np.ascontiguousarray(x[idx], dtype=np.float32)


def agg(w: np.ndarray, how: str) -> float:
    if how == "mean":
        return float(w.mean())
    if how == "max":
        return float(w.max())
    k = max(1, int(math.ceil(0.1 * len(w))))
    return float(np.sort(w)[-k:].mean())


@torch.no_grad()
def _scores_reps(model, X: torch.Tensor, bs: int = 512):
    s, z = [], []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        s.append(model.get_anomaly_scores(xb))
        z.append(model.get_representations(xb))
    return torch.cat(s), torch.cat(z)


def whitener(Z: np.ndarray, how: str) -> tuple[np.ndarray, str]:
    n, d = Z.shape
    if how == "auto":
        how = "pinv" if n >= 10 * d else "ledoit_wolf"
    if how == "pinv":
        P = np.linalg.pinv(np.cov(Z.T.astype(np.float64)), hermitian=True)
    else:
        from sklearn.covariance import LedoitWolf
        P = np.linalg.inv(LedoitWolf().fit(Z.astype(np.float64)).covariance_)
    ev, U = np.linalg.eigh((P + P.T) / 2)
    return (U * np.sqrt(np.clip(ev, 0, None))).astype(np.float32), how


def near_any(zw: torch.Tensor, refw: torch.Tensor, thr: float, bs: int = 1024) -> torch.Tensor:
    out = []
    for i in range(0, len(zw), bs):
        d2 = torch.cdist(zw[i:i + bs], refw).pow(2)
        out.append((d2 < thr).any(dim=1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.bool, device=zw.device)


@dataclass
class TaskModel:
    cfg: CANDIConfig
    seed: int
    adapt: bool
    info: dict = field(default_factory=dict)

    def fit(self, train: Sequence[Cycle], calib: Sequence[Cycle]):
        cfg, dev = self.cfg, self.cfg.device
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler = fit_scaler(train)
        ntr = len(train) - max(1, int(round(cfg.valid_size * len(train)))) if len(train) > 4 else len(train)
        Wtr = np.concatenate([windows(_prep(c, self.scaler, cfg), cfg.win_size, cfg.stride) for c in train[:ntr]])
        Wva = (np.concatenate([windows(_prep(c, self.scaler, cfg), cfg.win_size, cfg.stride) for c in train[ntr:]])
               if ntr < len(train) else None)
        C = Wtr.shape[2]
        self.model = MLP(cfg.win_size, C, cfg.latent_dim).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0)
        Xtr = torch.from_numpy(Wtr).to(dev)
        Xva = torch.from_numpy(Wva).to(dev) if Wva is not None else None
        best, best_state, bad, ep = math.inf, None, 0, 0
        for ep in range(1, cfg.epochs + 1):
            self.model.train()
            perm = torch.randperm(len(Xtr), generator=g).to(dev)
            for i in range(0, len(Xtr), cfg.batch_size):
                xb = Xtr[perm[i:i + cfg.batch_size]]
                loss = F.mse_loss(self.model(xb), xb)
                opt.zero_grad(); loss.backward(); opt.step()
            if Xva is None:
                continue
            with torch.no_grad():
                self.model.eval()
                vl = float(sum(F.mse_loss(self.model(Xva[i:i + 1024]), Xva[i:i + 1024], reduction="sum")
                               for i in range(0, len(Xva), 1024)) / Xva.numel())
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.info.update(train_windows=len(Wtr), epochs=ep, val_mse=best, n_channels=C)
        del Xtr, Xva

        if self.adapt:
            for p in self.model.parameters():
                p.requires_grad = False
            kw = dict(gating_init=cfg.gating_init, d_model=cfg.d_model, d_ff=cfg.d_ff, n_heads=cfg.n_heads)
            self.model.sana_in = SANA(cfg.win_size, C, **kw).to(dev)
            self.model.sana_out = SANA(cfg.win_size, C, **kw).to(dev)
            self.params = [p for n, p in self.model.named_parameters() if n.startswith("sana_")]
            for p in self.params:
                p.requires_grad = True
            self.opt = torch.optim.SGD(self.params, lr=cfg.ttlr)

        cal_w = [windows(_prep(c, self.scaler, cfg), cfg.win_size, cfg.stride) for c in calib]
        Xca = torch.from_numpy(np.concatenate(cal_w)).to(dev)
        s, z = _scores_reps(self.model, Xca)
        s_np = s.cpu().numpy()
        bounds = np.cumsum([0] + [len(w) for w in cal_w])
        cyc = np.array([agg(s_np[a:b], cfg.cycle_agg) for a, b in zip(bounds[:-1], bounds[1:])])
        self.thr_cycle = float(np.quantile(cyc, 1 - cfg.alpha))
        self.info.update(calib_windows=len(s_np), thr_cycle=self.thr_cycle)
        if self.adapt:
            r = cfg.anomaly_ratio
            self.tau = float(np.quantile(s_np, 1 - r / 100))
            topk = max(1, int(len(s_np) * r / 100))
            hard_idx = np.argpartition(s_np, -topk)[-topk:]
            q1, q3 = np.percentile(s_np, [25, 75])
            mod_idx = np.where((s_np > q1) & (s_np < q3))[0]
            rng = np.random.default_rng(self.seed)
            if len(hard_idx) > cfg.ref_cap:
                hard_idx = rng.choice(hard_idx, cfg.ref_cap, replace=False)
            if len(mod_idx) > cfg.ref_cap:
                mod_idx = rng.choice(mod_idx, cfg.ref_cap, replace=False)
            Z = z.cpu().numpy()
            W, how = whitener(Z, cfg.cov)
            self.W = torch.from_numpy(W).to(dev)
            self.ref_hard = z[torch.from_numpy(hard_idx).to(dev)] @ self.W
            self.ref_mod = z[torch.from_numpy(mod_idx).to(dev)] @ self.W
            self.chi2_thr = float(chi2.ppf(cfg.chi2_q, df=Z.shape[1]))
            self.buf_h, self.buf_m = [], []
            self.n_h = self.n_m = 0
            self.info.update(tau_window=self.tau, n_ref_hard=len(hard_idx), n_ref_mod=len(mod_idx), cov=how,
                             sel_hard=0, sel_mod=0, updates_hard=0, updates_mod=0)
        del Xca
        return self

    def _update(self, X: torch.Tensor):
        self.model.train()
        for _ in range(self.cfg.tta_steps):
            self.opt.zero_grad()
            F.mse_loss(self.model(X), X).backward()
            self.opt.step()
        self.model.eval()

    def step(self, c: Cycle) -> tuple[float, int]:
        cfg = self.cfg
        X = torch.from_numpy(windows(_prep(c, self.scaler, cfg), cfg.win_size, cfg.stride)).to(cfg.device)
        s, z = _scores_reps(self.model, X)
        score = agg(s.cpu().numpy(), cfg.cycle_agg)
        alarm = int(score > self.thr_cycle)
        if self.adapt:
            with torch.no_grad():
                zw = z @ self.W
                m_h = (s > self.tau) & near_any(zw, self.ref_hard, self.chi2_thr)
                m_m = (s < self.tau) & near_any(zw, self.ref_mod, self.chi2_thr)
            if m_h.any():
                self.buf_h.append(X[m_h]); self.n_h += int(m_h.sum())
            if m_m.any():
                self.buf_m.append(X[m_m]); self.n_m += int(m_m.sum())
            self.info["sel_hard"] += int(m_h.sum()); self.info["sel_mod"] += int(m_m.sum())
            if self.n_h >= cfg.min_samples:
                self._update(torch.cat(self.buf_h)); self.buf_h, self.n_h = [], 0
                self.info["updates_hard"] += 1
            if self.n_m >= cfg.min_samples:
                self._update(torch.cat(self.buf_m)); self.buf_m, self.n_m = [], 0
                self.info["updates_mod"] += 1
        return score, alarm


def run_candi(train, calib, stream, cfg: CANDIConfig, seed: int, adapt: bool, per_task: bool = False):
    t0 = time.time()
    if per_task:
        tasks = sorted({c.task_id for c in stream})
        models = {}
        for t in tasks:
            tr = [c for c in train if c.task_id == t]
            ca = [c for c in calib if c.task_id == t]
            if not tr or not ca:
                raise ValueError(f"task {t} has no train/calib cycles; run without --per-task")
            models[t] = TaskModel(cfg, seed, adapt).fit(tr, ca)
    else:
        m = TaskModel(cfg, seed, adapt).fit(train, calib)
        models = {None: m}
    t1 = time.time()
    scores, alarms = np.empty(len(stream)), np.zeros(len(stream), int)
    for i, c in enumerate(stream):
        scores[i], alarms[i] = models[c.task_id if per_task else None].step(c)
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    t2 = time.time()
    info = {str(k): v.info for k, v in models.items()}
    info.update(t_fit=t1 - t0, t_stream=t2 - t1, s_per_1000_cycles=1000 * (t2 - t1) / max(1, len(stream)))
    if cfg.device == "cuda":
        info["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return scores, alarms, info
