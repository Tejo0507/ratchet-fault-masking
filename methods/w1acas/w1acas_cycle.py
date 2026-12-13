from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from tsfm_public.toolkit.conformal import AdaptiveWeightedConformalScoreWrapper, get_beta
from tsfm_public.toolkit.w1acas import cauchy_combination_2d

TTM_CKPT = "ibm-granite/granite-timeseries-ttm-r2"


@dataclass
class W1ACASConfig:
    L: int = 256
    context_length: int = 90
    prediction_length: int = 15
    window_stride: int = 1
    alpha: float = 0.01
    n_batch_update: int = 10
    lr: float = 1e-3
    n_epochs: int = 1
    prior_past_weights_value: object = "proximity"
    agg_horizon: str = "Cauchy"
    agg_features: str = "Cauchy"
    channels: list[int] | None = None
    batch_windows: int = 2048
    device: str = ""
    n_jobs: int = 4
    beta_prior: tuple | None = (1.0, 1.0)
    extra: dict = field(default_factory=dict)


def antialias_resample(x: np.ndarray, L: int) -> np.ndarray:
    T = x.shape[0]
    k = int(np.ceil(T / L))
    x = x.astype(np.float64)
    if k > 1:
        ker = np.ones(k) / k
        pad = np.pad(x, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
        x = np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(x.shape[1])], 1)
    pos = np.linspace(0.0, T - 1.0, L)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None]
    return ((1.0 - w) * x[i0] + w * x[i1]).astype(np.float32)


class FrozenTTM:

    def __init__(self, cfg: W1ACASConfig):
        from tsfm_public.toolkit import get_model
        from tsfm_public.toolkit.time_series_preprocessor import TimeSeriesPreprocessor
        import pandas as pd

        if not cfg.device:
            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg = cfg
        self.model = get_model(TTM_CKPT, context_length=cfg.context_length,
                               prediction_length=cfg.prediction_length).to(cfg.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        n = cfg.context_length + cfg.prediction_length + 1
        df = pd.DataFrame({"timestamp": range(n), "x": np.zeros(n)})
        tsp = TimeSeriesPreprocessor(timestamp_column="timestamp", target_columns=["x"],
                                     prediction_length=cfg.prediction_length,
                                     context_length=cfg.context_length, scaling=False)
        tsp.train(df)
        self.freq_token = int(tsp.get_frequency_token(tsp.freq))

    @torch.no_grad()
    def cycle_errors(self, X: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        N, L, C = X.shape
        ctx, H = cfg.context_length, cfg.prediction_length
        starts = np.arange(0, L - ctx - H + 1, cfg.window_stride)
        nw = len(starts)
        if nw < 1:
            raise ValueError(f"L={L} too short for context {ctx} + horizon {H}")
        out = np.zeros((N, H, C), np.float64)
        per = max(1, cfg.batch_windows // nw)
        for b in range(0, N, per):
            xb = torch.from_numpy(X[b:b + per]).to(cfg.device)
            win = xb.unfold(1, ctx + H, cfg.window_stride)
            win = win[:, :nw].permute(0, 1, 3, 2).reshape(-1, ctx + H, C)
            past, true = win[:, :ctx], win[:, ctx:]
            ft = torch.full((past.shape[0],), self.freq_token, device=cfg.device)
            pred = self.model(past_values=past, freq_token=ft).prediction_outputs[:, :H]
            err = (true - pred).abs().reshape(xb.shape[0], nw, H, C).mean(1)
            out[b:b + xb.shape[0]] = err.double().cpu().numpy()
        return out


def _wrapper(cfg: W1ACASConfig, window_size: int):
    return AdaptiveWeightedConformalScoreWrapper(
        false_alarm=cfg.alpha, window_size=window_size, weighting="uniform",
        weighting_params={"n_batch_update": cfg.n_batch_update, "conformal_weights_update": False,
                          "stride": 1, "lr": cfg.lr, "n_epochs": cfg.n_epochs,
                          "prior_past_weights_value": cfg.prior_past_weights_value})


def conformal_pvalues(S_cal: np.ndarray, S_stream: np.ndarray, cfg: W1ACASConfig, keep=None):
    n_cal, H, F = S_cal.shape
    n_init = int(np.ceil(1 / cfg.alpha))
    if n_cal <= n_init:
        raise ValueError(f"need > {n_init} calibration cycles for alpha={cfg.alpha}, got {n_cal}")
    S = np.concatenate([S_cal, S_stream], 0)
    N = S.shape[0]
    crit = int(np.ceil(1 / cfg.alpha) + H)
    window_size = int(min(max(crit, N), 5000))
    p_ad = np.full((S_stream.shape[0], H, F), np.nan)
    p_st = np.full_like(p_ad, np.nan)
    jobs = [(h, f) for f in range(F) for h in range(H) if keep is None or keep[h, f]]
    args = [(S[:, h, f], n_init, n_cal, window_size, cfg) for h, f in jobs]
    if cfg.n_jobs > 1 and len(jobs) > 1:
        import os
        from concurrent.futures import ProcessPoolExecutor
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            with ProcessPoolExecutor(max_workers=cfg.n_jobs, initializer=_init_worker) as ex:
                res = list(ex.map(_one_pair, args, chunksize=4))
        finally:
            if old is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old
    else:
        res = [_one_pair(a) for a in args]
    for (h, f), (pa, ps) in zip(jobs, res):
        p_ad[:, h, f], p_st[:, h, f] = pa, ps
    return {"w1acas": _combine(p_ad, cfg), "w1acas_static": _combine(p_st, cfg)}


def _init_worker():
    torch.set_num_threads(1)


def _one_pair(arg):
    s, n_init, n_cal, window_size, cfg = arg
    awcs = _wrapper(cfg, window_size)
    bp = cfg.beta_prior
    awcs.fit(s[:n_init], beta_prior=bp)
    awcs.predict(s[n_init:n_cal], beta_prior=bp)
    cal = awcs.cal_scores.to(awcs.device)
    w = awcs.weights_parameters.detach()[-cal.shape[0]:]
    test = torch.tensor(s[n_cal:], dtype=cal.dtype, device=awcs.device)
    with torch.no_grad():
        beta = get_beta(test, cal.unsqueeze(0).repeat(test.shape[0], 1), weights=w, conformal_weights=True,
                        beta_prior=bp)
    p_static = 1 - beta.cpu().numpy()
    p_adapt = awcs.predict(s[n_cal:], beta_prior=bp)
    return p_adapt, p_static


def _combine(p: np.ndarray, cfg: W1ACASConfig) -> np.ndarray:
    import warnings
    warnings.filterwarnings("ignore", "Mean of empty slice")
    assert cfg.agg_horizon == "Cauchy" and cfg.agg_features == "Cauchy"
    per_f = np.stack([cauchy_combination_2d(p[:, :, f]) for f in range(p.shape[2])], 1)
    return cauchy_combination_2d(per_f)


def run_w1acas(train, calib, stream, cfg: W1ACASConfig, per_task: bool = False, log=print):
    from fmask.data.common import fit_scaler

    t0 = time.time()
    ttm = FrozenTTM(cfg)
    t_load = time.time() - t0
    groups = sorted({c.task_id for c in stream}) if per_task else [None]
    p_out = {k: np.full(len(stream), np.nan) for k in ("w1acas", "w1acas_static")}
    t_fc = t_cf = 0.0
    n_feat = []
    for g in groups:
        sel = (lambda cs: [c for c in cs if c.task_id == g]) if g is not None else (lambda cs: list(cs))
        tr, ca = sel(train), sel(calib)
        idx = [i for i, c in enumerate(stream) if g is None or c.task_id == g]
        st = [stream[i] for i in idx]
        scaler = fit_scaler(tr)
        ch = cfg.channels if cfg.channels is not None else list(range(tr[0].signals.shape[1]))
        prep = lambda cs: np.stack([antialias_resample(scaler.transform(c.signals)[:, ch], cfg.L) for c in cs])
        t1 = time.time()
        S_cal, S_st = ttm.cycle_errors(prep(ca)), ttm.cycle_errors(prep(st))
        t_fc += time.time() - t1
        keep = S_cal.std(0) > 1e-10
        n_feat.append(int(keep.sum()))
        t1 = time.time()
        p = conformal_pvalues(S_cal, S_st, cfg, keep)
        t_cf += time.time() - t1
        for k in p_out:
            p_out[k][idx] = p[k]
        log(f"group {g}: train {len(tr)} calib {len(ca)} stream {len(st)}  (h,f) pairs used {keep.sum()}/{keep.size}")
    p_out["frozen"] = p_out["w1acas_static"].copy()
    n_scored = len(calib) + len(stream)
    info = dict(t_load=t_load, t_forecast=t_fc, t_conformal=t_cf, n_cycles=n_scored,
                sec_per_1000=1000 * (t_fc + t_cf) / max(n_scored, 1), n_feat=n_feat,
                gpu_peak_mb=(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0)
    return p_out, info
