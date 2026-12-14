from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

EPS_V = 0.02


@dataclass
class JointSpec:
    effort: int
    vel: int
    acc: int | None = None
    nuisance: Sequence[int] = ()


def robot_friction_indicators(cycles, joints: Sequence[JointSpec], eps: float | Sequence[float] = EPS_V,
                              scale_vel: bool = True) -> np.ndarray:
    J = len(joints)
    epsv = np.broadcast_to(np.asarray(eps, float), (J,))
    out = np.full((len(cycles), 2 * J), np.nan)
    for i, c in enumerate(cycles):
        x = np.asarray(c.signals, float)
        for k, js in enumerate(joints):
            v = x[:, js.vel]
            vs = np.std(v) if scale_vel else 1.0
            cols = [np.tanh(v / max(epsv[k], 1e-9)), v / (vs + 1e-12), np.ones_like(v)]
            if js.acc is not None:
                cols.append(x[:, js.acc])
            cols += [x[:, n] for n in js.nuisance]
            A = np.column_stack(cols)
            y = x[:, js.effort]
            if np.std(v) < 1e-9:
                continue
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            out[i, 2 * k] = coef[0]
            out[i, 2 * k + 1] = coef[1] / (vs + 1e-12) if scale_vel else coef[1]
    return out


def fit_nuisance_gains(cycles, joints: Sequence[JointSpec], eps: float = EPS_V) -> list[np.ndarray]:
    gains = []
    for js in joints:
        A_all, y_all = [], []
        for c in cycles:
            x = np.asarray(c.signals, float)
            v = x[:, js.vel]
            cols = [np.tanh(v / eps), v, np.ones_like(v)]
            nz = ([x[:, js.acc]] if js.acc is not None else []) + [x[:, n] for n in js.nuisance]
            A_all.append(np.column_stack(cols + nz))
            y_all.append(x[:, js.effort])
        A, y = np.concatenate(A_all), np.concatenate(y_all)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        gains.append(coef[3:])
    return gains


def robot_friction_indicators_fixed(cycles, joints: Sequence[JointSpec], gains: list[np.ndarray],
                                    eps: float = EPS_V) -> np.ndarray:
    J = len(joints)
    out = np.full((len(cycles), 2 * J), np.nan)
    for i, c in enumerate(cycles):
        x = np.asarray(c.signals, float)
        for k, js in enumerate(joints):
            v = x[:, js.vel]
            if np.std(v) < 1e-9:
                continue
            nz = ([x[:, js.acc]] if js.acc is not None else []) + [x[:, n] for n in js.nuisance]
            r = x[:, js.effort] - (np.column_stack(nz) @ gains[k] if nz else 0.0)
            A = np.column_stack([np.tanh(v / eps), v, np.ones_like(v)])
            coef, *_ = np.linalg.lstsq(A, r, rcond=None)
            out[i, 2 * k], out[i, 2 * k + 1] = coef[0], coef[1]
    return out


def robot_dissipation_indicators(cycles, joints: Sequence[JointSpec], gains: list[np.ndarray]) -> np.ndarray:
    out = np.full((len(cycles), len(joints)), np.nan)
    for i, c in enumerate(cycles):
        x = np.asarray(c.signals, float)
        for k, js in enumerate(joints):
            v = x[:, js.vel]
            if np.std(v) < 1e-9:
                continue
            nz = ([x[:, js.acc]] if js.acc is not None else []) + [x[:, n] for n in js.nuisance]
            r = x[:, js.effort] - (np.column_stack(nz) @ gains[k] if nz else 0.0)
            r = r - r.mean()
            out[i, k] = float(np.mean(r * (v - v.mean())))
    return out


def covariate_residuals(h_fit: np.ndarray, t_fit: np.ndarray, c_fit: np.ndarray,
                        h_str: np.ndarray, t_str: np.ndarray, c_str: np.ndarray,
                        max_slope: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_fit, h_str = np.asarray(h_fit, float).copy(), np.asarray(h_str, float).copy()
    tasks = np.unique(t_fit)
    B = np.zeros((len(tasks), h_fit.shape[1]))
    for i, k in enumerate(tasks):
        m = t_fit == k
        cm = np.nanmean(c_fit[m])
        for j in range(h_fit.shape[1]):
            x, c = h_fit[m, j], c_fit[m]
            ok = np.isfinite(x) & np.isfinite(c)
            if ok.sum() < 3 or np.nanstd(c[ok]) == 0:
                continue
            b = np.polyfit(c[ok] - cm, x[ok], 1)[0]
            B[i, j] = min(b, max_slope)
        ms = t_str == k
        h_fit[m] -= B[i] * (c_fit[m] - cm)[:, None]
        h_str[ms] -= B[i] * (c_str[ms] - cm)[:, None]
    return h_fit, h_str, B


def sign_orient(h: np.ndarray, effort_sign: np.ndarray) -> np.ndarray:
    return h * effort_sign[None, :]


class PeerContrast:

    def fit(self, h: np.ndarray, task: np.ndarray) -> "PeerContrast":
        h = np.asarray(h, float)
        self.cols = np.where(np.isfinite(h).mean(0) > 0.5)[0] if h.ndim == 2 else np.array([])
        if len(self.cols) < 3:
            raise ValueError("PeerContrast needs at least 3 usable indicator columns")
        self.glob = (np.nanmean(h, 0), np.nanstd(h, 0) + 1e-12)
        self.stats = {}
        for t in np.unique(task):
            m = task == t
            self.stats[t] = (np.nanmean(h[m], 0), np.nanstd(h[m], 0) + 1e-12)
        return self

    def transform(self, h: np.ndarray, task: np.ndarray) -> np.ndarray:
        h = np.asarray(h, float)
        z = np.empty_like(h)
        for t in np.unique(task):
            m = task == t
            mu, sd = self.stats.get(t, self.glob)
            z[m] = (h[m] - mu) / sd
        d = np.full_like(z, np.nan)
        zc = z[:, self.cols]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for i, j in enumerate(self.cols):
                    d[:, j] = zc[:, i] - np.nanmedian(np.delete(zc, i, axis=1), axis=1)
        return d


def monitor_for(strategy: str, seed: int = 0, span: int | None = None, beta: float | None = None) -> "OneWayMonitor":
    extra = {} if span is None else {"span": span}
    if beta is not None:
        extra["beta"] = beta
    if strategy == "coxstuart_w200":
        return OneWayMonitor(mode="coxstuart", cs_window=200, seed=seed, **extra)
    return OneWayMonitor(mode=strategy, seed=seed, **extra)


def cox_stuart_z(x: np.ndarray, n_min: int = 20) -> float:
    n = len(x)
    if n < n_min:
        return 0.0
    h = n // 2
    c = n - h
    d = x[c:c + h] - x[:h]
    pos = (d > 0).sum(0)
    npair = (d != 0).sum(0)
    z = np.where(npair > 0, (pos - npair / 2) / np.sqrt(np.maximum(npair, 1) / 4), 0.0)
    return float(np.max(z))


@dataclass
class OneWayMonitor:
    mode: str = "oneway"
    span: int = 25
    sym_span: int = 100
    beta: float = 0.05
    n_boot: int = 200
    block: int = 10
    cusum_k: float = 0.5
    cs_window: int | None = None
    cs_min: int = 20
    db_delta: float = 0.0
    rearm: bool = True
    r2_spans: tuple = (5, 25, 100)
    h_ch: np.ndarray | None = None
    seed: int = 0
    mu: dict = field(default_factory=dict)
    sd: dict = field(default_factory=dict)
    threshold: float = np.nan

    def fit(self, h_cal: np.ndarray, task_cal: np.ndarray, horizon: int, task_stream: np.ndarray | None = None):
        h_cal = np.asarray(h_cal, float)
        task_cal = np.asarray(task_cal)
        self.cols = np.where(np.isfinite(h_cal).mean(0) > 0.5)[0]
        for t in np.unique(task_cal):
            m = task_cal == t
            self.mu[t] = np.nanmean(h_cal[m][:, self.cols], 0)
            self.sd[t] = np.nanstd(h_cal[m][:, self.cols], 0) + 1e-9
        rng = np.random.default_rng(self.seed)
        sched = np.asarray(task_stream) if task_stream is not None else np.resize(task_cal, horizon)
        sched = sched[:horizon]
        pools = {t: self._z(h_cal[task_cal == t], t) for t in np.unique(task_cal)}

        def streams():
            rng = np.random.default_rng(self.seed)
            for _ in range(self.n_boot):
                z = np.empty((len(sched), len(self.cols)))
                for t in np.unique(sched):
                    idx = np.where(sched == t)[0]
                    pool = pools.get(t, pools[next(iter(pools))])
                    z[idx] = self._block_sample(pool, len(idx), rng)
                yield z

        if self.mode == "ratchet2":
            M = np.array([self._run_r2(z, sched, None)[2] for z in streams()])
            self.h_ch = self._joint_thresholds(M, self.beta)
            self.threshold = 1.0
            return self
        if self.mode == "oneway_db":
            depth = np.empty(self.n_boot)
            for b, z in enumerate(streams()):
                self._depth = 0.0
                self._run_z(z, sched, threshold=np.inf, track_depth=True)
                depth[b] = -self._depth
            self.db_delta = float(np.quantile(depth, 1 - self.beta))
        maxima = np.empty(self.n_boot)
        for b, z in enumerate(streams()):
            s, _ = self._run_z(z, sched, threshold=np.inf)
            maxima[b] = np.nanmax(s)
        self.threshold = float(np.quantile(maxima, 1 - self.beta))
        return self

    def _block_sample(self, pool, n, rng):
        L = len(pool)
        if L == 0:
            return np.zeros((n, pool.shape[1]))
        out = []
        while sum(len(o) for o in out) < n:
            s = rng.integers(0, max(1, L - self.block + 1))
            out.append(pool[s:s + self.block])
        return np.concatenate(out)[:n]

    def _z(self, h, t):
        mu = self.mu.get(t, self.mu[next(iter(self.mu))])
        sd = self.sd.get(t, self.sd[next(iter(self.sd))])
        return (np.asarray(h, float)[:, self.cols] - mu) / sd

    def run(self, h: np.ndarray, task: np.ndarray):
        task = np.asarray(task)
        z = np.empty((len(h), len(self.cols)))
        for t in np.unique(task):
            m = task == t
            z[m] = self._z(h[m], t)
        if self.mode == "ratchet2":
            return self._run_r2(z, task, self.h_ch)[:2]
        return self._run_z(z, task, self.threshold)

    @staticmethod
    def _joint_thresholds(M: np.ndarray, beta: float) -> np.ndarray:
        def fw(g):
            h = np.quantile(M, 1 - g, axis=0)
            return float(np.mean(np.any(M > h, axis=1))), h
        lo, hi = 0.0, beta
        h_best = np.quantile(M, 1.0, axis=0)
        for _ in range(50):
            g = 0.5 * (lo + hi)
            rate, h = fw(g)
            if rate <= beta:
                lo, h_best = g, h
            else:
                hi = g
        return h_best

    def _run_r2(self, z, task, h_ch):
        a = np.array([2.0 / (s + 1.0) for s in self.r2_spans])
        sdc = np.sqrt(a / (2 - a))
        n, m = z.shape
        state = {}
        score = np.zeros(n)
        alarm = np.zeros(n, int)
        chmax = np.full(len(a), -np.inf)
        for i in range(n):
            t = task[i]
            zi = np.nan_to_num(z[i], nan=0.0)
            st = state.get(t)
            if st is None:
                known = t in self.mu
                st = {"sm": np.zeros((len(a), m)) if known else np.tile(zi, (len(a), 1)),
                      "r": np.zeros(m), "burn": 0 if known else self.span, "zoff": np.zeros(m)}
                state[t] = st
            zi = zi - st["zoff"]
            st["sm"] = (1 - a)[:, None] * st["sm"] + a[:, None] * zi
            if st["burn"] > 0:
                st["burn"] -= 1
                if st["burn"] == 0:
                    st["zoff"] = st["zoff"] + st["sm"][1]
                    st["sm"][:] = 0.0
                    st["r"][:] = 0.0
                continue
            st["r"] = np.minimum(st["r"], st["sm"][-1])
            S = np.max((st["sm"] - st["r"]) / sdc[:, None], axis=1)
            chmax = np.maximum(chmax, S)
            if h_ch is None:
                score[i] = float(np.max(S))
                continue
            s = float(np.max(S / h_ch))
            score[i] = s
            if s > 1.0:
                alarm[i] = 1
                if self.rearm:
                    st["r"] = st["sm"][1].copy()
                    st["sm"][-1] = st["sm"][1].copy()
        return score, alarm, chmax

    def _run_z(self, z, task, threshold, track_depth=False):
        a = 2.0 / (self.span + 1.0)
        asym = 2.0 / (self.sym_span + 1.0)
        sm_sd = np.sqrt(a / (2 - a))
        n, m = z.shape
        state = {}
        score = np.zeros(n)
        alarm = np.zeros(n, int)
        for i in range(n):
            t = task[i]
            zi = np.nan_to_num(z[i], nan=0.0)
            st = state.get(t)
            if st is None:
                known = t in self.mu
                st = {"sm": np.zeros(m) if known else zi.copy(), "ref": np.zeros(m), "cus": np.zeros(m),
                      "sym": np.zeros(m), "n": 0, "burn": 0 if known else self.span}
                state[t] = st
            st["sm"] = (1 - a) * st["sm"] + a * zi
            st["n"] += 1
            if st["burn"] > 0:
                st["burn"] -= 1
                st["ref"] = st["sm"].copy()
                st["sym"] = st["sm"].copy()
                st["base"] = st["sm"].copy()
                st["cus"][:] = 0.0
                st["zoff"] = st["sm"].copy()
                continue
            if "zoff" in st:
                zi = zi - st["zoff"]
            if self.mode == "cusum":
                st["cus"] = np.maximum(0.0, st["cus"] + zi - self.cusum_k)
                s = float(np.max(st["cus"]))
            elif self.mode == "coxstuart":
                st.setdefault("hist", []).append(zi)
                if self.cs_window:
                    del st["hist"][:-self.cs_window]
                s = cox_stuart_z(np.asarray(st["hist"]), self.cs_min)
            else:
                if self.mode == "frozen":
                    st["ref"] = st.get("base", np.zeros(m))
                elif self.mode == "oneway":
                    st["ref"] = np.minimum(st["ref"], st["sm"])
                elif self.mode == "oneway_slow":
                    st["sym"] = (1 - asym) * st["sym"] + asym * st["sm"]
                    st["ref"] = np.minimum(st["ref"], st["sym"])
                elif self.mode == "oneway_db":
                    st["sym"] = (1 - asym) * st["sym"] + asym * st["sm"]
                    if track_depth:
                        self._depth = min(self._depth, float(np.min(st["sym"] - st.get("base", 0.0))))
                    st["ref"] = np.minimum(st["ref"], st["sym"] + self.db_delta)
                elif self.mode == "symmetric":
                    st["sym"] = (1 - asym) * st["sym"] + asym * st["sm"]
                    st["ref"] = st["sym"]
                s = float(np.max((st["sm"] - st["ref"]) / sm_sd))
            score[i] = s
            if s > threshold:
                alarm[i] = 1
                if self.rearm:
                    if self.mode == "cusum":
                        st["cus"][:] = 0.0
                    elif self.mode == "coxstuart":
                        st["hist"] = []
                    else:
                        st["ref"] = st["sm"].copy()
                        st["sym"] = st["sm"].copy()
                        st["base"] = st["sm"].copy()
        return score, alarm
