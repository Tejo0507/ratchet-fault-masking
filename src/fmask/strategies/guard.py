from __future__ import annotations

import copy

import numpy as np
import pymannkendall as mk

from .base import Strategy


class GuardStrategy(Strategy):
    name = "guard"

    def __init__(self, detector_factory, signal: str = "snapshot", K: int = 10, Kb: int = 20,
                 adapt_mode: str = "adabn", k: float = 0.5, h: float = 10.0, mk_window: int = 50,
                 mk_min: int = 20, mk_alpha: float = 0.01, sigma_floor: float = 0.05,
                 use_cusum: bool = True, use_mk: bool = True, use_reset: bool = True,
                 use_update: bool = True, **kw):
        super().__init__(detector_factory, **kw)
        assert signal in ("snapshot", "gap")
        self.signal = signal
        self.K, self.Kb, self.adapt_mode = K, Kb, adapt_mode
        self.k, self.h = k, h
        self.mk_window, self.mk_min, self.mk_alpha = mk_window, mk_min, mk_alpha
        self.sigma_floor = sigma_floor
        self.use_cusum, self.use_mk = use_cusum, use_mk
        self.use_reset, self.use_update = use_reset, use_update

    def fit(self, train, calib, seed: int = 0):
        self.seed = seed
        R = self.factory(False)
        R.fit(train, seed)
        if not R.supports(self.adapt_mode):
            if R.supports("finetune"):
                self.adapt_mode = "finetune"
            else:
                raise NotImplementedError(f"{R.name} cannot adapt")
        self.R = R
        self.U = copy.deepcopy(R)
        cs = R.score(calib)
        self.calib_scores = cs
        self.mu, self.sd = float(cs.mean()), float(max(cs.std(), 1e-12))
        tasks = [c.task_id for c in train]
        self.train_task = max(set(tasks), key=tasks.count)
        half = len(calib) // 2
        c1, c2 = calib[:half], calib[half:]
        sigma0 = self.sigma_floor
        if len(c1) >= 2 and len(c2) >= 2:
            Up = copy.deepcopy(R)
            if self.use_update:
                Up.partial_update(c1[-self.K:], self.adapt_mode)
            zUp = self._z(Up.score(c2))
            m = self._z(R.score(c2)) - zUp if self.signal == "gap" else zUp
            sigma0 = max(float(np.std(m)), self.sigma_floor)
        self.sigma0 = sigma0
        self.threshold = self.h
        return self

    def _z(self, s):
        return (np.asarray(s, float) - self.mu) / self.sd

    @staticmethod
    def _segments(stream):
        segs, s = [], 0
        for t in range(1, len(stream) + 1):
            if t == len(stream) or stream[t].task_id != stream[s].task_id:
                segs.append((s, t, stream[s].task_id))
                s = t
        return segs

    def _signal(self, stream, segs):
        n = len(stream)
        m = np.zeros(n)
        hold = np.zeros(n, bool)
        tasks = np.array([c.task_id for c in stream])
        idx_of = {t: np.flatnonzero(tasks == t) for t in dict.fromkeys(tasks.tolist())}
        if self.signal == "snapshot":
            anchors = {self.train_task: self.R}
            if self.use_update:
                ev = sorted((idx[self.K - 1] if len(idx) >= self.K else n + int(idx[-1]), t)
                            for t, idx in idx_of.items() if t != self.train_task)
                for _, t in ev:
                    idx = idx_of[t]
                    hold[idx[:self.K]] = True
                    if len(idx) < self.K:
                        continue
                    ad = idx[:self.K]
                    if len(ad) >= 2:
                        self.U.partial_update([stream[i] for i in ad], self.adapt_mode)
                    anchors[t] = copy.deepcopy(self.U)
            else:
                for t in idx_of:
                    anchors[t] = self.R
            for t, idx in idx_of.items():
                mon = idx[~hold[idx]]
                if t in anchors and len(mon):
                    m[mon] = self._z(anchors[t].score([stream[i] for i in mon]))
            self.anchors = anchors
            return m, hold
        zR = self._z(self.R.score(stream))
        if not self.use_update:
            return m, hold
        Uj = {self.train_task: self.R}
        pending: dict = {}
        visited: set = set()
        for (s, e, task) in segs:
            t0 = s
            if task in Uj and task in visited:
                if e - s >= self.K:
                    a = s + self.K
                    hold[s:a] = True
                    m[s:a] = zR[s:a] - self._z(Uj[task].score(stream[s:a]))
                    U = copy.deepcopy(Uj[task])
                    U.partial_update(stream[s:a], self.adapt_mode)
                    Uj[task] = U
                    t0 = a
            elif task not in Uj:
                buf = pending.setdefault(task, [])
                need = self.K - len(buf)
                a = min(e, s + need)
                hold[s:a] = True
                buf.extend(range(s, a))
                if len(buf) >= self.K:
                    U = copy.deepcopy(self.U)
                    U.partial_update([stream[i] for i in buf], self.adapt_mode)
                    self.U = U
                    Uj[task] = copy.deepcopy(U)
                    del pending[task]
                t0 = a
            if task in Uj:
                visited.add(task)
                if t0 < e:
                    m[t0:e] = zR[t0:e] - self._z(Uj[task].score(stream[t0:e]))
        self.anchors = Uj
        return m, hold

    def run(self, stream):
        n = len(stream)
        segs = self._segments(stream)
        m, hold = self._signal(stream, segs)
        self.m = m
        scores = np.zeros(n)
        alarms = np.zeros(n, int)
        S: dict = {}
        bufs: dict = {}
        base: dict = {}
        ref: dict = {}
        for t in range(n):
            task = stream[t].task_id
            s_j = S.get(task, 0.0)
            if hold[t]:
                scores[t] = s_j
                continue
            key = task if self.use_reset else "global"
            if key not in ref:
                b = base.setdefault(key, [])
                b.append(m[t])
                if len(b) >= self.Kb:
                    mb = np.asarray(b)
                    ref[key] = (float(mb.mean()), max(float(mb.std(ddof=1)), self.sigma0))
                scores[t] = s_j
                continue
            beta, sig = ref[key]
            d = (m[t] - beta) / sig
            s_j = max(0.0, s_j + d - self.k)
            buf = bufs.setdefault(task, [])
            buf.append(d)
            if len(buf) > self.mk_window:
                buf.pop(0)
            mk_flag = False
            if self.use_mk and len(buf) >= self.mk_min:
                r = mk.original_test(np.asarray(buf))
                mk_flag = (r.trend == "increasing") and (r.p < self.mk_alpha)
            scores[t] = s_j
            if self.use_cusum and self.use_mk:
                alarm = s_j > self.h and mk_flag
            elif self.use_cusum:
                alarm = s_j > self.h
            else:
                alarm = mk_flag
            if alarm:
                alarms[t] = 1
                s_j = 0.0
                buf.clear()
            S[task] = s_j
        self.ref = ref
        return scores, alarms


GUARD_VARIANTS = {"guard": {}, "guard_nocusum": {"use_cusum": False}, "guard_nomk": {"use_mk": False},
                  "guard_noreset": {"use_reset": False}, "guard_noupdate": {"use_update": False},
                  "guard_gap": {"signal": "gap"}}


def guard_variant(name: str):
    flags = GUARD_VARIANTS[name]

    class _G(GuardStrategy):
        def __init__(self, detector_factory, **kw):
            super().__init__(detector_factory, **{**flags, **kw})
    _G.name = name
    _G.__name__ = "Guard_" + name
    return _G
