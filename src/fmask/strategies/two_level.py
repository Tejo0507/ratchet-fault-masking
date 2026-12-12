from __future__ import annotations

import numpy as np

from .adaptive import FinetuneRecalStrategy
from .base import Strategy
from .guard import GuardStrategy


def combine(l1_alarm, guard_score, guard_alarm, h_c: float, w: int, h: float = 10.0):
    a1 = np.asarray(l1_alarm, int)
    S = np.asarray(guard_score, float)
    a2 = np.asarray(guard_alarm, int)
    if w <= 1:
        recent = a1 > 0
    else:
        c = np.concatenate([[0], np.cumsum(a1)])
        idx = np.arange(len(a1))
        recent = (c[idx + 1] - c[np.maximum(0, idx + 1 - w)]) > 0
    confirmed = recent & (S >= h_c)
    alarm = ((a2 > 0) | confirmed).astype(int)
    return S + h * confirmed, alarm


class TwoLevelStrategy(Strategy):
    name = "two_level"

    def __init__(self, detector_factory, h_c: float = 10.0, w: int = 20, l1_kwargs=None,
                 guard_kwargs=None, **kw):
        super().__init__(detector_factory, **kw)
        self.h_c, self.w = float(h_c), int(w)
        self.l1 = FinetuneRecalStrategy(detector_factory, **(l1_kwargs or {}))
        self.l2 = GuardStrategy(detector_factory, **(guard_kwargs or {}))

    def fit(self, train, calib, seed: int = 0):
        self.seed = seed
        self.l1.fit(train, calib, seed)
        self.l2.fit(train, calib, seed)
        self.threshold = self.l2.h
        return self

    def run(self, stream):
        s1, a1 = self.l1.run(stream)
        s2, a2 = self.l2.run(stream)
        self.l1_scores, self.l1_alarms = s1, np.asarray(a1, int)
        self.guard_scores, self.guard_alarms = s2, np.asarray(a2, int)
        return combine(a1, s2, a2, self.h_c, self.w, self.l2.h)
