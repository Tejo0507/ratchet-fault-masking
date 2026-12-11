from __future__ import annotations

import math

import numpy as np

from .base import Strategy


def conformal_quantile(scores, alpha: float) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


class ConformalStrategy(Strategy):
    name = "conformal"

    def fit(self, train, calib, seed: int = 0):
        super().fit(train, calib, seed)
        self.threshold = conformal_quantile(self.calib_scores, self.alpha)
        return self


class AdaptiveConformalStrategy(Strategy):
    name = "conformal_adaptive"

    def __init__(self, detector_factory, window: int = 100, **kw):
        super().__init__(detector_factory, window=window, **kw)

    def run(self, stream):
        scores = self.det.score(stream)
        hist = list(self.calib_scores[-self.window:])
        alarms = np.zeros(len(scores), int)
        for t, s in enumerate(scores):
            thr = conformal_quantile(hist[-self.window:], self.alpha)
            alarms[t] = int(s > thr)
            hist.append(s)
        return scores, alarms
