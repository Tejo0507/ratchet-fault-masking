from __future__ import annotations

import numpy as np


class Strategy:
    name = "frozen"
    needs_adapter = False
    update_mode: str | None = None

    def __init__(self, detector_factory, alpha: float = 0.01, update_every: int = 10,
                 window: int = 50, **_ignored):
        self.factory = detector_factory
        self.alpha = alpha
        self.update_every = update_every
        self.window = window

    def fit(self, train, calib, seed: int = 0):
        self.seed = seed
        self.det = self.factory(self.needs_adapter)
        if self.update_mode and not self.det.supports(self.update_mode):
            raise NotImplementedError(f"{self.det.name} does not support {self.update_mode}")
        self.det.fit(train, seed)
        self.calib_scores = self.det.score(calib)
        self.threshold = float(np.percentile(self.calib_scores, 100 * (1 - self.alpha)))
        return self

    def run(self, stream):
        n = len(stream)
        scores = np.empty(n)
        if self.update_mode is None:
            scores[:] = self.det.score(stream)
        else:
            i = 0
            while i < n:
                j = min(n, i + self.update_every)
                scores[i:j] = self.det.score(stream[i:j])
                if j < n:
                    self.det.partial_update(stream[max(0, j - self.window):j], self.update_mode)
                i = j
        return scores, (scores > self.threshold).astype(int)


class FrozenStrategy(Strategy):
    name = "frozen"
